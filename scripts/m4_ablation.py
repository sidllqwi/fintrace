"""M4 架构消融实验。

在同一批决策点上跑三种 Decider，比四件事：
  1. 方向一致率（辩论到底改变了什么）
  2. 成本（token / 延迟 / 调用次数）
  3. 事后收益（唯一能算的"准不准"）
  4. admitted 率（输出合规性）

一个重要区分（读报告的人必须知道）：
  **决策时只能看 asof 及之前的数据**（由 DataSnapshot.as_of 物理保证）；
  **评测时必须看未来**（否则算不出事后收益）。
  这两件事在本文件里是分开的两个函数，不要混。评测看未来不算作弊 ——
  它是在回答"当时的决策事后看对不对"，而不是在帮决策偷数据。

输出：
  out/m4_decisions.jsonl   逐条记录（增量写，中断不丢）
  out/m4_report.json       汇总
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.agent.decider import build_context, make_decider  # noqa: E402
from fintrace.agent.llm import LLMClient  # noqa: E402
from fintrace.config import DEFAULT_RUN  # noqa: E402
from fintrace.data.snapshot import DataSnapshot  # noqa: E402
from fintrace.data.source import fetch_index, fetch_panel  # noqa: E402
from fintrace.env import load_dotenv, require_api_key  # noqa: E402

OUT = Path("out")
DECIDERS = ("single", "debate", "debate_cf")
SIDE_SIGN = {"buy": 1.0, "sell": -1.0, "hold": 0.0}


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------
def build_snapshot() -> DataSnapshot:
    cfg = DEFAULT_RUN
    panel = fetch_panel(cfg.universe, cfg.data.start, cfg.data.end,
                        cfg.data.adjust, cfg.data.cache_dir, verbose=False)
    bench = fetch_index(cfg.benchmark, cfg.data.start, cfg.data.end, cfg.data.cache_dir)
    return DataSnapshot.build(panel, bench, cfg.fingerprint())


def snap_to_trading_day(snap: DataSnapshot, day: str):
    """把任意日期吸附到 <= 它的最近交易日。非交易日直接跑会得到空 digest。"""
    import pandas as pd

    ts = pd.Timestamp(day)
    dates = snap.trading_dates()
    prior = dates[dates <= ts]
    return None if len(prior) == 0 else prior[-1]


def forward_return(snap: DataSnapshot, day, symbol: str, horizon: int) -> float | None:
    """评测用：day 之后 horizon 个交易日的收益。**这里看未来是故意的。**"""
    view = snap.full_view()
    wide = view.prices.pivot_table(index="date", columns="symbol", values="close").sort_index()
    if symbol not in wide.columns:
        return None
    col = wide[symbol].ffill()
    idx = col.index.get_loc(day)
    if idx + horizon >= len(col):
        return None
    p0, p1 = col.iloc[idx], col.iloc[idx + horizon]
    if p0 <= 0:
        return None
    return float(p1 / p0 - 1.0)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def bootstrap_ci(values: list[float], n: int = 4000, alpha: float = 0.05) -> tuple[float, float] | None:
    if len(values) < 5:
        return None
    rng = random.Random(20261127)
    means = []
    k = len(values)
    for _ in range(n):
        means.append(sum(rng.choice(values) for _ in range(k)) / k)
    means.sort()
    lo = means[int(n * alpha / 2)]
    hi = means[int(n * (1 - alpha / 2))]
    return lo, hi


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2%}"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", default="2024-03-29,2024-06-28,2024-09-30,2024-12-31")
    ap.add_argument("--symbols", default="600519,000858,601318,000333,600036")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--deciders", default=",".join(DECIDERS))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个决策点（调试用）")
    args = ap.parse_args()

    load_dotenv()
    require_api_key()

    print("[1/3] 加载数据 ...")
    snap = build_snapshot()
    print(f"      {snap.describe()}")

    days = [d for d in (snap_to_trading_day(snap, x) for x in args.dates.split(",")) if d is not None]
    symbols = [s.strip().zfill(6) for s in args.symbols.split(",") if s.strip()]
    deciders = [d.strip() for d in args.deciders.split(",") if d.strip()]
    print(f"[2/3] 决策点：{len(days)} 个日期 × {len(symbols)} 只 = {len(days) * len(symbols)} 个/配置")
    for d in days:
        print(f"      {d.date()}")

    client = LLMClient(DEFAULT_RUN.llm)
    OUT.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    jsonl = OUT / f"m4_decisions_{run_id}.jsonl"
    jsonl.write_text("", encoding="utf-8")   # 新文件，不覆盖历史 run

    rows: list[dict] = []
    t_start = time.time()
    total = 0

    for day in days:
        ctx = build_context(snap, day, symbols)
        if not ctx.candidates:
            print(f"  [skip] {day.date()} 无可用标的")
            continue
        for dname in deciders:
            decider = make_decider(dname, client)
            for sym in ctx.candidates:
                total += 1
                t0 = time.time()
                res = decider.decide(ctx, sym)
                fwd = forward_return(snap, day, sym, args.horizon)

                side = res.proposal.side if res.proposal else None
                row = {
                    "day": str(day.date()),
                    "symbol": sym,
                    "decider": dname,
                    "side": side,
                    "confidence": res.proposal.confidence if res.proposal else None,
                    "shares": res.proposal.shares if res.proposal else None,
                    "ref_price": res.proposal.ref_price if res.proposal else None,
                    "admitted": res.admitted,
                    "error": res.error,
                    "problems": res.problems,
                    "repairs": res.repairs,
                    "n_evidence": len(res.proposal.evidence) if res.proposal else 0,
                    "evidence_refs": [e.ref for e in res.proposal.evidence] if res.proposal else [],
                    "n_calls": len(res.calls),
                    "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in res.calls),
                    "latency_s": round(res.elapsed_s, 2),
                    "forward_return": fwd,
                    "signed_return": (SIDE_SIGN.get(side, 0.0) * fwd) if (side and fwd is not None) else None,
                }
                rows.append(row)
                with jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

                mark = "OK " if row["admitted"] else "REJ"
                print(f"  [{mark}] {day.date()} {sym} {dname:<10s} "
                      f"{str(side):<5s} tok={row['tokens']:>5d} {row['latency_s']:>5.1f}s "
                      f"fwd={pct(fwd)}")

    elapsed = time.time() - t_start
    print(f"[3/3] 完成 {total} 条决策，用时 {elapsed / 60:.1f} 分钟")

    # ---------------- 汇总 ----------------
    report = analyze(rows, args.horizon, days, symbols, elapsed)
    (OUT / "m4_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print_report(report)
    print(f"\n  逐条记录 {jsonl}")
    print(f"  汇总 {OUT / 'm4_report.json'}")
    return 0


def analyze(rows: list[dict], horizon: int, days, symbols, elapsed: float) -> dict:
    by_decider: dict[str, list[dict]] = {}
    for r in rows:
        by_decider.setdefault(r["decider"], []).append(r)

    # --- 一致性：以 (day, symbol) 为单位，比较不同 decider 的 side ---
    pivot: dict[tuple[str, str], dict[str, str | None]] = {}
    for r in rows:
        pivot.setdefault((r["day"], r["symbol"]), {})[r["decider"]] = r["side"]

    names = sorted(by_decider)
    agree = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = [(v[a], v[b]) for v in pivot.values() if v.get(a) and v.get(b)]
            same = sum(1 for x, y in pairs if x == y)
            agree[f"{a} vs {b}"] = {
                "n": len(pairs),
                "agree": same,
                "rate": round(same / len(pairs), 4) if pairs else None,
            }

    # --- 每配置指标 ---
    per = {}
    for name, rs in by_decider.items():
        admitted = [r for r in rs if r["admitted"]]
        signed = [r["signed_return"] for r in rs if r["signed_return"] is not None]
        traded = [r["signed_return"] for r in rs
                  if r["signed_return"] is not None and r["side"] in ("buy", "sell")]
        sides = {}
        for r in rs:
            sides[str(r["side"])] = sides.get(str(r["side"]), 0) + 1

        ci = bootstrap_ci(signed)
        ci_traded = bootstrap_ci(traded)
        per[name] = {
            "n": len(rs),
            "admitted": len(admitted),
            "admitted_rate": round(len(admitted) / len(rs), 4) if rs else None,
            "total_tokens": sum(r["tokens"] for r in rs),
            "tokens_per_decision": round(sum(r["tokens"] for r in rs) / len(rs), 1) if rs else None,
            "calls_per_decision": round(sum(r["n_calls"] for r in rs) / len(rs), 2) if rs else None,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rs), 2) if rs else None,
            "p95_latency_s": round(sorted(r["latency_s"] for r in rs)[int(len(rs) * 0.95) - 1], 2)
                            if len(rs) >= 2 else None,
            "total_repairs": sum(r["repairs"] for r in rs),
            "side_distribution": sides,
            "mean_signed_return_all": round(statistics.mean(signed), 6) if signed else None,
            "mean_signed_return_traded": round(statistics.mean(traded), 6) if traded else None,
            "n_traded": len(traded),
            "ci95_all": ci,
            "ci95_traded": ci_traded,
            "hit_rate_traded": (round(sum(1 for x in traded if x > 0) / len(traded), 4)
                                if traded else None),
        }

    # --- 成本效益比 ---
    base = per.get("single", {})
    delta = {}
    for name in names:
        if name == "single" or not base:
            continue
        per_tok = per[name]["tokens_per_decision"] or 0
        base_tok = base["tokens_per_decision"] or 1
        delta[name] = {
            "token_multiplier": round(per_tok / base_tok, 2) if base_tok else None,
            "extra_tokens_per_decision": round(per_tok - base_tok, 1),
            "return_delta_vs_single": (
                None if per[name]["mean_signed_return_all"] is None
                or base["mean_signed_return_all"] is None
                else round(per[name]["mean_signed_return_all"] - base["mean_signed_return_all"], 6)
            ),
        }

    return {
        "metric": "M4",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "setup": {
            "days": [str(d.date()) for d in days],
            "symbols": symbols,
            "n_decision_points_per_decider": len(days) * len(symbols),
            "horizon_days": horizon,
            "wall_clock_minutes": round(elapsed / 60, 2),
        },
        "consistency": agree,
        "per_decider": per,
        "cost_effectiveness": delta,
        "caveats": [
            f"样本仅 {len(days) * len(symbols)} 个决策点/配置，不足以下统计结论，只能看方向。",
            "事后收益未扣交易成本，也未计仓位与执行约束，只反映方向判断质量。",
            "hold 计入 signed_return=0，会稀释均值；分列 mean_signed_return_traded 供对照。",
            "prompt 版本与模型版本固定，换任一项结果不可比。",
        ],
    }


def print_report(rep: dict) -> None:
    print("\n" + "=" * 88)
    print("  M4 架构消融")
    print("=" * 88)
    s = rep["setup"]
    print(f"  决策点：{s['n_decision_points_per_decider']} 个/配置 · "
          f"事后 {s['horizon_days']} 交易日 · 用时 {s['wall_clock_minutes']} 分钟")

    print("\n  --- 一致率 ---")
    for k, v in rep["consistency"].items():
        if v["rate"] is None:
            print(f"    {k:<24s} n=0")
        else:
            print(f"    {k:<24s} {v['rate']:.1%}  ({v['agree']}/{v['n']} 方向相同)")

    print("\n  --- 每配置指标 ---")
    hdr = f"    {'decider':<11s} {'admit':>6s} {'tok/决策':>9s} {'调用':>5s} {'P95延迟':>8s} " \
          f"{'修复':>4s} {'均值(全)':>9s} {'均值(交易)':>10s} {'胜率':>6s}"
    print(hdr)
    for name, m in rep["per_decider"].items():
        print(f"    {name:<11s} "
              f"{(m['admitted_rate'] or 0):>6.0%} "
              f"{(m['tokens_per_decision'] or 0):>9.0f} "
              f"{(m['calls_per_decision'] or 0):>5.1f} "
              f"{(f"{m['p95_latency_s']:.1f}s" if m['p95_latency_s'] is not None else 'n/a'):>8s} "
              f"{m['total_repairs']:>4d} "
              f"{pct(m['mean_signed_return_all']):>9s} "
              f"{pct(m['mean_signed_return_traded']):>10s} "
              f"{((m['hit_rate_traded'] or 0)):>5.0%}")

    print("\n  --- 成本效益（相对 single）---")
    for name, d in rep["cost_effectiveness"].items():
        print(f"    {name:<11s} token ×{d['token_multiplier']}  "
              f"(+{d['extra_tokens_per_decision']}/决策)  "
              f"收益差 {pct(d['return_delta_vs_single'])}")

    print("\n  --- 局限（必须一起看）---")
    for c in rep["caveats"]:
        print(f"    · {c}")


if __name__ == "__main__":
    raise SystemExit(main())
