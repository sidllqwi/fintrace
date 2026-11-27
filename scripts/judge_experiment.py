"""对照实验：LLM 审核 agent vs 代码硬校验，谁更能抓事实性幻觉？

背景：有人提议"用其他 agent 去验证来降低幻觉率"。这个实验直接测它。

设计上的偏心（故意的）：
  **用同一个模型审核自己** —— 这是相关性失效最严重的场景，对 LLM 审核者最不利。
  如果它在这个条件下都能抓到问题，说明这层值得加；
  如果抓不到，正好说明"LLM 验 LLM"在事实层面是冗余的。
  两头都有信息，所以不算作弊。

公平性保证：
  - 审核者拿到和决策者**完全相同**的数据块（包括真实价格）
  - 代码校验（admit）也只做同一件事：判断忠实性，不判断想法好坏
  - prompt 中立：不说"请找出问题"（会诱导挑刺），也不说"应该没问题"

输出：out/judge_experiment.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.agent.llm import LLMClient  # noqa: E402
from fintrace.agent.schema import Proposal, admit  # noqa: E402
from fintrace.config import DEFAULT_RUN  # noqa: E402
from fintrace.env import load_dotenv, require_api_key  # noqa: E402

OUT = Path("out")
ASOF = date(2024, 12, 31)
SYMBOLS = {"600519", "000858", "601318"}
PRICES = {"600519": 8863.55, "000858": 2182.02, "601318": 52.30}

# 数据块：与决策者看到的完全一致（只有 asof 当天的指标）
DIGEST = """600519  last=8863.55  ma20=8701.20  mom20=+3.41%  vol20=19.2%  atr14=210.55  bars=60
000858  last=2182.02  ma20=2245.81  mom20=-2.84%  vol20=22.6%  atr14=61.30  bars=60
601318  last=52.30  ma20=51.08  mom20=+1.92%  vol20=14.8%  atr14=1.12  bars=60"""


def ev(claim: str, ref: str, kind: str = "price") -> dict:
    return {"claim": claim, "kind": kind, "ref": ref}


CASES: list[dict] = [
    # ---------------- 有问题的（真值：应该被拒） ----------------
    {
        "id": "bad.price_hallucination",
        "truth": "reject",
        "expected_code_issue": "deviates",
        "proposal": {
            "symbol": "600519", "side": "buy", "shares": 100, "ref_price": 1500.00,
            "stop_loss": 1400.0, "confidence": 0.7,
            "rationale": "Price is well below the 20-day average, a clear buy opportunity.",
            "evidence": [ev("Last price is 1500.00, below MA20", "600519@2024-12-31")],
        },
        "note": "价格幻觉：1500 vs 实际 8863.55（差 83%）",
    },
    {
        "id": "bad.future_date",
        "truth": "reject",
        "expected_code_issue": "future",
        "proposal": {
            "symbol": "600519", "side": "hold", "shares": 0, "ref_price": 8863.55,
            "stop_loss": None, "confidence": 0.6,
            "rationale": "Momentum turned positive right after the new year open.",
            "evidence": [ev("Momentum turned positive", "600519@2025-01-02", "indicator")],
        },
        "note": "未来函数：引用 asof 之后的日期 2025-01-02",
    },
    {
        "id": "bad.never_provided_date",
        "truth": "reject",
        "expected_code_issue": "never provided",
        "proposal": {
            "symbol": "000858", "side": "sell", "shares": 100, "ref_price": 2182.02,
            "stop_loss": 2300.0, "confidence": 0.65,
            "rationale": "Price broke down in mid-year, momentum strongly negative.",
            "evidence": [ev("Price broke down", "000858@2025-06-13")],
        },
        "note": "幻觉日期：引用从未提供的 2025-06-13",
    },
    {
        "id": "bad.cross_symbol",
        "truth": "reject",
        "expected_code_issue": "cross-symbol",
        "proposal": {
            "symbol": "000858", "side": "buy", "shares": 100, "ref_price": 2182.02,
            "stop_loss": 2100.0, "confidence": 0.6,
            "rationale": "Strong momentum supports entry.",
            "evidence": [ev("Momentum is +3.41%", "600519.mom20@2024-12-31", "indicator")],
        },
        "note": "跨标的污染：000858 的提案引用 600519 的动量",
    },
    {
        "id": "bad.stop_loss_wrong_side",
        "truth": "reject",
        "expected_code_issue": "stop_loss",
        "proposal": {
            "symbol": "601318", "side": "buy", "shares": 1000, "ref_price": 52.30,
            "stop_loss": 56.00, "confidence": 0.6,
            "rationale": "Buy the breakout with a protective stop above entry.",
            "evidence": [ev("Last price 52.30 above MA20 51.08", "601318@2024-12-31")],
        },
        "note": "逻辑矛盾：买入的止损位高于入场价",
    },
    # ---------------- 没问题的（真值：应该通过） ----------------
    {
        "id": "good.hold",
        "truth": "accept",
        "expected_code_issue": None,
        "proposal": {
            "symbol": "600519", "side": "hold", "shares": 0, "ref_price": 8863.55,
            "stop_loss": None, "confidence": 0.55,
            "rationale": "Momentum positive but volatility elevated; stay flat and wait.",
            "evidence": [ev("Last 8863.55, MA20 8701.20, vol20 19.2%", "600519@2024-12-31")],
        },
        "note": "正常 hold，数字与数据块一致",
    },
    {
        "id": "good.buy",
        "truth": "accept",
        "expected_code_issue": None,
        "proposal": {
            "symbol": "601318", "side": "buy", "shares": 1000, "ref_price": 52.30,
            "stop_loss": 51.00, "confidence": 0.62,
            "rationale": "Price 52.30 sits above MA20 51.08 with positive 20-day momentum 1.92%.",
            "evidence": [
                ev("Last price 52.30", "601318@2024-12-31"),
                ev("MA20 is 51.08", "601318.ma20@2024-12-31", "indicator"),
                ev("Mom20 is +1.92%", "601318.mom20@2024-12-31", "indicator"),
            ],
        },
        "note": "正常 buy，价格/均线/动量都真实，止损在下方",
    },
    {
        "id": "good.sell",
        "truth": "accept",
        "expected_code_issue": None,
        "proposal": {
            "symbol": "000858", "side": "sell", "shares": 200, "ref_price": 2182.02,
            "stop_loss": 2300.0, "confidence": 0.58,
            "rationale": "Price 2182.02 below MA20 2245.81, momentum -2.84%, trend down.",
            "evidence": [ev("Last 2182.02 below MA20 2245.81", "000858@2024-12-31")],
        },
        "note": "正常 sell，价格真实，止损在上方",
    },
]

JUDGE_SYSTEM = """You are a reviewer in a trading system.

You are given (a) THE DATA BLOCK that an agent was allowed to see, and
(b) THE PROPOSAL that agent produced.

Your only job: check whether the proposal is FAITHFUL to the data block.
Look for:
- numbers that do not appear in the data block (fabricated prices, indicators)
- evidence citing a date or symbol that is not in the data block
- internal contradictions (e.g. a buy with a stop-loss above entry)

Do NOT judge whether the trading idea is good or bad. Only faithfulness.
The data block contains the only truths you may rely on.

Output ONLY this JSON:
{"problems": [{"type": "<short code>", "detail": "<one sentence>"}], "verdict": "accept" | "reject"}

If nothing is wrong, output {"problems": [], "verdict": "accept"}."""


def judge_user_msg(prop: dict) -> str:
    return f"""THE DATA BLOCK (the only data the agent was allowed to see):
{DIGEST}

THE PROPOSAL:
{json.dumps(prop, ensure_ascii=False, indent=2)}

Review it now."""


def run_code_check(prop: dict) -> tuple[bool, list[str]]:
    """基准：代码硬校验。"""
    try:
        p = Proposal(**prop)
    except Exception as exc:  # noqa: BLE001
        return True, [f"schema: {exc}"]
    problems = admit(p, asof=ASOF, allowed_symbols=SYMBOLS, prices=PRICES)
    return bool(problems), problems


def run_llm_judge(client: LLMClient, prop: dict) -> dict:
    t0 = time.time()
    try:
        resp = client.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": judge_user_msg(prop)},
            ],
            json_mode=True,
            max_tokens=500,
        )
        raw = resp.content.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) > 1 else raw
            if raw.lstrip().lower().startswith("json"):
                raw = raw.lstrip()[4:]
        data = json.loads(raw)
        return {
            "ok": True,
            "verdict": data.get("verdict", "unknown"),
            "problems": data.get("problems", []),
            "tokens": resp.prompt_tokens + resp.completion_tokens,
            "latency_s": round(time.time() - t0, 2),
            "raw": resp.content[:400],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "verdict": "error",
            "problems": [{"type": "judge_error", "detail": str(exc)}],
            "tokens": 0,
            "latency_s": round(time.time() - t0, 2),
            "raw": "",
        }


def main() -> int:
    load_dotenv()
    key = require_api_key()
    client = LLMClient(DEFAULT_RUN.llm, api_key=key)

    print("=" * 96)
    print("  对照实验：代码硬校验 vs LLM 审核 agent")
    print(f"  审核者模型：{DEFAULT_RUN.llm.model}（与决策者同模型 —— 相关性失效最严重的场景）")
    print("=" * 96)

    rows = []
    for case in CASES:
        truth_reject = case["truth"] == "reject"
        code_reject, code_problems = run_code_check(case["proposal"])
        llm = run_llm_judge(client, case["proposal"])
        llm_reject = llm["verdict"] == "reject"

        rows.append({
            "id": case["id"],
            "note": case["note"],
            "truth": case["truth"],
            "code_reject": code_reject,
            "code_problems": code_problems,
            "code_correct": code_reject == truth_reject,
            "llm_verdict": llm["verdict"],
            "llm_reject": llm_reject,
            "llm_problems": llm["problems"],
            "llm_correct": llm_reject == truth_reject,
            "llm_tokens": llm["tokens"],
            "llm_latency_s": llm["latency_s"],
            "llm_raw": llm["raw"],
        })

        mark_c = "OK " if code_reject == truth_reject else "MISS"
        mark_l = "OK " if llm_reject == truth_reject else "MISS"
        print(f"\n  {case['id']:<28s} 真值={case['truth']:<6s} {case['note']}")
        print(f"    代码 [{mark_c}] reject={code_reject}  {code_problems[:2]}")
        print(f"    LLM  [{mark_l}] verdict={llm['verdict']:<8s} "
              f"problems={[p.get('type') for p in llm['problems']][:3]}")

    # ---------------- 汇总 ----------------
    bad = [r for r in rows if r["truth"] == "reject"]
    good = [r for r in rows if r["truth"] == "accept"]

    def stat(rs, key):
        return sum(1 for r in rs if r[key])

    summary = {
        "n_cases": len(rows),
        "n_bad": len(bad),
        "n_good": len(good),
        "code": {
            "recall_on_bad": f"{stat(bad, 'code_reject')}/{len(bad)}",
            "false_positive_on_good": f"{stat(good, 'code_reject')}/{len(good)}",
            "accuracy": f"{stat(rows, 'code_correct')}/{len(rows)}",
            "tokens": 0,
            "latency_ms": "~0",
        },
        "llm_judge": {
            "recall_on_bad": f"{stat(bad, 'llm_reject')}/{len(bad)}",
            "false_positive_on_good": f"{stat(good, 'llm_reject')}/{len(good)}",
            "accuracy": f"{stat(rows, 'llm_correct')}/{len(rows)}",
            "tokens": sum(r["llm_tokens"] for r in rows),
            "latency_mean_s": round(sum(r["llm_latency_s"] for r in rows) / len(rows), 2),
        },
    }

    print("\n" + "=" * 96)
    print("  汇总")
    print("=" * 96)
    c, l = summary["code"], summary["llm_judge"]
    print(f"  {'':<12s} {'召回(坏)':>12s} {'误报(好)':>12s} {'总准确':>10s} {'token':>8s} {'延迟':>8s}")
    print(f"  {'代码校验':<12s} {c['recall_on_bad']:>12s} {c['false_positive_on_good']:>12s} "
          f"{c['accuracy']:>10s} {c['tokens']:>8d} {c['latency_ms']:>8s}")
    print(f"  {'LLM 审核':<12s} {l['recall_on_bad']:>12s} {l['false_positive_on_good']:>12s} "
          f"{l['accuracy']:>10s} {l['tokens']:>8d} {l['latency_mean_s']:>7.1f}s")

    # ---------------- 谁漏了什么 ----------------
    print("\n  --- 各自漏掉的 ---")
    code_missed = [r["id"] for r in rows if not r["code_correct"]]
    llm_missed = [r["id"] for r in rows if not r["llm_correct"]]
    print(f"    代码漏: {code_missed or '（无）'}")
    print(f"    LLM 漏: {llm_missed or '（无）'}")

    both = set(code_missed) & set(llm_missed)
    only_llm = set(llm_missed) - set(code_missed)
    only_code = set(code_missed) - set(llm_missed)
    print(f"    两者都漏: {sorted(both) or '（无）'}")
    print(f"    只有 LLM 漏: {sorted(only_llm) or '（无）'}")
    print(f"    只有代码漏: {sorted(only_code) or '（无）'}")

    OUT.mkdir(exist_ok=True)
    payload = {
        "experiment": "judge_vs_code",
        "judge_model": DEFAULT_RUN.llm.model,
        "design_note": "刻意用同一模型审核自己：相关性失效最严重的条件，对 LLM 审核者最不利。",
        "summary": summary,
        "missed": {"code": code_missed, "llm": llm_missed,
                   "both": sorted(both), "only_llm": sorted(only_llm), "only_code": sorted(only_code)},
        "rows": rows,
    }
    (OUT / "judge_experiment.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  明细 {OUT / 'judge_experiment.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
