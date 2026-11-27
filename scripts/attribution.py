"""归因分析：把策略收益拆成「样本选择」「因子」「成本」三块。

为什么要做这个：
  一个跑出 216% 的回测，如果直接写进简历，等于自曝。
  真正该回答的问题是：**这些收益里，有多少是这个策略挣的？**
  本项目标的池是主观选定的 20 只行业龙头，等权买入持有本身就大幅跑赢沪深300。
  不把这块剥离出来，"超额收益"就是自欺欺人。

输出：out/attribution.json + 控制台表格。
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.config import DEFAULT_RUN, CostConfig, RunConfig  # noqa: E402
from fintrace.data.snapshot import DataSnapshot  # noqa: E402
from fintrace.data.source import fetch_index, fetch_panel  # noqa: E402
from fintrace.engine.backtest import run_backtest  # noqa: E402

OUT = Path("out")


def ann(total: float, years: float) -> float:
    return (1.0 + total) ** (1.0 / years) - 1.0


def main() -> int:
    cfg = DEFAULT_RUN
    print("加载数据 ...")
    panel = fetch_panel(cfg.universe, cfg.data.start, cfg.data.end,
                        cfg.data.adjust, cfg.data.cache_dir, verbose=False)
    bench = fetch_index(cfg.benchmark, cfg.data.start, cfg.data.end, cfg.data.cache_dir)
    snap = DataSnapshot.build(panel, bench, cfg.fingerprint())
    full = snap.full_view()

    # ---- 1. 基准：沪深300 ----
    b = full.benchmark.set_index("date")["close"].sort_index()
    years = (b.index[-1] - b.index[0]).days / 365.25
    bench_total = float(b.iloc[-1] / b.iloc[0] - 1.0)

    # ---- 2. 样本内等权买入持有（不加任何策略）----
    # dropna 而非 bfill：首日无数据的标的直接剔除，不用次日价格回填（那会偷看未来）
    c_all = full.prices.pivot_table(index="date", columns="symbol", values="close").sort_index()
    c = c_all.ffill().dropna(axis=1)
    n_ew = int(c.shape[1])
    ew = (c / c.iloc[0]).mean(axis=1)
    ew_total = float(ew.iloc[-1] - 1.0)

    # ---- 3. 策略：含成本 ----
    print("回测（含成本）...")
    res_net = run_backtest(snap, cfg, verbose=False)

    # ---- 4. 策略：零成本（毛收益）----
    print("回测（零成本，用于拆解）...")
    zero = CostConfig(commission_rate=0.0, commission_min=0.0,
                      stamp_duty_sell=0.0, transfer_fee=0.0,
                      slippage_tiers=((0.0, 0.0),))
    cfg_gross = replace(cfg, cost=zero)
    res_gross = run_backtest(snap, cfg_gross, verbose=False)

    net_total = float(res_net.metrics["total_return"])
    gross_total = float(res_gross.metrics["total_return"])

    # ---- 5. 拆解 ----
    # 样本选择贡献 = 等权持有 - 沪深300
    pick = ew_total - bench_total
    # 因子毛贡献 = 策略毛 - 等权持有
    alpha_gross = gross_total - ew_total
    # 成本侵蚀（负数）= 策略净 - 策略毛
    cost_drag = net_total - gross_total
    alpha_net = net_total - ew_total

    table = {
        "period": {"start": str(b.index[0].date()), "end": str(b.index[-1].date()), "years": round(years, 3)},
        "universe_n": n_ew,
        "levels": {
            "benchmark_hs300": {"total": round(bench_total, 6), "annual": round(ann(bench_total, years), 6)},
            "equal_weight_universe": {"total": round(ew_total, 6), "annual": round(ann(ew_total, years), 6)},
            "strategy_gross": {"total": round(gross_total, 6), "annual": round(ann(gross_total, years), 6)},
            "strategy_net": {"total": round(net_total, 6), "annual": round(ann(net_total, years), 6)},
        },
        "decomposition_total": {
            "sample_selection": round(pick, 6),
            "factor_gross_alpha": round(alpha_gross, 6),
            "cost_drag": round(cost_drag, 6),
            "factor_net_alpha": round(alpha_net, 6),
            "check_sum": round(pick + alpha_gross + cost_drag, 6),
            "should_equal": round(net_total - bench_total, 6),
        },
        "decomposition_annual": {
            "sample_selection": round(ann(ew_total, years) - ann(bench_total, years), 6),
            "factor_gross_alpha": round(ann(gross_total, years) - ann(ew_total, years), 6),
            "cost_drag": round(ann(net_total, years) - ann(gross_total, years), 6),
            "factor_net_alpha": round(ann(net_total, years) - ann(ew_total, years), 6),
        },
        "trading": {
            "n_trades_net": res_net.metrics["n_trades"],
            "n_skipped": res_net.metrics["n_skipped"],
            "total_cost_cny": res_net.metrics["total_cost"],
            "cost_bps_on_initial": res_net.metrics["cost_bps_on_initial"],
            "avg_positions": res_net.metrics["avg_positions"],
        },
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "attribution.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    d = table["decomposition_annual"]
    L = table["levels"]
    print("\n" + "=" * 62)
    print(f"  归因分析  {table['period']['start']} ~ {table['period']['end']}  ({years:.2f} 年)")
    print("=" * 62)
    print(f"  {'沪深300 指数':<20s} 累计 {L['benchmark_hs300']['total']:>9.2%}   年化 {L['benchmark_hs300']['annual']:>7.2%}")
    print(f"  {f'{n_ew} 只等权买入持有':<19s} 累计 {L['equal_weight_universe']['total']:>9.2%}   年化 {L['equal_weight_universe']['annual']:>7.2%}")
    print(f"  {'策略（毛，零成本）':<19s} 累计 {L['strategy_gross']['total']:>9.2%}   年化 {L['strategy_gross']['annual']:>7.2%}")
    print(f"  {'策略（净，含成本）':<19s} 累计 {L['strategy_net']['total']:>9.2%}   年化 {L['strategy_net']['annual']:>7.2%}")
    print("-" * 62)
    print("  年化超额拆解（相对沪深300）：")
    print(f"    样本选择（选这 {n_ew} 只本身）      {d['sample_selection']:>+8.2%}")
    print(f"    动量因子毛贡献               {d['factor_gross_alpha']:>+8.2%}")
    print(f"    交易成本侵蚀                 {d['cost_drag']:>+8.2%}")
    print(f"    ------------------------------")
    print(f"    动量因子净贡献               {d['factor_net_alpha']:>+8.2%}")
    print(f"    合计                         {d['sample_selection'] + d['factor_gross_alpha'] + d['cost_drag']:>+8.2%}")
    print("=" * 62)
    print(f"  交易 {table['trading']['n_trades_net']} 笔 / 跳过 {table['trading']['n_skipped']} 次")
    print(f"  成本 {table['trading']['total_cost_cny']:,.0f} 元 = 初始资金 {table['trading']['cost_bps_on_initial']:.0f} bp")
    print(f"\n  结论：{_verdict(d, n_ew)}")
    print(f"  已写入 {OUT / 'attribution.json'}")
    return 0


def _verdict(d: dict, n_ew: int) -> str:
    pick, alpha, cost = d["sample_selection"], d["factor_gross_alpha"], d["cost_drag"]
    parts: list[str] = []

    ratio = abs(pick) / abs(alpha) if alpha else float("inf")
    if ratio > 0.8:
        parts.append(
            f"样本选择 {pick:+.2%} 与动量因子毛贡献 {alpha:+.2%} 量级相当——"
            f"不挑这 {n_ew} 只、直接等权持有就能拿到大部分超额。"
        )
    elif ratio < 0.3:
        parts.append(f"超额主要来自策略本身（因子 {alpha:+.2%} vs 样本 {pick:+.2%}）。")
    else:
        parts.append(f"样本选择 {pick:+.2%} 与因子贡献 {alpha:+.2%} 都不可忽略。")

    if alpha:
        eaten = abs(cost) / abs(alpha)
        parts.append(f"成本侵蚀毛 alpha 的 {eaten:.0%}。")
    return "".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
