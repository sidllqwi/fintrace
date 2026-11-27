"""FinTrace 命令行入口。

用法：
    python -m fintrace.cli fetch        # 拉数据（有缓存则跳过）
    python -m fintrace.cli validate     # 12 项数据校验
    python -m fintrace.cli backtest     # 回测 + 出净值曲线
    python -m fintrace.cli all          # 一条龙
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import BENCHMARK_KIND, BENCHMARK_SYMBOL, DEFAULT_RUN, RunConfig
from .data.snapshot import DataSnapshot
from .data.source import fetch_index, fetch_panel
from .data.validate import validate_panel
from .engine.backtest import run_backtest

OUT = Path("out")


def _build_snapshot(cfg: RunConfig, force: bool = False) -> DataSnapshot:
    print(f"[1/3] 拉取 {len(cfg.universe)} 只标的 + 基准 {cfg.benchmark} ...")
    panel = fetch_panel(cfg.universe, cfg.data.start, cfg.data.end,
                        cfg.data.adjust, cfg.data.cache_dir, force=force)

    if cfg.benchmark == BENCHMARK_SYMBOL and BENCHMARK_KIND == "index":
        bench = fetch_index(cfg.benchmark, cfg.data.start, cfg.data.end,
                            cfg.data.cache_dir, force=force)
    else:
        bench = fetch_panel((cfg.benchmark,), cfg.data.start, cfg.data.end,
                            cfg.data.adjust, cfg.data.cache_dir, force=force)
        bench = bench.drop(columns=["symbol"], errors="ignore")

    snap = DataSnapshot.build(panel, bench, cfg.fingerprint(),
                              meta={"source": "akshare.stock_zh_a_hist_em",
                                    "adjust": cfg.data.adjust,
                                    "start": cfg.data.start, "end": cfg.data.end})
    print(f"      {snap.describe()}")
    return snap


def cmd_fetch(cfg: RunConfig, force: bool) -> None:
    _build_snapshot(cfg, force)


def cmd_validate(cfg: RunConfig, force: bool) -> None:
    snap = _build_snapshot(cfg, force)
    view = snap.full_view()
    print("[2/3] 数据校验 ...")
    report = validate_panel(view.prices, view.benchmark)
    OUT.mkdir(exist_ok=True)
    report.to_json(str(OUT / "validation_report.json"))
    print(report.summary())
    print(f"      报告已写入 {OUT / 'validation_report.json'}")
    if not report.passed:
        print("[ABORT] 存在 error 级问题，回测拒绝运行。")
        sys.exit(1)


def cmd_backtest(cfg: RunConfig, force: bool, no_plot: bool) -> None:
    snap = _build_snapshot(cfg, force)
    view = snap.full_view()

    print("[2/3] 数据校验 ...")
    report = validate_panel(view.prices, view.benchmark)
    OUT.mkdir(exist_ok=True)
    report.to_json(str(OUT / "validation_report.json"))
    print(report.summary())
    if not report.passed:
        print("[ABORT] 存在 error 级问题，回测拒绝运行。")
        sys.exit(1)

    print("[3/3] 回测 ...")
    result = run_backtest(snap, cfg)
    result.nav_csv(str(OUT / "equity_curve.csv"))
    result.trades_csv(str(OUT / "trades.csv"))
    with open(OUT / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result.to_metrics_dict(), fh, ensure_ascii=False, indent=2, default=str)

    m = result.metrics
    print("\n===== 结果 =====")
    print(f"  区间        {m['start']} ~ {m['end']} ({m['years']} 年)")
    print(f"  期末净值    {m['final_nav']:,.0f}")
    print(f"  总收益      {m['total_return']:.2%}   基准 {m['benchmark_total_return']:.2%}")
    print(f"  年化        {m['cagr']:.2%}")
    print(f"  年化波动    {m['annual_vol']:.2%}")
    print(f"  夏普        {m['sharpe']}")
    print(f"  最大回撤    {m['max_drawdown']:.2%}")
    print(f"  年化超额    {m['annual_excess']:.2%}   IR {m['information_ratio']}")
    print(f"  交易        {m['n_trades']} 笔，跳过 {m['n_skipped']} 次")
    print(f"  成本合计    {m['total_cost']:,.0f} 元（佣金税 {m['total_fees']:,.0f} + 滑点 {m['total_slippage']:,.0f}）"
          f" = 初始资金 {m['cost_bps_on_initial']:.0f} bp")
    print(f"  run_id      {result.run_id}")
    print(f"  snapshot_id {result.snapshot_id}")
    print(f"\n  输出：{OUT}/equity_curve.csv, trades.csv, metrics.json, validation_report.json")

    if not no_plot:
        ew, n_ew = None, 0
        try:
            ew, n_ew = _equal_weight_nav(snap, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] 等权对照组计算失败: {exc}")
        try:
            _plot(result.nav, m, OUT / "equity_curve.png", cfg.benchmark, ew, n_ew)
        except ImportError:
            print("  [skip] 未安装 matplotlib，跳过出图")


def _equal_weight_nav(snap, cfg: RunConfig) -> tuple[pd.Series, int]:
    """等权买入持有的净值曲线 + 实际纳入的标的数。

    注意 `dropna(axis=1)`：某只股票首日无数据时，直接把它剔除，而不是用次日价格
    回填。回填会引入未来信息——**连对照组都不允许偷看未来**。
    代价是样本从 20 只变 19 只，所以图上标的数量必须如实写出来。
    """
    view = snap.full_view()
    c = view.prices.pivot_table(index="date", columns="symbol", values="close") \
        .sort_index().ffill().dropna(axis=1)
    if c.empty:
        return pd.Series(dtype="float64"), 0
    nav = (c / c.iloc[0]).mean(axis=1)
    return nav * cfg.strategy.initial_cash, int(c.shape[1])


def _plot(nav: pd.DataFrame, metrics: dict, path: Path, bench_label: str,
          ew_nav: pd.Series | None = None, n_ew: int = 0) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    d = pd.to_datetime(nav["date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(d, nav["nav"], label="Strategy (net of all costs)", color="#c0392b", lw=1.7, zorder=3)
    if ew_nav is not None and len(ew_nav):
        ax1.plot(ew_nav.index, ew_nav.values, label=f"Equal-weight hold {n_ew} (control)",
                 color="#e67e22", lw=1.3, ls="-.", zorder=2)
    ax1.plot(d, nav["benchmark_nav"], label=f"Benchmark {bench_label}",
             color="#7f8c8d", lw=1.2, ls="--", zorder=1)
    ax1.set_title("P1 baseline — momentum rotation. The orange line is the honest control: "
                  "most of the 'alpha' is stock picking, not strategy.", fontsize=10)
    ax1.set_ylabel("NAV (CNY)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    txt = (f"Strategy  total {metrics['total_return']:.1%}  CAGR {metrics['cagr']:.1%}\n"
           f"Benchmark total {metrics['benchmark_total_return']:.1%}\n"
           f"Sharpe {metrics['sharpe']}   MaxDD {metrics['max_drawdown']:.1%}\n"
           f"Cost {metrics['total_cost']:,.0f} CNY ({metrics['cost_bps_on_initial']:.0f} bp)")
    ax1.text(0.985, 0.03, txt, transform=ax1.transAxes, fontsize=8, va="bottom", ha="right",
             bbox=dict(boxstyle="round", fc="white", ec="#bdc3c7", alpha=0.92))

    peak = nav["nav"].cummax()
    dd = nav["nav"] / peak - 1.0
    ax2.fill_between(d, dd * 100, 0, color="#c0392b", alpha=0.35)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  图已保存 {path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fintrace", description="FinTrace P1")
    p.add_argument("cmd", choices=["fetch", "validate", "backtest", "all"], nargs="?", default="all")
    p.add_argument("--force", action="store_true", help="忽略缓存重新拉取")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--start", default=DEFAULT_RUN.data.start)
    p.add_argument("--end", default=DEFAULT_RUN.data.end)
    p.add_argument("--top-k", type=int, default=DEFAULT_RUN.strategy.top_k)
    p.add_argument("--lookback", type=int, default=DEFAULT_RUN.strategy.lookback_days)
    p.add_argument("--rebalance", type=int, default=DEFAULT_RUN.strategy.rebalance_days)
    args = p.parse_args(argv)

    cfg = RunConfig(
        data=type(DEFAULT_RUN.data)(start=args.start, end=args.end),
        strategy=type(DEFAULT_RUN.strategy)(
            lookback_days=args.lookback,
            rebalance_days=args.rebalance,
            top_k=args.top_k,
        ),
    )

    if args.cmd == "fetch":
        cmd_fetch(cfg, args.force)
    elif args.cmd == "validate":
        cmd_validate(cfg, args.force)
    elif args.cmd == "backtest":
        cmd_backtest(cfg, args.force, args.no_plot)
    else:
        cmd_backtest(cfg, args.force, args.no_plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
