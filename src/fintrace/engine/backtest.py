"""事件驱动回测。

时序约定（这是防未来函数的第一道闸，也是最容易被破坏的一道）：
  T 日收盘后 → 用 T 日及之前的数据算信号 → T+1 日开盘价成交

现实约束（P1 就带，不留给"以后再说"）：
  - 开盘涨停买不进、开盘跌停卖不掉
  - 停牌当日不可交易
  - 最小交易单位 1 手 = 100 股
  - 滑点修正成交价，费用独立计现金流
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..data.snapshot import DataSnapshot, canonical_bytes, canonical_json
from . import costs as cost_mod
from .indicators import select_top_k


@dataclass
class Trade:
    date: pd.Timestamp
    symbol: str
    side: str
    ref_price: float
    exec_price: float
    shares: float
    notional: float
    commission: float
    stamp_duty: float
    transfer_fee: float
    slippage_cost: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "date": self.date.strftime("%Y-%m-%d"),
            "symbol": self.symbol,
            "side": self.side,
            "ref_price": round(self.ref_price, 4),
            "exec_price": round(self.exec_price, 4),
            "shares": int(self.shares),
            "notional": round(self.notional, 2),
            "commission": round(self.commission, 2),
            "stamp_duty": round(self.stamp_duty, 2),
            "transfer_fee": round(self.transfer_fee, 3),
            "slippage_cost": round(self.slippage_cost, 2),
            "reason": self.reason,
        }


@dataclass
class BacktestResult:
    nav: pd.DataFrame
    trades: list[Trade]
    metrics: dict
    run_id: str
    snapshot_id: str
    skipped: list[dict] = field(default_factory=list)

    def nav_csv(self, path: str) -> None:
        self.nav.to_csv(path, index=False, encoding="utf-8")

    def trades_csv(self, path: str) -> None:
        pd.DataFrame([t.to_dict() for t in self.trades]).to_csv(path, index=False, encoding="utf-8")

    def to_metrics_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "snapshot_id": self.snapshot_id,
            "metrics": self.metrics,
            "n_trades": len(self.trades),
            "n_skipped": len(self.skipped),
            "skipped_sample": self.skipped[:20],
        }


# ---------------------------------------------------------------------------
def _wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot_table(index="date", columns="symbol", values=col, aggfunc="last").sort_index()


def _last_known(wide: pd.DataFrame) -> pd.DataFrame:
    """前向填充：停牌日沿用最近收盘价做 mark-to-market（不用于成交）。"""
    return wide.ffill()


def compute_metrics(nav: pd.DataFrame, rf: float = 0.02) -> dict:
    if nav.empty or len(nav) < 2:
        return {}

    n = nav["nav"].to_numpy(dtype=float)
    b = nav["benchmark_nav"].to_numpy(dtype=float)
    dates = pd.to_datetime(nav["date"])
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    if years <= 0:
        return {}

    total_ret = n[-1] / n[0] - 1.0
    bench_ret = b[-1] / b[0] - 1.0
    cagr = (n[-1] / n[0]) ** (1 / years) - 1.0

    r = np.diff(n) / n[:-1]
    br = np.diff(b) / b[:-1]
    vol = float(np.std(r, ddof=1) * math.sqrt(252)) if len(r) > 1 else 0.0
    bvol = float(np.std(br, ddof=1) * math.sqrt(252)) if len(br) > 1 else 0.0
    sharpe = (cagr - rf) / vol if vol > 0 else float("nan")

    peak = np.maximum.accumulate(n)
    dd = n / peak - 1.0
    max_dd = float(dd.min())

    ann_excess = cagr - ((b[-1] / b[0]) ** (1 / years) - 1.0)
    te = float(np.std(r - br, ddof=1) * math.sqrt(252)) if len(r) > 1 else 0.0
    ir = ann_excess / te if te > 0 else float("nan")

    return {
        "start": dates.iloc[0].strftime("%Y-%m-%d"),
        "end": dates.iloc[-1].strftime("%Y-%m-%d"),
        "years": round(years, 3),
        "total_return": round(total_ret, 6),
        "benchmark_total_return": round(bench_ret, 6),
        "cagr": round(cagr, 6),
        "annual_vol": round(vol, 6),
        "benchmark_annual_vol": round(bvol, 6),
        "sharpe": None if np.isnan(sharpe) else round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "annual_excess": round(ann_excess, 6),
        "tracking_error": round(te, 6),
        "information_ratio": None if np.isnan(ir) else round(ir, 4),
        "final_nav": round(float(n[-1]), 2),
    }


def run_backtest(snapshot: DataSnapshot, cfg: RunConfig, verbose: bool = True) -> BacktestResult:
    st, cc = cfg.strategy, cfg.cost
    dates = snapshot.trading_dates()
    if len(dates) < st.lookback_days + 2:
        raise ValueError(f"not enough trading days: {len(dates)}")

    full = snapshot.full_view()
    open_w = _wide(full.prices, "open")
    close_w = _last_known(_wide(full.prices, "close"))
    raw_close_w = _wide(full.prices, "close")
    bench_close = full.benchmark.set_index("date")["close"].sort_index()

    cash = st.initial_cash
    positions: dict[str, float] = {}
    trades: list[Trade] = []
    skipped: list[dict] = []
    rows: list[dict] = []
    pending: list[str] | None = None
    pending_nav: float = st.initial_cash

    def price_at(w: pd.DataFrame, dt: pd.Timestamp, sym: str) -> float | None:
        if sym not in w.columns or dt not in w.index:
            return None
        v = w.at[dt, sym]
        return None if pd.isna(v) else float(v)

    def total_equity(dt: pd.Timestamp, use_open: bool) -> float:
        w = open_w if use_open else close_w
        val = cash
        for sym, sh in positions.items():
            px = price_at(w, dt, sym)
            if px is None:
                px = price_at(close_w, dt, sym) or 0.0
            val += sh * px
        return val

    def do_sell(dt: pd.Timestamp, sym: str, shares: float, reason: str) -> None:
        nonlocal cash
        ref = price_at(open_w, dt, sym)
        prev = price_at(close_w, dates[dates.get_loc(dt) - 1], sym) if dates.get_loc(dt) > 0 else None
        if ref is None:
            skipped.append({"date": dt.strftime("%Y-%m-%d"), "symbol": sym, "side": "sell", "reason": "suspended"})
            return
        if prev and cost_mod.is_limit_down(prev, ref):
            skipped.append({"date": dt.strftime("%Y-%m-%d"), "symbol": sym, "side": "sell", "reason": "limit_down"})
            return
        notional = ref * shares
        ex = cost_mod.execution_price(ref, "sell", notional, cc)
        gross = ex * shares
        fees = cost_mod.compute_fees(gross, "sell", cc)
        cash += gross - fees.total
        positions[sym] = positions.get(sym, 0.0) - shares
        if positions[sym] <= 1e-9:
            positions.pop(sym, None)
        trades.append(Trade(dt, sym, "sell", ref, ex, shares, gross,
                            fees.commission, fees.stamp_duty, fees.transfer_fee,
                            cost_mod.slippage_cost(ref, ex, shares), reason))

    def do_buy(dt: pd.Timestamp, sym: str, shares: float, reason: str) -> None:
        nonlocal cash
        shares = math.floor(shares / 100.0) * 100.0
        if shares < 100:
            return
        ref = price_at(open_w, dt, sym)
        prev = price_at(close_w, dates[dates.get_loc(dt) - 1], sym) if dates.get_loc(dt) > 0 else None
        if ref is None:
            skipped.append({"date": dt.strftime("%Y-%m-%d"), "symbol": sym, "side": "buy", "reason": "suspended"})
            return
        if prev and cost_mod.is_limit_up(prev, ref):
            skipped.append({"date": dt.strftime("%Y-%m-%d"), "symbol": sym, "side": "buy", "reason": "limit_up"})
            return
        notional = ref * shares
        ex = cost_mod.execution_price(ref, "buy", notional, cc)
        gross = ex * shares
        fees = cost_mod.compute_fees(gross, "buy", cc)
        if gross + fees.total > cash:
            affordable = math.floor(cash / (ex * (1 + cc.commission_rate + cc.transfer_fee)) / 100.0) * 100.0
            if affordable < 100:
                skipped.append({"date": dt.strftime("%Y-%m-%d"), "symbol": sym, "side": "buy", "reason": "insufficient_cash"})
                return
            shares = affordable
            gross = ex * shares
            fees = cost_mod.compute_fees(gross, "buy", cc)
        cash -= gross + fees.total
        positions[sym] = positions.get(sym, 0.0) + shares
        trades.append(Trade(dt, sym, "buy", ref, ex, shares, gross,
                            fees.commission, fees.stamp_duty, fees.transfer_fee,
                            cost_mod.slippage_cost(ref, ex, shares), reason))

    def rebalance(dt: pd.Timestamp, targets: list[str], base_nav: float) -> None:
        if not targets:
            return
        eq = total_equity(dt, use_open=True)
        per = (eq if eq > 0 else base_nav) / len(targets)
        # 先卖：不在目标里的，以及超配的
        for sym in list(positions):
            if sym not in targets:
                do_sell(dt, sym, positions[sym], "exit_not_in_target")
        for sym in targets:
            px = price_at(open_w, dt, sym)
            if px is None:
                continue
            want = math.floor(per / px / 100.0) * 100.0
            have = positions.get(sym, 0.0)
            if have > want and want >= 0:
                do_sell(dt, sym, have - want, "trim_to_target")
        # 再买
        for sym in targets:
            px = price_at(open_w, dt, sym)
            if px is None:
                continue
            want = math.floor(per / px / 100.0) * 100.0
            have = positions.get(sym, 0.0)
            if want > have:
                do_buy(dt, sym, want - have, "build_to_target")

    # ---- 主循环 ----
    for i, dt in enumerate(dates):
        dt = pd.Timestamp(dt)

        if pending is not None:
            rebalance(dt, pending, pending_nav)
            pending = None

        eq = total_equity(dt, use_open=False)
        bpx = bench_close.get(dt, np.nan)
        rows.append({
            "date": dt,
            "nav": eq,
            "cash": cash,
            "position_value": eq - cash,
            "n_positions": len(positions),
            "benchmark_nav": float(bpx) if not pd.isna(bpx) else np.nan,
        })

        if i % st.rebalance_days == 0 and i < len(dates) - 1:
            view = snapshot.as_of(dt)  # 物理截断：只有 dt 及之前
            cm = view.close_matrix()
            pending = select_top_k(cm, st.lookback_days, st.top_k)
            pending_nav = eq

    nav_df = pd.DataFrame(rows)
    nav_df["benchmark_nav"] = nav_df["benchmark_nav"].ffill()
    first_b = nav_df["benchmark_nav"].iloc[0]
    if not pd.isna(first_b) and first_b > 0:
        nav_df["benchmark_nav"] = nav_df["benchmark_nav"] / first_b * st.initial_cash
    nav_df["excess_nav"] = nav_df["nav"] - nav_df["benchmark_nav"]

    metrics = compute_metrics(nav_df)
    total_cost = sum(t.commission + t.stamp_duty + t.transfer_fee for t in trades)
    total_slip = sum(t.slippage_cost for t in trades)
    metrics["n_trades"] = len(trades)
    metrics["n_skipped"] = len(skipped)
    metrics["total_fees"] = round(total_cost, 2)
    metrics["total_slippage"] = round(total_slip, 2)
    metrics["total_cost"] = round(total_cost + total_slip, 2)
    metrics["cost_bps_on_initial"] = round((total_cost + total_slip) / st.initial_cash * 10_000, 2)
    metrics["avg_positions"] = round(float(nav_df["n_positions"].mean()), 2)

    run_id = hashlib.sha256(
        canonical_bytes(nav_df[["date", "nav", "cash", "n_positions"]], ["date", "nav", "cash", "n_positions"])
        + canonical_json([t.to_dict() for t in trades])
        + canonical_json(metrics)
    ).hexdigest()[:16]

    if verbose:
        print(f"  run_id={run_id} trades={len(trades)} skipped={len(skipped)} "
              f"final_nav={metrics.get('final_nav')}")

    return BacktestResult(nav_df, trades, metrics, run_id, snapshot.snapshot_id, skipped)
