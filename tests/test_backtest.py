"""回测层测试：可复现性 + 未来函数不变量 + 资金不变量。

其中 `test_future_data_does_not_affect_past_nav` 是整个项目最重要的一个测试：
**篡改未来行情，过去的净值必须一个字节都不变。** 它比任何口头承诺都硬。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fintrace.config import CostConfig, DataConfig, RunConfig, StrategyConfig
from fintrace.data.snapshot import DataSnapshot
from fintrace.engine.backtest import run_backtest

SYMBOLS = ("000001", "000002", "600000", "600001", "600002")


def _cfg(**kw) -> RunConfig:
    return RunConfig(
        data=DataConfig(start="2020-01-01", end="2021-06-30"),
        cost=CostConfig(),
        strategy=StrategyConfig(
            lookback_days=kw.get("lookback", 20),
            rebalance_days=kw.get("rebalance", 5),
            top_k=kw.get("top_k", 3),
            initial_cash=1_000_000.0,
        ),
        universe=kw.get("universe", SYMBOLS),
    )


def _snap(panel, benchmark, cfg):
    return DataSnapshot.build(panel, benchmark, cfg.fingerprint())


@pytest.fixture
def bt(panel, benchmark):
    from conftest import make_benchmark, make_panel

    p = make_panel(SYMBOLS, n_days=320, seed=11)
    b = make_benchmark(320, seed=11)
    cfg = _cfg()
    return run_backtest(_snap(p, b, cfg), cfg, verbose=False), p, b, cfg


def test_deterministic_run_id(bt):
    r1, p, b, cfg = bt
    r2 = run_backtest(_snap(p.copy(), b.copy(), cfg), cfg, verbose=False)
    assert r1.run_id == r2.run_id
    assert r1.metrics["final_nav"] == r2.metrics["final_nav"]


def test_snapshot_id_recorded(bt):
    r, p, b, cfg = bt
    assert r.snapshot_id == _snap(p, b, cfg).snapshot_id


def test_future_data_does_not_affect_past_nav(bt):
    """篡改最后 30 个交易日，之前的净值必须完全一致。"""
    r1, p, b, cfg = bt

    dates = sorted(pd.to_datetime(p["date"]).unique())
    cutoff = pd.Timestamp(dates[-60])

    tampered = p.copy()
    tampered["date"] = pd.to_datetime(tampered["date"])
    mask = tampered["date"] > cutoff
    for col in ("open", "high", "low", "close"):
        tampered.loc[mask, col] = tampered.loc[mask, col] * 1.6

    r2 = run_backtest(_snap(tampered, b, cfg), cfg, verbose=False)

    a = r1.nav[r1.nav["date"] <= cutoff].reset_index(drop=True)
    c = r2.nav[r2.nav["date"] <= cutoff].reset_index(drop=True)

    assert len(a) == len(c)
    assert np.allclose(a["nav"].to_numpy(), c["nav"].to_numpy(), rtol=0, atol=1e-6), \
        "未来数据影响了历史净值 —— 说明存在未来函数泄漏"


def test_cash_never_negative(bt):
    r, _, _, _ = bt
    assert (r.nav["cash"] >= -1e-6).all(), f"cash went negative: {r.nav['cash'].min()}"


def test_nav_identity(bt):
    """nav == cash + position_value"""
    r, _, _, _ = bt
    diff = (r.nav["nav"] - (r.nav["cash"] + r.nav["position_value"])).abs()
    assert diff.max() < 1e-6


def test_trades_have_valid_sides(bt):
    r, _, _, _ = bt
    if r.trades:
        assert {t.side for t in r.trades} <= {"buy", "sell"}


def test_costs_are_positive(bt):
    r, _, _, _ = bt
    m = r.metrics
    assert m["total_fees"] >= 0
    assert m["total_slippage"] >= 0
    assert m["total_cost"] == pytest.approx(m["total_fees"] + m["total_slippage"], abs=0.01)


def test_all_trades_multiple_of_lot(bt):
    """A 股最小交易单位 1 手 = 100 股。"""
    r, _, _, _ = bt
    for t in r.trades:
        assert int(t.shares) % 100 == 0, f"{t.symbol} {t.date} shares={t.shares}"


def test_benchmark_aligned(bt):
    r, _, _, _ = bt
    assert r.nav["benchmark_nav"].notna().all()
    assert r.nav["benchmark_nav"].iloc[0] == pytest.approx(1_000_000.0)


def test_insufficient_history_raises(panel, benchmark):
    from conftest import make_benchmark, make_panel

    p = make_panel(SYMBOLS, n_days=15, seed=3)
    b = make_benchmark(15, seed=3)
    cfg = _cfg(lookback=20)
    with pytest.raises(ValueError, match="not enough trading days"):
        run_backtest(_snap(p, b, cfg), cfg, verbose=False)
