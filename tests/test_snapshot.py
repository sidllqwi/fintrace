"""as-of 物理隔离测试。

这是整个项目最该被证明的一件事：未来数据不是"约定不用"，
是**下游对象里根本不存在**。
"""
from __future__ import annotations

import pandas as pd
import pytest

from fintrace.data.snapshot import DataSnapshot, PriceView


def _build(panel, benchmark):
    return DataSnapshot.build(panel, benchmark, {"test": 1})


def test_as_of_truncates_rows(panel, benchmark):
    snap = _build(panel, benchmark)
    t = "2020-06-30"
    view = snap.as_of(t)

    assert view.prices["date"].max() <= pd.Timestamp(t)
    assert view.benchmark["date"].max() <= pd.Timestamp(t)
    # 截断确实丢掉了数据，而不是仅做标记
    assert len(view.prices) < len(snap._prices)


def test_as_of_returns_independent_copy(panel, benchmark):
    """下游修改视图不得污染快照本体。"""
    snap = _build(panel, benchmark)
    view = snap.as_of("2020-06-30")
    original = float(snap._prices["close"].iloc[0])

    view.prices.loc[view.prices.index[0], "close"] = -999.0

    assert float(snap._prices["close"].iloc[0]) == original


def test_as_of_future_raises(panel, benchmark):
    snap = _build(panel, benchmark)
    future = snap.asof + pd.Timedelta(days=30)
    with pytest.raises(ValueError, match="beyond snapshot"):
        snap.as_of(future)


def test_priceview_rejects_future_rows(panel, benchmark):
    """即使有人绕过 as_of 手工构造视图，构造器也要拦住。"""
    t = pd.Timestamp("2020-06-30")
    leaked = panel.copy()
    leaked["date"] = pd.to_datetime(leaked["date"]).where(
        leaked.index > 5, pd.Timestamp("2020-12-31")
    )
    with pytest.raises(ValueError, match="after asof"):
        PriceView(prices=leaked, benchmark=pd.DataFrame(columns=["date"]), asof=t)


def test_snapshot_id_changes_with_params(panel, benchmark):
    a = DataSnapshot.build(panel, benchmark, {"lookback": 20})
    b = DataSnapshot.build(panel, benchmark, {"lookback": 21})
    assert a.snapshot_id != b.snapshot_id


def test_snapshot_id_stable_for_same_input(panel, benchmark):
    a = DataSnapshot.build(panel, benchmark, {"x": 1})
    b = DataSnapshot.build(panel.copy(), benchmark.copy(), {"x": 1})
    assert a.snapshot_id == b.snapshot_id


def test_snapshot_id_changes_with_one_price(panel, benchmark):
    a = DataSnapshot.build(panel, benchmark, {"x": 1})
    tweaked = panel.copy()
    tweaked.loc[tweaked.index[0], "close"] += 0.01
    b = DataSnapshot.build(tweaked, benchmark, {"x": 1})
    assert a.snapshot_id != b.snapshot_id, "一个字节的改动必须改变快照指纹"


def test_close_matrix_no_future(panel, benchmark):
    snap = _build(panel, benchmark)
    t = pd.Timestamp("2020-06-30")
    cm = snap.as_of(t).close_matrix()
    assert cm.index.max() <= t
