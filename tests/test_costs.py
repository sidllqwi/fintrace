"""成本模型：滑点进成交价、费用进现金流，两者不能混。"""
from __future__ import annotations

import pytest

from fintrace.config import CostConfig
from fintrace.engine.costs import (
    compute_fees,
    execution_price,
    is_limit_down,
    is_limit_up,
    slippage_bps,
)

CFG = CostConfig()


def test_buy_has_no_stamp_duty():
    f = compute_fees(100_000, "buy", CFG)
    assert f.stamp_duty == 0.0
    assert f.commission == pytest.approx(25.0)      # 100k * 0.00025
    assert f.transfer_fee == pytest.approx(1.0)     # 100k * 0.00001


def test_sell_has_stamp_duty():
    f = compute_fees(100_000, "sell", CFG)
    assert f.stamp_duty == pytest.approx(50.0)      # 100k * 0.0005
    assert f.total == pytest.approx(25.0 + 50.0 + 1.0)


def test_minimum_commission():
    f = compute_fees(1_000, "buy", CFG)             # 1000*0.00025 = 0.25 < 5
    assert f.commission == pytest.approx(5.0)


def test_slippage_tiers():
    assert slippage_bps(500_000, CFG) == 10.0
    assert slippage_bps(5_000_000, CFG) == 5.0
    assert slippage_bps(50_000_000, CFG) == 2.0


def test_buy_price_worse_than_ref():
    px = execution_price(10.0, "buy", 500_000, CFG)
    assert px > 10.0
    assert px == pytest.approx(10.0 * 1.001)


def test_sell_price_worse_than_ref():
    px = execution_price(10.0, "sell", 500_000, CFG)
    assert px < 10.0
    assert px == pytest.approx(10.0 * 0.999)


def test_limit_up_detection():
    assert is_limit_up(10.0, 11.0)
    assert not is_limit_up(10.0, 10.5)


def test_limit_down_detection():
    assert is_limit_down(10.0, 9.0)
    assert not is_limit_down(10.0, 9.5)


def test_limit_detection_guards_zero():
    assert not is_limit_up(0.0, 10.0)
    assert not is_limit_down(0.0, 10.0)
