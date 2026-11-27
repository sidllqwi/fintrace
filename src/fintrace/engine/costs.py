"""A 股交易成本模型与成交价修正。

两个必须分开的东西（很多人混在一起算）：
  1. **滑点** 影响的是成交价 —— 买贵一点、卖便宜一点；
  2. **费用** 影响的是现金流 —— 佣金、印花税、过户费。

把滑点算进费用里，会导致"持仓成本"和"现金流水"对不上账。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from ..config import CostConfig


@dataclass(frozen=True)
class Fees:
    commission: float = 0.0
    stamp_duty: float = 0.0
    transfer_fee: float = 0.0

    @property
    def total(self) -> float:
        return self.commission + self.stamp_duty + self.transfer_fee

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total"] = self.total
        return d


def slippage_bps(notional: float, cfg: CostConfig) -> float:
    """按单笔成交额取滑点档位（基点）。"""
    bps = cfg.slippage_tiers[0][1]
    for threshold, tier_bps in cfg.slippage_tiers:
        if notional >= threshold:
            bps = tier_bps
    return bps


def execution_price(ref_price: float, side: str, notional: float, cfg: CostConfig) -> float:
    """在参考价（次日开盘价）上施加滑点，得到实际成交价。"""
    adj = slippage_bps(notional, cfg) / 10_000.0
    if side == "buy":
        return ref_price * (1.0 + adj)
    return ref_price * (1.0 - adj)


def compute_fees(notional: float, side: str, cfg: CostConfig) -> Fees:
    """佣金双边、印花税仅卖出、过户费双边。"""
    commission = max(notional * cfg.commission_rate, cfg.commission_min)
    transfer = notional * cfg.transfer_fee
    stamp = notional * cfg.stamp_duty_sell if side == "sell" else 0.0
    return Fees(commission=commission, stamp_duty=stamp, transfer_fee=transfer)


def slippage_cost(ref_price: float, exec_price: float, shares: float) -> float:
    """滑点造成的额外成本（正数为损失）。"""
    return abs(exec_price - ref_price) * shares


# ---------------------------------------------------------------------------
# 涨跌停判定
# ---------------------------------------------------------------------------
LIMIT_THRESHOLD = 0.098  # 主板 10%，留 0.2% 容差；双创 20% 的情况用宽松判定


def is_limit_up(prev_close: float, open_price: float) -> bool:
    """开盘即涨停：买不进。"""
    if prev_close <= 0:
        return False
    return open_price / prev_close - 1.0 >= LIMIT_THRESHOLD


def is_limit_down(prev_close: float, open_price: float) -> bool:
    """开盘即跌停：卖不掉。"""
    if prev_close <= 0:
        return False
    return open_price / prev_close - 1.0 <= -LIMIT_THRESHOLD
