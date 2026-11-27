"""提案的结构化契约（Pydantic 强校验）。

为什么必须强 schema：
  LLM 输出的自由文本无法被机器审计。"它说要买茅台"和"它输出了一条能解析、
  能指回具体交易日、且不指向未来的提案"是两件完全不同的事。

M1（决策可追溯率 100%）怎么落地 —— 这里有个设计取舍值得记：
  最初想让模型自己填 `snapshot_id`，后来否掉了。模型不知道哈希值，
  填错率会很高，检查就变成"永远失败"，没有意义。
  改成：**模型只负责指向具体交易日（`ref`），由代码解析并校验这个日期
  不得晚于 asof**。这反而更严格——它直接防住了"引用未来数据"这个真问题。

  snapshot_id 由代码注入 trace，负责"这份决策属于哪份数据快照"。
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Side = Literal["buy", "sell", "hold"]
EvidenceKind = Literal["price", "indicator", "news", "other"]

_SYMBOL_RE = re.compile(r"^\d{6}$")
# <symbol>@<date>  或  <symbol>.<metric>@<date>
_REF_RE = re.compile(r"^(?P<symbol>\d{6})(?:\.(?P<metric>[A-Za-z_][\w]{0,23}))?@(?P<day>\d{4}-\d{2}-\d{2})$")


class Evidence(BaseModel):
    """一条证据。`ref` 必须能解析成「哪个标的 / 哪个指标 / 哪一天」。"""

    claim: str = Field(min_length=4, max_length=200)
    kind: EvidenceKind = "price"
    ref: str = Field(description="如 600519@2025-12-30 或 600519.ma20@2025-12-30")

    @field_validator("ref")
    @classmethod
    def _check_ref(cls, v: str) -> str:
        if not _REF_RE.match(v.strip()):
            raise ValueError(
                f"evidence.ref must be '<symbol>@<YYYY-MM-DD>' or "
                f"'<symbol>.<metric>@<YYYY-MM-DD>', got {v!r}"
            )
        return v.strip()


class Proposal(BaseModel):
    """一次交易提案。**不是下单指令**——它必须先过风控网关。"""

    symbol: str
    side: Side
    shares: int = Field(ge=0)
    ref_price: float = Field(gt=0)
    stop_loss: float | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=10, max_length=1200)
    evidence: list[Evidence] = Field(min_length=1, max_length=8)

    @field_validator("symbol")
    @classmethod
    def _check_symbol(cls, v: str) -> str:
        v = str(v).strip().zfill(6)
        if not _SYMBOL_RE.match(v):
            raise ValueError(f"symbol must be 6 digits, got {v!r}")
        return v

    @field_validator("shares")
    @classmethod
    def _check_lot(cls, v: int) -> int:
        if v % 100 != 0:
            raise ValueError(f"shares must be a multiple of 100, got {v}")
        return v


def parse_ref(ref: str) -> tuple[str, str | None, date] | None:
    m = _REF_RE.match(ref.strip())
    if not m:
        return None
    return m.group("symbol"), m.group("metric"), date.fromisoformat(m.group("day"))


# ---------------------------------------------------------------------------
# 准入校验（schema 之外的业务约束）
# ---------------------------------------------------------------------------
def admit(
    proposal: Proposal,
    *,
    asof: date,
    allowed_symbols: set[str],
    prices: dict[str, float] | None = None,
    allowed_evidence_dates: set[date] | None = None,
    price_tolerance: float = 0.02,
) -> list[str]:
    """返回违规清单。空列表 = 可以进入风控网关。

    分两层：Pydantic 管"形状对不对"，这里管"能不能被采信"。

    这层是被两次真实失败逼出来的（2026-11-27）：
      1. 模型引用了 `600519@2025-06-13`，而数据块里只有 2025-12-30 一天。
         只检查"不晚于 asof"是拦不住的 —— 它引用了**过去的幻觉日期**。
      2. 模型给出 `ref_price=1500.00`，而真实 last=8447.88，偏差 82%。
         格式完全合法，内容是假的。

    所以现在两道硬校验：
      - 证据日期必须落在**实际提供过的日期集合**里
      - ref_price 必须与数据块里的最新价一致（默认容差 2%）
    """
    problems: list[str] = []

    if proposal.symbol not in allowed_symbols:
        problems.append(f"symbol {proposal.symbol} not in universe")

    # 注意：hold 也要走证据和价格校验。
    # "基于幻觉证据决定不交易"一样是问题——它会污染后续的复盘与消融统计。
    # 只有「动作相关」的检查（shares>0、stop_loss 方向）才对 hold 豁免。

    # --- 价格必须来自数据 ---
    if prices and proposal.symbol in prices:
        actual = prices[proposal.symbol]
        if actual > 0:
            dev = abs(proposal.ref_price - actual) / actual
            if dev > price_tolerance:
                problems.append(
                    f"ref_price {proposal.ref_price:.2f} deviates {dev:.0%} from "
                    f"provided last price {actual:.2f} (tolerance {price_tolerance:.0%})"
                )

    # --- 证据必须可解析、且只能引用提供过的日期 ---
    ok_dates = allowed_evidence_dates or {asof}
    for ev in proposal.evidence:
        parsed = parse_ref(ev.ref)
        if parsed is None:
            problems.append(f"unparseable evidence ref: {ev.ref!r}")
            continue
        sym, _metric, day = parsed
        if sym not in allowed_symbols:
            problems.append(f"evidence refs unknown symbol: {sym}")
        if sym != proposal.symbol:
            problems.append(
                f"evidence refs {sym} but proposal is about {proposal.symbol} "
                f"(cross-symbol contamination)"
            )
        if day > asof:
            problems.append(f"evidence refs the future: {ev.ref} (asof={asof.isoformat()})")
        elif day not in ok_dates:
            provided = ", ".join(sorted(d.isoformat() for d in ok_dates))
            problems.append(
                f"evidence refs {day} which was never provided (only {provided} given)"
            )

    # --- 以下只对会产生动作的提案生效 ---
    if proposal.side in ("buy", "sell"):
        if proposal.shares == 0:
            problems.append(f"{proposal.side} proposal with 0 shares")
        if proposal.stop_loss is not None:
            if proposal.stop_loss <= 0:
                problems.append("stop_loss must be > 0")
            elif proposal.side == "buy" and proposal.stop_loss >= proposal.ref_price:
                problems.append("buy stop_loss must be below ref_price")
            elif proposal.side == "sell" and proposal.stop_loss <= proposal.ref_price:
                problems.append("sell stop_loss must be above ref_price")

    return problems


def parse_proposal(text: str) -> tuple[Proposal | None, str | None]:
    """把 LLM 输出解析成 Proposal。返回 (proposal, error)。"""
    raw = text.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            raw = parts[1]
            if raw.lstrip().lower().startswith("json"):
                raw = raw.lstrip()[4:]
        raw = raw.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"invalid json: {exc}"
    try:
        return Proposal(**data), None
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError
        return None, f"schema violation: {exc}"
