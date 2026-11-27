"""决策层测试。

不调用真实 LLM（贵且不稳定），全部用构造数据验证契约本身。
这些测试的价值在于：**它们是 admit 的失败样本库**。
没有它们，"M1 100% 可追溯"就只是 Demo 里碰巧都过了。
"""
from __future__ import annotations

from datetime import date

import pytest

from fintrace.agent.schema import Evidence, Proposal, admit, parse_proposal, parse_ref

ASOF = date(2025, 12, 30)
SYMBOLS = {"600519", "000858"}
PRICES = {"600519": 8447.88, "000858": 2182.02}


def _p(**kw) -> Proposal:
    base = dict(
        symbol="600519",
        side="hold",
        shares=0,
        ref_price=8447.88,
        stop_loss=None,
        confidence=0.6,
        rationale="price below ma20 and momentum negative, stay flat",
        evidence=[Evidence(claim="last price 8447.88", kind="price", ref="600519@2025-12-30")],
    )
    base.update(kw)
    return Proposal(**base)


def _admit(p: Proposal, **kw) -> list[str]:
    return admit(p, asof=ASOF, allowed_symbols=SYMBOLS, prices=PRICES, **kw)


# ---------------------------------------------------------------------------
# schema 层
# ---------------------------------------------------------------------------
def test_valid_proposal_passes():
    assert _admit(_p()) == []


def test_symbol_gets_zero_padded():
    p = _p(symbol="858")
    assert p.symbol == "000858"


def test_shares_must_be_lot():
    with pytest.raises(Exception, match="multiple of 100"):
        _p(shares=150)


def test_confidence_bounds():
    with pytest.raises(Exception):
        _p(confidence=1.5)


def test_evidence_requires_at_least_one():
    with pytest.raises(Exception):
        _p(evidence=[])


def test_ref_format_enforced():
    with pytest.raises(Exception, match="evidence.ref"):
        Evidence(claim="bad ref", kind="price", ref="no-date-here")


def test_parse_ref_roundtrip():
    sym, metric, day = parse_ref("600519.ma20@2025-12-30")
    assert sym == "600519" and metric == "ma20" and day == ASOF


# ---------------------------------------------------------------------------
# admit 层：6 类拒绝（M1 的失败样本库）
# ---------------------------------------------------------------------------
def test_reject_unknown_symbol():
    p = _p(symbol="600000", evidence=[Evidence(claim="x1234", kind="price", ref="600519@2025-12-30")])
    assert any("not in universe" in x for x in _admit(p))


def test_reject_future_evidence():
    p = _p(evidence=[Evidence(claim="x1234", kind="price", ref="600519@2026-01-05")])
    probs = _admit(p)
    assert any("future" in x for x in probs), probs


def test_reject_hallucinated_past_date():
    """真实失败案例：模型引用 2025-06-13，而数据里只有 2025-12-30。"""
    p = _p(evidence=[Evidence(claim="x1234", kind="price", ref="600519@2025-06-13")])
    probs = _admit(p)
    assert any("never provided" in x for x in probs), probs


def test_reject_cross_symbol_contamination():
    """真实失败案例：000858 的提案里混进了 600519 的证据。"""
    p = _p(symbol="000858", ref_price=2182.02,
           evidence=[Evidence(claim="x1234", kind="price", ref="600519@2025-12-30")])
    probs = _admit(p)
    assert any("cross-symbol" in x for x in probs), probs


def test_hold_proposal_also_checks_evidence():
    """hold 不产生动作，但幻觉证据一样要拦——它会污染复盘统计。"""
    p = _p(side="hold", evidence=[Evidence(claim="x1234", kind="price", ref="600519@2025-06-13")])
    assert any("never provided" in x for x in _admit(p))


def test_hold_skips_action_checks():
    """hold 豁免的是"动作"相关校验（股数、止损方向），不是证据校验。"""
    p = _p(side="hold", shares=0, stop_loss=None)
    assert _admit(p) == []


def test_reject_hallucinated_price():
    """真实失败案例：模型给 ref_price=1500，实际 8447.88。"""
    p = _p(side="buy", shares=100, ref_price=1500.0, stop_loss=1400.0)
    probs = _admit(p)
    assert any("deviates" in x for x in probs), probs


def test_price_within_tolerance_passes():
    p = _p(side="buy", shares=100, ref_price=8447.88 * 1.01, stop_loss=8000.0)
    assert not any("deviates" in x for x in _admit(p))


def test_reject_wrong_stop_loss_side():
    p = _p(side="buy", shares=100, ref_price=8447.88, stop_loss=8600.0)
    assert any("stop_loss" in x for x in _admit(p))


def test_reject_zero_share_trade():
    p = _p(side="buy", shares=0)
    probs = _admit(p)
    assert any("0 shares" in x for x in probs)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def test_parse_plain_json():
    text = _p().model_dump_json()
    p, err = parse_proposal(text)
    assert err is None and p is not None


def test_parse_markdown_fence():
    text = "```json\n" + _p().model_dump_json() + "\n```"
    p, err = parse_proposal(text)
    assert err is None, err


def test_parse_bad_json_reports_error():
    p, err = parse_proposal("not json at all")
    assert p is None and "invalid json" in (err or "")


def test_parse_schema_violation_reports_error():
    p, err = parse_proposal('{"symbol": "600519"}')
    assert p is None and "schema violation" in (err or "")
