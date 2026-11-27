"""12 条数据校验规则：逐条注入错误，确认能被抓到。"""
from __future__ import annotations

import pandas as pd

from fintrace.data.validate import validate_panel


def _rules(report) -> set[str]:
    return {i.rule for i in report.issues}


def _clean(panel, benchmark):
    return validate_panel(panel, benchmark)


def test_clean_data_passes(panel, benchmark):
    rep = _clean(panel, benchmark)
    assert rep.passed, rep.summary()
    assert not rep.errors


def test_r1_missing_column(panel, benchmark):
    rep = validate_panel(panel.drop(columns=["amount"]), benchmark)
    assert "R1.required_columns" in _rules(rep)
    assert not rep.passed


def test_r2_unparseable_numeric(panel, benchmark):
    bad = panel.copy()
    bad["close"] = bad["close"].astype(object)
    bad.loc[bad.index[0], "close"] = "N/A"
    rep = validate_panel(bad, benchmark)
    assert "R2.numeric_parse" in _rules(rep)


def test_r3_null_close(panel, benchmark):
    bad = panel.copy()
    bad.loc[bad.index[0], "close"] = None
    rep = validate_panel(bad, benchmark)
    assert "R3.null_close" in _rules(rep)


def test_r4_duplicate_key(panel, benchmark):
    bad = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    rep = validate_panel(bad, benchmark)
    assert "R4.unique_key" in _rules(rep)


def test_r5_unsorted_dates(panel, benchmark):
    bad = panel.copy()
    sym = bad["symbol"].iloc[0]
    idx = bad.index[bad["symbol"] == sym][:2].tolist()
    bad.loc[idx, "date"] = bad.loc[idx, "date"].iloc[::-1].values
    rep = validate_panel(bad, benchmark)
    assert "R5.date_sorted" in _rules(rep)


def test_r6_ohlc_violation(panel, benchmark):
    bad = panel.copy()
    bad.loc[bad.index[3], "low"] = bad.loc[bad.index[3], "high"] * 1.5
    rep = validate_panel(bad, benchmark)
    assert "R6.ohlc_consistency" in _rules(rep)


def test_r7_nonpositive_price(panel, benchmark):
    """前复权负价陷阱的回归测试。"""
    bad = panel.copy()
    bad.loc[bad.index[5], "close"] = -0.89
    rep = validate_panel(bad, benchmark)
    assert "R7.positive_price" in _rules(rep)
    assert not rep.passed
    assert "前复权" in rep.summary()


def test_r8_negative_volume(panel, benchmark):
    bad = panel.copy()
    bad.loc[bad.index[2], "volume"] = -100
    rep = validate_panel(bad, benchmark)
    assert "R8.non_negative_volume" in _rules(rep)


def test_r9_extreme_return_is_warn(panel, benchmark):
    bad = panel.copy()
    sym = bad["symbol"].iloc[0]
    rows = bad.index[bad["symbol"] == sym][:2].tolist()
    bad.loc[rows[1], ["open", "high", "low", "close"]] = (
        bad.loc[rows[1], ["open", "high", "low", "close"]] * 1.5
    )
    rep = validate_panel(bad, benchmark)
    assert "R9.extreme_return" in _rules(rep)
    assert rep.passed, "warn 级问题不应阻断回测"


def test_r10_calendar_gap(panel, benchmark):
    bad = panel.copy()
    sym = bad["symbol"].iloc[0]
    mask = bad["symbol"] == sym
    drop_at = bad.index[mask][50:70]
    bad = bad.drop(index=drop_at)
    rep = validate_panel(bad, benchmark)
    assert "R10.calendar_gap" in _rules(rep)


def test_r11_low_coverage(panel, benchmark):
    bad = panel.copy()
    sym = bad["symbol"].iloc[0]
    mask = bad["symbol"] == sym
    drop_at = bad.index[mask][20:200]
    bad = bad.drop(index=drop_at)
    rep = validate_panel(bad, benchmark)
    assert "R11.coverage" in _rules(rep)


def test_r12_alien_dates(panel, benchmark):
    bad = panel.copy()
    sym = bad["symbol"].iloc[0]
    extra = panel[panel["symbol"] == sym].iloc[[0]].copy()
    extra["date"] = pd.Timestamp("2021-01-02")  # 周六，基准日历里没有
    bad = pd.concat([bad, extra], ignore_index=True)
    rep = validate_panel(bad, benchmark)
    assert "R12.benchmark_alignment" in _rules(rep)
    assert not rep.passed


def test_report_serializable(panel, benchmark, tmp_path):
    rep = validate_panel(panel, benchmark)
    path = tmp_path / "rep.json"
    rep.to_json(str(path))
    assert path.exists()
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["n_symbols"] == 3
