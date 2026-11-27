"""数据校验。

为什么这层是重点：这类系统的典型死法不是崩溃，是**安静地算错**。
数据错了，上面所有层都会"正确地"在错误输入上运行，而且看起来一切正常。

12 条规则的取舍：只做能自动判定、不需要人工知识的检查。
需要业务判断的（比如"这个停牌是否合理"）不进自动校验，进人工复核清单。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Literal

import pandas as pd

Severity = Literal["error", "warn"]
LONG_GAP_DAYS = 15      # A 股最长连续休市（春节）约 9~10 天，15 天阈值安全
EXTREME_RETURN = 0.21   # 主板 10%、双创 20%、北交所 30%，取 21% 抓异常
MIN_COVERAGE = 0.90     # 相对基准的交易日覆盖率下限


@dataclass
class Issue:
    rule: str
    severity: Severity
    detail: str
    count: int = 1
    symbols: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationReport:
    total_rows: int
    n_symbols: int
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warn"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "n_symbols": self.n_symbols,
            "passed": self.passed,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "issues": [i.to_dict() for i in self.issues],
        }

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    def summary(self) -> str:
        lines = [
            f"rows={self.total_rows} symbols={self.n_symbols} "
            f"errors={len(self.errors)} warnings={len(self.warnings)}"
        ]
        for issue in self.issues:
            head = f"  [{issue.severity.upper():5s}] {issue.rule:<24s} n={issue.count} {issue.detail}"
            lines.append(head)
            if issue.symbols:
                shown = ", ".join(issue.symbols[:8])
                more = f" (+{len(issue.symbols) - 8})" if len(issue.symbols) > 8 else ""
                lines.append(f"          symbols: {shown}{more}")
        return "\n".join(lines)


def _add(report: ValidationReport, issue: Issue) -> None:
    report.issues.append(issue)


# ---------------------------------------------------------------------------
# 主校验
# ---------------------------------------------------------------------------
def validate_panel(
    panel: pd.DataFrame,
    benchmark: pd.DataFrame | None = None,
) -> ValidationReport:
    """对长表行情做 12 项校验。error 会让回测拒绝运行（由调用方决定）。"""
    report = ValidationReport(total_rows=len(panel), n_symbols=panel["symbol"].nunique() if "symbol" in panel else 0)

    # --- R1 必需列 ---
    required = {"date", "symbol", "open", "high", "low", "close", "volume", "amount"}
    missing_cols = required - set(panel.columns)
    if missing_cols:
        _add(report, Issue("R1.required_columns", "error", f"missing columns: {sorted(missing_cols)}"))
        return report  # 后面全都没法查了，直接返回

    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"])

    # --- R2 数值列可解析 ---
    bad_numeric: list[str] = []
    for col in ("open", "high", "low", "close", "volume", "amount"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        n_bad = int((coerced.isna() & df[col].notna()).sum())
        if n_bad:
            bad_numeric.append(f"{col}:{n_bad}")
        df[col] = coerced
    if bad_numeric:
        _add(report, Issue("R2.numeric_parse", "error", f"unparseable values {bad_numeric}", sum(
            1 for _ in bad_numeric)))

    # --- R3 关键字段非空 ---
    for col in ("date", "symbol", "close"):
        null_syms = sorted(df.loc[df[col].isna(), "symbol"].astype(str).unique().tolist())
        n = int(df[col].isna().sum())
        if n:
            _add(report, Issue(f"R3.null_{col}", "error", f"{n} null in '{col}'", n, null_syms))

    # --- R4 (date, symbol) 唯一 ---
    dup = df.duplicated(subset=["date", "symbol"], keep=False)
    if dup.any():
        dup_syms = sorted(df.loc[dup, "symbol"].astype(str).unique().tolist())
        _add(report, Issue("R4.unique_key", "error", f"{int(dup.sum())} duplicated rows", int(dup.sum()), dup_syms))

    # --- R5 每只标的日期升序且无重复日 ---
    unsorted_syms: list[str] = []
    for sym, g in df.groupby("symbol", sort=False):
        if not g["date"].is_monotonic_increasing:
            unsorted_syms.append(str(sym))
    if unsorted_syms:
        _add(report, Issue("R5.date_sorted", "error", "dates not monotonic", len(unsorted_syms), unsorted_syms))

    # --- R6 OHLC 关系自洽 ---
    lo = df[["open", "close"]].min(axis=1)
    hi = df[["open", "close"]].max(axis=1)
    bad = (df["low"] > lo) | (df["high"] < hi) | (df["high"] < df["low"])
    if bad.any():
        syms = sorted(df.loc[bad, "symbol"].astype(str).unique().tolist())
        _add(report, Issue("R6.ohlc_consistency", "error",
                           f"{int(bad.sum())} rows violate low<=o,c<=high", int(bad.sum()), syms))

    # --- R7 价格为正 ---
    nonpos = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if nonpos.any():
        syms = sorted(df.loc[nonpos, "symbol"].astype(str).unique().tolist())
        _add(report, Issue("R7.positive_price", "error",
                           f"{int(nonpos.sum())} non-positive prices "
                           f"(常见原因：前复权在累计分红超过历史股价时产生负价，改用 hfq)",
                           int(nonpos.sum()), syms))

    # --- R8 量额非负 ---
    negvol = (df["volume"] < 0) | (df["amount"] < 0)
    if negvol.any():
        syms = sorted(df.loc[negvol, "symbol"].astype(str).unique().tolist())
        _add(report, Issue("R8.non_negative_volume", "error",
                           f"{int(negvol.sum())} negative volume/amount", int(negvol.sum()), syms))

    # --- R9 异常单日涨跌幅（前复权后不应出现，出现即需人工看一眼） ---
    df = df.sort_values(["symbol", "date"])
    ret = df.groupby("symbol", sort=False)["close"].pct_change()
    extreme = ret.abs() > EXTREME_RETURN
    if extreme.any():
        syms = sorted(df.loc[extreme, "symbol"].astype(str).unique().tolist())
        _add(report, Issue("R9.extreme_return", "warn",
                           f"{int(extreme.sum())} days with |ret|>{EXTREME_RETURN:.0%}", int(extreme.sum()), syms))

    # --- R10 交易日缺口 ---
    gap_syms: list[str] = []
    gap_total = 0
    for sym, g in df.groupby("symbol", sort=False):
        gaps = g["date"].diff().dt.days
        n = int((gaps > LONG_GAP_DAYS).sum())
        if n:
            gap_syms.append(str(sym))
            gap_total += n
    if gap_syms:
        _add(report, Issue("R10.calendar_gap", "warn",
                           f"{gap_total} gaps > {LONG_GAP_DAYS}d", gap_total, gap_syms))

    # --- R11 相对基准的覆盖率 ---
    if benchmark is not None and not benchmark.empty:
        bench_dates = pd.to_datetime(benchmark["date"]).dt.normalize().unique()
        n_bench = len(bench_dates)
        low_cov: list[str] = []
        for sym, g in df.groupby("symbol", sort=False):
            cov = g["date"].dt.normalize().nunique() / n_bench if n_bench else 0
            if cov < MIN_COVERAGE:
                low_cov.append(f"{sym}({cov:.0%})")
        if low_cov:
            _add(report, Issue("R11.coverage", "warn",
                               f"coverage < {MIN_COVERAGE:.0%} vs benchmark", len(low_cov), low_cov))

        # --- R12 标的日期必须是基准日期的子集 ---
        bench_set = set(pd.to_datetime(bench_dates))
        alien: list[str] = []
        for sym, g in df.groupby("symbol", sort=False):
            extra = set(g["date"].dt.normalize()) - bench_set
            if extra:
                alien.append(f"{sym}({len(extra)})")
        if alien:
            _add(report, Issue("R12.benchmark_alignment", "error",
                               "dates not present in benchmark calendar", len(alien), alien))

    return report
