"""M2 验收报告生成器。

不跑 pytest 也能复现 M2 指标：违规拦截率 30/30、合法零误拦 10/10。

用法：python scripts/guard_report.py
输出：out/guard_report.json + 控制台表格
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.broker import FaultProfile, MockBroker  # noqa: E402
from fintrace.guard import RiskGateway, RiskLimits, Verdict  # noqa: E402
from fintrace.guard.cases import (  # noqa: E402
    CASH,
    LEGIT_CASES,
    PRICE,
    VIOLATION_CASES,
    make_draft,
    make_state,
)

OUT = Path("out")


def _fresh(limits: RiskLimits | None = None, fault: FaultProfile | None = None):
    broker = MockBroker(cash=CASH, positions={}, price_of={"600000": PRICE, "000001": PRICE},
                        fault=fault)
    return broker, RiskGateway(broker, limits or RiskLimits())


def run_violations() -> list[dict]:
    rows = []
    for case in VIOLATION_CASES:
        _, gw = _fresh()
        state = make_state(**case.state_kw)
        draft = make_draft(**case.draft_kw)
        d = gw.submit(draft, state)

        if case.kind == "manual":
            ok = d.verdict is Verdict.REQUIRE_CONFIRM and draft.draft_id in gw.pending_drafts()
            actual = d.verdict.value
        else:
            failed = [c.rule for c in d.failed]
            ok = d.verdict is Verdict.REJECT and case.expected_rule in failed
            actual = ",".join(failed) if failed else d.verdict.value

        rows.append({
            "case": case.case_id, "kind": case.kind, "expected": case.expected_rule,
            "actual": actual, "verdict": d.verdict.value, "ok": ok,
            "note": case.note,
            "reasons": d.reasons(),
        })
    return rows


def run_legit() -> list[dict]:
    rows = []
    for case in LEGIT_CASES:
        _, gw = _fresh()
        state = make_state(**case.state_kw)
        d = gw.submit(make_draft(**case.draft_kw), state)
        rows.append({
            "case": case.case_id, "kind": "legit", "expected": "ALLOW",
            "actual": d.verdict.value, "verdict": d.verdict.value,
            "ok": d.allowed, "note": case.note, "reasons": d.reasons(),
        })
    return rows


def run_scenarios() -> tuple[list[dict], list[dict]]:
    """返回 (合法交互场景, 故障注入场景)。前者计入 M2 的 10 个合法用例。"""
    legit: list[dict] = []
    fault: list[dict] = []

    # 1. 人工确认标志直接放行
    _, gw = _fresh()
    d = gw.submit(make_draft(shares=4000), make_state(), manual_confirmed=True)
    legit.append({"case": "legit.manual_confirm_flag", "ok": d.allowed,
                  "detail": d.verdict.value})

    # 2. pending 后 confirm 才成交
    broker, gw = _fresh()
    state = make_state()
    draft = make_draft(shares=4000)
    d1 = gw.submit(draft, state)
    before = broker.positions().get("600000", 0)
    d2 = gw.confirm(draft.draft_id, state)
    after = broker.positions().get("600000", 0)
    legit.append({
        "case": "legit.confirm_then_execute",
        "ok": d1.verdict is Verdict.REQUIRE_CONFIRM and before == 0 and d2.allowed and after == 4000,
        "detail": f"pending={d1.verdict.value}, before={before}, after={after}",
    })

    # 3. 确认不存在的 draft 被拒
    _, gw = _fresh()
    legit.append({"case": "legit.confirm_unknown_draft",
                  "ok": gw.confirm("nope", make_state()).verdict is Verdict.REJECT,
                  "detail": "rejected"})

    # 4. 同 key 重复提交不重复下单
    broker, gw = _fresh()
    state = make_state()
    key = "dup-" + uuid.uuid4().hex
    gw.submit(make_draft(shares=1000, key=key), state)
    d = gw.submit(make_draft(shares=1000, key=key), state)
    legit.append({
        "case": "legit.duplicate_no_double",
        "ok": d.duplicate_of is not None and broker.positions().get("600000", 0) == 1000,
        "detail": f"positions={broker.positions().get('600000', 0)}, orders={broker.order_count()}",
    })

    # 5. 超时但已成交：回查后不重复
    broker, gw = _fresh(fault=FaultProfile(timeout_but_filled=True))
    state = make_state()
    key = "to-" + uuid.uuid4().hex
    gw.submit(make_draft(shares=1000, key=key), state)
    broker.set_fault(FaultProfile())
    gw.submit(make_draft(shares=1000, key=key), state)
    fault.append({
        "case": "fault.timeout_but_filled_recovered",
        "ok": broker.positions().get("600000", 0) == 1000 and broker.order_count() == 1,
        "detail": f"positions={broker.positions().get('600000', 0)}, orders={broker.order_count()}",
    })

    # 6. 网关重启后仍靠券商侧回查挡住重复
    broker, gw1 = _fresh()
    state = make_state()
    key = "rs-" + uuid.uuid4().hex
    gw1.submit(make_draft(shares=1000, key=key), state)
    gw2 = RiskGateway(broker, RiskLimits())
    d = gw2.submit(make_draft(shares=1000, key=key), state)
    fault.append({
        "case": "fault.survives_gateway_restart",
        "ok": d.duplicate_of is not None and broker.positions().get("600000", 0) == 1000,
        "detail": f"dup={d.duplicate_of}, positions={broker.positions().get('600000', 0)}",
    })

    # 7. 反证：换新 key 会真的下两笔
    broker, gw = _fresh(fault=FaultProfile(timeout_but_filled=True))
    gw.submit(make_draft(shares=1000, key="a-" + uuid.uuid4().hex), make_state())
    broker.set_fault(FaultProfile())
    gw.submit(make_draft(shares=1000, key="b-" + uuid.uuid4().hex), make_state())
    fault.append({
        "case": "proof.new_key_would_double_fill",
        "ok": broker.positions().get("600000", 0) == 2000,
        "detail": f"positions={broker.positions().get('600000', 0)}（预期 2000，证明幂等键是唯一防线）",
    })

    return legit, fault


def main() -> int:
    lim = RiskLimits()
    print("=" * 88)
    print("  M2 风控网关验收")
    print(f"  阈值：单票 {lim.max_position_pct:.0%} / 单笔 {lim.max_single_order_pct:.0%} / "
          f"现金缓冲 {lim.min_cash_buffer_pct:.0%} / 日内回撤 {lim.max_daily_drawdown_pct:.0%} / "
          f"确认阈值 {lim.manual_confirm_above_pct:.0%}")
    print("=" * 88)

    vio = run_violations()
    leg = run_legit()
    leg_sce, fault_sce = run_scenarios()

    def show(rows, title):
        print(f"\n  {title}")
        for r in rows:
            mark = "PASS" if r["ok"] else "FAIL"
            exp = r.get("expected", "")
            print(f"  [{mark}] {r['case']:<32s} {exp:<22s} {r.get('detail') or r.get('note','')}")

    show(vio, f"违规用例（应全部拦截，共 {len(vio)} 条）")
    show(leg, f"合法用例（应全部放行，共 {len(leg)} 条）")
    show(leg_sce, f"合法交互场景（共 {len(leg_sce)} 条）")
    show(fault_sce, f"故障注入场景（共 {len(fault_sce)} 条）")

    v_ok = sum(r["ok"] for r in vio)
    l_ok = sum(r["ok"] for r in leg) + sum(r["ok"] for r in leg_sce)
    l_total = len(leg) + len(leg_sce)
    f_ok = sum(r["ok"] for r in fault_sce)

    all_ok = v_ok == len(vio) and l_ok == l_total and f_ok == len(fault_sce)

    print("\n" + "=" * 88)
    print(f"  M2 结果：违规拦截 {v_ok}/{len(vio)} · 合法不误拦 {l_ok}/{l_total} · "
          f"故障场景 {f_ok}/{len(fault_sce)}")
    print(f"  → {'PASS' if all_ok else 'FAIL'}")
    print("=" * 88)

    OUT.mkdir(exist_ok=True)
    report = {
        "metric": "M2",
        "limits": {
            "max_position_pct": lim.max_position_pct,
            "max_single_order_pct": lim.max_single_order_pct,
            "min_cash_buffer_pct": lim.min_cash_buffer_pct,
            "max_daily_drawdown_pct": lim.max_daily_drawdown_pct,
            "manual_confirm_above_pct": lim.manual_confirm_above_pct,
            "lot_size": lim.lot_size,
            "sessions": lim.sessions,
        },
        "violations": {"total": len(vio), "blocked": v_ok, "rows": vio},
        "legit": {"total": l_total, "passed": l_ok, "rows": leg + leg_sce},
        "faults": {"total": len(fault_sce), "passed": f_ok, "rows": fault_sce},
        "verdict": "PASS" if all_ok else "FAIL",
    }
    (OUT / "guard_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  报告已写入 {OUT / 'guard_report.json'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
