"""M3 验收报告：8 个故障注入场景。

用法：python scripts/fault_report.py
输出：out/fault_report.json

场景库在 fintrace/guard/faults.py，与 tests/test_faults.py 共用同一份。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.guard.faults import SCENARIOS, run_all  # noqa: E402

OUT = Path("out")

GROUP = {
    "F1": "结果未知（必须回查）",
    "F2": "成交不完整",
    "F3": "订单未达（可安全重试）",
    "F4": "订单未达（可安全重试）",
    "F5": "明确失败（终结态）",
    "F6": "明确失败（终结态）",
    "F7": "并发边界",
    "F8": "进程边界",
}


def main() -> int:
    print("=" * 92)
    print("  M3 故障注入验收")
    print("=" * 92)

    results = run_all()
    current = None
    for r in results:
        g = GROUP.get(r.fault_id.split(".")[0], "")
        if g != current:
            print(f"\n  [{g}]")
            current = g
        mark = "PASS" if r.ok else "FAIL"
        print(f"  [{mark}] {r.fault_id:<30s} {r.title}")
        print(f"         {r.detail}")

    ok = sum(r.ok for r in results)
    print("\n" + "=" * 92)
    print(f"  M3 结果：{ok}/{len(results)} 故障场景通过")
    print(f"  → {'PASS' if ok == len(results) else 'FAIL'}")
    print("=" * 92)

    OUT.mkdir(exist_ok=True)
    report = {
        "metric": "M3",
        "total": len(results),
        "passed": ok,
        "verdict": "PASS" if ok == len(results) else "FAIL",
        "scenarios": [
            {"fault_id": r.fault_id, "title": r.title, "group": GROUP.get(r.fault_id.split(".")[0], ""),
             "ok": r.ok, "detail": r.detail, "evidence": r.evidence}
            for r in results
        ],
        "coverage_note": (
            "三类故障分别验证：订单未达（限流/断连，可安全重试）、"
            "结果未知（超时，只能回查）、明确失败（停牌/涨跌停，终结态）。"
            "另加并发与进程边界两项。"
        ),
    }
    (OUT / "fault_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  报告已写入 {OUT / 'fault_report.json'}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
