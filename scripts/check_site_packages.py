"""site-packages 完整性检查：比对 dist-info/RECORD 与实际文件。

用途：pip 元数据说"已安装"但文件被删/中断安装时，能一次性暴露出所有坏包。
输出：损坏包列表（含缺失文件数与示例路径），按缺失比例降序。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path


def check(site_packages: Path) -> list[dict]:
    results = []
    for dist in sorted(site_packages.glob("*.dist-info")):
        record = dist / "RECORD"
        if not record.exists():
            continue
        total = 0
        missing: list[str] = []
        try:
            with record.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.reader(fh):
                    if not row:
                        continue
                    rel = row[0].strip()
                    # RECORD 里的路径相对 site-packages；跳过 .dist-info 自身与绝对路径
                    if not rel or rel.startswith("..") or ":" in rel:
                        continue
                    if ".dist-info/" in rel or rel.endswith(".dist-info"):
                        continue
                    total += 1
                    if not (site_packages / rel).exists():
                        missing.append(rel)
        except (OSError, UnicodeDecodeError):
            continue
        if missing:
            results.append(
                {
                    "package": dist.name.replace(".dist-info", ""),
                    "total": total,
                    "missing": len(missing),
                    "ratio": len(missing) / total if total else 0.0,
                    "sample": missing[:3],
                }
            )
    return sorted(results, key=lambda r: r["ratio"], reverse=True)


def main() -> int:
    site_packages = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(sys.prefix) / "Lib" / "site-packages"
    if not site_packages.is_dir():
        print(f"[ERR] not a directory: {site_packages}")
        return 2

    bad = check(site_packages)
    if not bad:
        print(f"[OK] all distributions complete under {site_packages}")
        return 0

    print(f"[BAD] {len(bad)} damaged distribution(s) under {site_packages}\n")
    for r in bad:
        print(f"  {r['package']:<32} missing {r['missing']}/{r['total']} ({r['ratio']:.1%})")
        for s in r["sample"]:
            print(f"      - {s}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
