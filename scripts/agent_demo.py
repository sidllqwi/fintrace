"""P4 冒烟 + 演示：跑少量决策点，打印完整 trace。

用法：
    python scripts/agent_demo.py                      # 1 只票 × single
    python scripts/agent_demo.py --symbols 600519,000858 --deciders single,debate
    python scripts/agent_demo.py --asof 2025-06-30

注意成本：本代理每次调用固定约 10.2k prompt tokens。
1 只票 × debate = 3 次调用 ≈ 3 万 token。跑之前先算一下。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fintrace.agent.decider import build_context, make_decider  # noqa: E402
from fintrace.agent.llm import LLMClient  # noqa: E402
from fintrace.config import DEFAULT_RUN  # noqa: E402
from fintrace.data.snapshot import DataSnapshot  # noqa: E402
from fintrace.data.source import fetch_index, fetch_panel  # noqa: E402
from fintrace.env import load_dotenv, require_api_key  # noqa: E402

OUT = Path("out")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="2025-12-30")
    ap.add_argument("--symbols", default="600519")
    ap.add_argument("--deciders", default="single")
    ap.add_argument("--save", action="store_true", help="把 trace 写到 out/agent_traces.jsonl")
    args = ap.parse_args()

    load_dotenv()
    require_api_key()

    cfg = DEFAULT_RUN
    print("[1/3] 加载数据 ...")
    panel = fetch_panel(cfg.universe, cfg.data.start, cfg.data.end,
                        cfg.data.adjust, cfg.data.cache_dir, verbose=False)
    bench = fetch_index(cfg.benchmark, cfg.data.start, cfg.data.end, cfg.data.cache_dir)
    snap = DataSnapshot.build(panel, bench, cfg.fingerprint())
    print(f"      {snap.describe()}")

    symbols = [s.strip().zfill(6) for s in args.symbols.split(",") if s.strip()]
    decider_names = [d.strip() for d in args.deciders.split(",") if d.strip()]

    print(f"[2/3] 构造上下文 asof={args.asof}, symbols={symbols}")
    ctx = build_context(snap, args.asof, symbols)
    print(f"      可用标的 {ctx.candidates}")
    print("      --- digest ---")
    for line in ctx.digest.splitlines():
        print("      " + line)

    client = LLMClient(cfg.llm)
    print(f"[3/3] 运行 {decider_names} ...\n")

    traces: list[dict] = []
    total_tokens = 0
    total_calls = 0

    for dname in decider_names:
        decider = make_decider(dname, client)
        for sym in ctx.candidates:
            print("-" * 74)
            print(f"  decider={dname}  symbol={sym}")
            res = decider.decide(ctx, sym)
            total_calls += len(res.calls)
            total_tokens += sum(c["prompt_tokens"] + c["completion_tokens"] for c in res.calls)

            if res.error:
                print(f"  [ERROR] {res.error}")
            else:
                p = res.proposal
                if p:
                    print(f"  proposal: {p.side.upper()} {p.shares} 股 @ {p.ref_price:.2f} "
                          f"conf={p.confidence:.2f}")
                    print(f"  rationale: {p.rationale[:160]}")
                    print(f"  evidence: {len(p.evidence)} 条")
                    for e in p.evidence:
                        print(f"    - [{e.kind}] {e.ref}  {e.claim[:80]}")
                print(f"  admitted: {res.admitted}")
                if res.problems:
                    for pr in res.problems:
                        print(f"    [!] {pr}")
                if res.counterfactual:
                    print(f"  counterfactual: {res.counterfactual[:200]}")
            print(f"  calls={len(res.calls)}  elapsed={res.elapsed_s:.1f}s")
            for i, c in enumerate(res.calls, 1):
                print(f"    call{i}: {c['latency_s']:.1f}s "
                      f"prompt={c['prompt_tokens']} (hidden≈{c['hidden_prompt_tokens']}) "
                      f"completion={c['completion_tokens']}")
            traces.append(res.to_trace())

    print("\n" + "=" * 74)
    print(f"  合计 {total_calls} 次调用 / {total_tokens:,} tokens")
    print(f"  平均每次 {(total_tokens / total_calls if total_calls else 0):,.0f} tokens")

    if args.save:
        OUT.mkdir(exist_ok=True)
        path = OUT / "agent_traces.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            for t in traces:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(f"  trace 已追加到 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
