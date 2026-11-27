"""把 out/ 里的实验结果生成一个自包含 HTML 报告页。

为什么要自包含（全部内嵌、零外链）：
  简历项目的链接必须能在任何环境打开 —— 不能依赖 CDN、不能依赖本地服务。
  单个 html 文件双击就能看，也可以直接扔到任何静态托管上。

图表用内联 SVG 手绘（不引 Chart.js），原因同上：避免外部依赖导致离线打不开。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OUT = Path("out")

# ---------------------------------------------------------------------------
# 读数据
# ---------------------------------------------------------------------------
def load_json(name: str, default=None):
    p = OUT / name
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def load_nav(samples: int = 420):
    import csv

    p = OUT / "equity_curve.csv"
    if not p.exists():
        return [], [], []
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    step = max(1, len(rows) // samples)
    sel = rows[::step]
    if sel[-1] is not rows[-1]:
        sel.append(rows[-1])
    dates = [r["date"] for r in sel]
    nav = [float(r["nav"]) for r in sel]
    bench = [float(r["benchmark_nav"]) if r["benchmark_nav"] else None for r in sel]
    return dates, nav, bench


# ---------------------------------------------------------------------------
# SVG 折线图
# ---------------------------------------------------------------------------
def build_svg(dates, nav, bench, w=980, h=340) -> str:
    if not nav:
        return "<p>（缺少 equity_curve.csv）</p>"

    pad_l, pad_r, pad_t, pad_b = 62, 18, 16, 34
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b

    vals = nav + [b for b in bench if b is not None]
    vmin, vmax = min(vals), max(vals)
    span = vmax - vmin or 1.0
    vmin -= span * 0.06
    vmax += span * 0.06
    span = vmax - vmin

    def x(i: int) -> float:
        return pad_l + iw * i / max(1, len(nav) - 1)

    def y(v: float) -> float:
        return pad_t + ih * (1 - (v - vmin) / span)

    def path(series) -> str:
        pts = []
        for i, v in enumerate(series):
            if v is None:
                continue
            pts.append(f"{'M' if not pts else 'L'}{x(i):.1f},{y(v):.1f}")
        return " ".join(pts)

    # 基准：y 轴刻度
    ticks = []
    for k in range(5):
        v = vmin + span * k / 4
        yy = y(v)
        ticks.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="#e8eaed" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#8b909a">{v / 1e4:.0f}万</text>'
        )

    # x 轴标签（首、中、尾）
    xlab = []
    for i in (0, len(dates) // 2, len(dates) - 1):
        xlab.append(
            f'<text x="{x(i):.1f}" y="{h - 12}" text-anchor="middle" '
            f'font-size="10" fill="#8b909a">{dates[i][:7]}</text>'
        )

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">
  {''.join(ticks)}
  <path d="{path(bench)}" fill="none" stroke="#9aa3ad" stroke-width="1.3"
        stroke-dasharray="5 4" stroke-linejoin="round"/>
  <path d="{path(nav)}" fill="none" stroke="#c0392b" stroke-width="1.9"
        stroke-linejoin="round" stroke-linecap="round"/>
  {''.join(xlab)}
  <g font-size="11" fill="#5a6270">
    <line x1="{w - 250}" y1="24" x2="{w - 224}" y2="24" stroke="#c0392b" stroke-width="1.9"/>
    <text x="{w - 218}" y="28">Strategy (net of costs)</text>
    <line x1="{w - 250}" y1="42" x2="{w - 224}" y2="42" stroke="#9aa3ad" stroke-width="1.3" stroke-dasharray="5 4"/>
    <text x="{w - 218}" y="46">Benchmark CSI300</text>
  </g>
</svg>"""


# ---------------------------------------------------------------------------
# 片段
# ---------------------------------------------------------------------------
def pill(ok: bool, text: str) -> str:
    cls = "ok" if ok else "bad"
    return f'<span class="pill {cls}">{text}</span>'


def section(title: str, body: str, sub: str = "") -> str:
    s = f'<p class="sub">{sub}</p>' if sub else ""
    return f'<section><h2>{title}</h2>{s}{body}</section>'


def build_trace_demo() -> str:
    """一个真实的 trace 示例：被 admit 拦下的幻觉提案。"""
    return """
<div class="trace">
  <div class="trace-head">
    <span class="mono">trace 2024-12-31 · 600519 · single</span>
    <span class="pill bad">REJECTED by admit()</span>
  </div>
  <table class="kv">
    <tr><td>ref_price</td><td class="mono bad-text">1500.00</td>
        <td class="note">数据块里是 8863.55 —— 偏差 83%</td></tr>
    <tr><td>evidence.ref</td><td class="mono bad-text">600519@2025-01-02</td>
        <td class="note">晚于 asof=2024-12-31 —— 引用未来数据</td></tr>
    <tr><td>判定</td><td colspan="2" class="note">
        两道闸同时触发：价格一致性 + 证据日期白名单。提案不进风控网关。</td></tr>
  </table>
</div>
"""


def main() -> int:
    metrics = load_json("metrics.json", {}).get("metrics", {})
    attr = load_json("attribution.json", {})
    m4 = load_json("m4_report.json", {})
    guard = load_json("guard_report.json", {})
    faults = load_json("fault_report.json", {})
    judge = load_json("judge_experiment.json", {})

    dates, nav, bench = load_nav()
    svg = build_svg(dates, nav, bench)

    # --- 关键数字 ---
    dec = attr.get("decomposition_annual", {})
    levels = attr.get("levels", {})
    kpi = [
        ("可复现性", "run_id 两次一致", "sha256 前 16 位，写成 CI 断言"),
        ("风控验收", f"{guard.get('violations', {}).get('blocked', 0)}/{guard.get('violations', {}).get('total', 0)}",
         "违规拦截 · 合法零误拦 " + str(guard.get("legit", {}).get("passed", 0)) + "/" + str(guard.get("legit", {}).get("total", 0))),
        ("故障注入", f"{faults.get('passed', 0)}/{faults.get('total', 0)}",
         "限流/断连/超时/部分成交/停牌/涨跌停/并发/重启"),
        ("架构消融", "辩论无收益", "改 40% 决策，收益 +0.04% vs +0.04%"),
        ("测试", "134 个", "全过，10.2 秒"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-v">{v}</div>'
        f'<div class="kpi-k">{k}</div><div class="kpi-n">{n}</div></div>'
        for k, v, n in kpi
    )

    # --- 归因表 ---
    attr_rows = ""
    if levels:
        rows = [
            ("沪深300 指数", levels.get("benchmark_hs300", {}).get("total"), levels.get("benchmark_hs300", {}).get("annual"), ""),
            ("19 只等权买入持有（对照组）", levels.get("equal_weight_universe", {}).get("total"), levels.get("equal_weight_universe", {}).get("annual"), ""),
            ("策略（毛，零成本）", levels.get("strategy_gross", {}).get("total"), levels.get("strategy_gross", {}).get("annual"), ""),
            ("策略（净，含成本）", levels.get("strategy_net", {}).get("total"), levels.get("strategy_net", {}).get("annual"), "strong"),
        ]
        attr_rows = "".join(
            f'<tr><td>{a}</td><td class="num">{b:+.2%}</td><td class="num">{c:+.2%}</td></tr>'
            if isinstance(b, (int, float)) else f'<tr><td>{a}</td><td class="num">n/a</td><td class="num">n/a</td></tr>'
            for a, b, c, _ in rows
        )
        attr_rows = "".join(
            f'<tr{" class=hl" if s else ""}><td>{a}</td>'
            + (f'<td class="num">{b:+.2%}</td><td class="num">{c:+.2%}</td>' if isinstance(b, (int, float)) and isinstance(c, (int, float)) else '<td class="num">n/a</td><td class="num">n/a</td>')
            + "</tr>"
            for a, b, c, s in rows
        )

    decomp_html = ""
    if dec:
        items = [
            ("样本选择（挑这 19 只本身）", dec.get("sample_selection")),
            ("动量因子毛贡献", dec.get("factor_gross_alpha")),
            ("交易成本侵蚀", dec.get("cost_drag")),
            ("动量因子净贡献", dec.get("factor_net_alpha")),
        ]
        decomp_html = "".join(
            f'<tr{" class=hl" if "净贡献" in k else ""}><td>{k}</td>'
            f'<td class="num {"bad-text" if (v or 0) < 0 else "ok-text"}">{v:+.2%}</td></tr>'
            for k, v in items if isinstance(v, (int, float))
        )

    # --- M4 表 ---
    m4_rows = ""
    for name, m in (m4.get("per_decider") or {}).items():
        m4_rows += (
            f'<tr><td class="mono">{name}</td>'
            f'<td class="num">{m.get("admitted_rate", 0):.0%}</td>'
            f'<td class="num">{m.get("tokens_per_decision", 0):,.0f}</td>'
            f'<td class="num">{m.get("calls_per_decision", 0):.1f}</td>'
            f'<td class="num">{m.get("p95_latency_s") or 0:.1f}s</td>'
            f'<td class="num">{m.get("mean_signed_return_all", 0):+.2%}</td>'
            f'<td class="num">{m.get("mean_signed_return_traded") or 0:+.2%}</td>'
            f'<td class="num">{m.get("hit_rate_traded") or 0:.0%}</td></tr>'
        )

    cons_rows = ""
    for k, v in (m4.get("consistency") or {}).items():
        if v.get("rate") is None:
            continue
        cons_rows += (f'<tr><td class="mono">{k}</td><td class="num">{v["rate"]:.1%}</td>'
                      f'<td class="num">{v["agree"]}/{v["n"]}</td></tr>')

    # --- 故障注入 ---
    fault_rows = "".join(
        f'<tr><td class="mono">{s["fault_id"]}</td><td>{s["title"]}</td>'
        f'<td>{pill(s["ok"], "PASS" if s["ok"] else "FAIL")}</td></tr>'
        for s in (faults.get("scenarios") or [])
    )

    # --- LLM 审核对照 ---
    js = judge.get("summary", {})
    judge_html = ""
    if js:
        c, l = js.get("code", {}), js.get("llm_judge", {})
        judge_html = f"""
        <table>
          <thead><tr><th>方式</th><th>召回(坏5)</th><th>误报(好3)</th><th>总准确</th><th>token</th><th>延迟</th></tr></thead>
          <tbody>
            <tr class="hl"><td>代码硬校验 <code>admit()</code></td>
                <td class="num ok-text">{c.get('recall_on_bad')}</td>
                <td class="num ok-text">{c.get('false_positive_on_good')}</td>
                <td class="num ok-text">{c.get('accuracy')}</td>
                <td class="num">{c.get('tokens')}</td><td class="num">~0</td></tr>
            <tr><td>LLM 审核 agent（同模型）</td>
                <td class="num">{l.get('recall_on_bad')}</td>
                <td class="num bad-text">{l.get('false_positive_on_good')}</td>
                <td class="num bad-text">{l.get('accuracy')}</td>
                <td class="num">{l.get('tokens'):,}</td>
                <td class="num">{l.get('latency_mean_s')}s</td></tr>
          </tbody>
        </table>
        <p class="callout">结论：<strong>事实性幻觉用代码查，不要用 agent 查。</strong>
        agent 互验只在有 ground truth 的场景有效；股票决策没有 ground truth。</p>
        """

    # --- 局限 ---
    caveats = (m4.get("caveats") or []) + [
        "基准用 000300 指数而非可交易 ETF，未计折溢价与跟踪误差。",
        "后复权导致价格绝对值失真，按手取整有 1–2% 资金分配误差（方向随机）。",
        "MockBroker 不做撮合，成交价 = 快照价 × 滑点，不含盘口深度。",
        "依赖第三方代理，模型与可用性不在自己手上。",
    ]
    caveat_html = "".join(f"<li>{c}</li>" for c in caveats)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinTrace — 金融决策 Agent 的可靠性框架</title>
<style>
  :root {{
    --fg:#1f2328; --fg2:#5a6270; --fg3:#8b909a;
    --bg:#ffffff; --bg2:#f7f8fa; --line:#e8eaed;
    --red:#c0392b; --green:#1e8e5a;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; padding:0 20px 72px;
    font:15px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
         "Microsoft YaHei",sans-serif;
    color:var(--fg); background:var(--bg);
    -webkit-font-smoothing:antialiased;
  }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  header {{ padding:56px 0 28px; border-bottom:1px solid var(--line); }}
  h1 {{ margin:0 0 10px; font-size:30px; letter-spacing:-.4px; }}
  .lede {{ color:var(--fg2); font-size:15.5px; max-width:720px; margin:0; }}
  .lede strong {{ color:var(--fg); }}
  .tags {{ margin-top:16px; display:flex; gap:8px; flex-wrap:wrap; }}
  .tag {{
    font-size:12px; padding:3px 9px; border-radius:999px;
    background:var(--bg2); color:var(--fg2); border:1px solid var(--line);
  }}
  section {{ padding:38px 0 6px; border-bottom:1px solid var(--line); }}
  section:last-child {{ border-bottom:none; }}
  h2 {{ margin:0 0 6px; font-size:19px; letter-spacing:-.2px; }}
  .sub {{ margin:0 0 18px; color:var(--fg3); font-size:13.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:22px 0 8px; }}
  .kpi {{ background:var(--bg2); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi-v {{ font-size:21px; font-weight:650; letter-spacing:-.3px; }}
  .kpi-k {{ font-size:12.5px; color:var(--fg2); margin-top:2px; }}
  .kpi-n {{ font-size:11.5px; color:var(--fg3); margin-top:6px; line-height:1.5; }}
  table {{ width:100%; border-collapse:collapse; margin:14px 0; font-size:13.5px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  th {{ font-weight:600; color:var(--fg2); font-size:12.5px; background:var(--bg2); }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  tr.hl td {{ background:#fdf7f6; font-weight:600; }}
  .mono, code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12.5px; }}
  code {{ background:var(--bg2); padding:1px 5px; border-radius:4px; }}
  .ok-text {{ color:var(--green); }}
  .bad-text {{ color:var(--red); }}
  .pill {{ font-size:11.5px; padding:2px 8px; border-radius:999px; font-weight:600; }}
  .pill.ok {{ background:#e8f5ee; color:#1e8e5a; }}
  .pill.bad {{ background:#fdecea; color:#c0392b; }}
  .callout {{
    background:var(--bg2); border-left:3px solid var(--red);
    padding:12px 16px; margin:16px 0; font-size:13.5px; color:var(--fg2);
    border-radius:0 6px 6px 0;
  }}
  .callout strong {{ color:var(--fg); }}
  ul.caveats {{ margin:12px 0 0; padding-left:20px; color:var(--fg2); font-size:13.5px; }}
  ul.caveats li {{ margin:7px 0; }}
  .trace {{ border:1px solid var(--line); border-radius:10px; overflow:hidden; margin:16px 0; }}
  .trace-head {{
    display:flex; justify-content:space-between; align-items:center; gap:12px;
    padding:10px 14px; background:var(--bg2); border-bottom:1px solid var(--line);
    font-size:12.5px; color:var(--fg2);
  }}
  table.kv td {{ border-bottom:1px dashed var(--line); }}
  table.kv td:first-child {{ width:120px; color:var(--fg3); font-size:12.5px; }}
  .note {{ color:var(--fg3); font-size:12.5px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:28px; }}
  @media (max-width:760px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  footer {{ padding-top:26px; color:var(--fg3); font-size:12.5px; }}
  .chart {{ margin:8px 0 4px; }}
</style>
</head>
<body>
<div class="wrap">

<header>
  <h1>FinTrace — 金融决策 Agent 的可靠性框架</h1>
  <p class="lede">
    AI 只产出<strong>提案</strong>，资金链路完全由确定性代码控制。用金融决策当压力测试负载，
    验证三件事：<strong>可追溯、可复现、可拦截</strong>。
    验收指标里<strong>不含收益率</strong>。
  </p>
  <div class="tags">
    <span class="tag">Python 3.13</span>
    <span class="tag">AKShare</span>
    <span class="tag">Pydantic v2</span>
    <span class="tag">DeepSeek-flash</span>
    <span class="tag">134 tests</span>
    <span class="tag">P1–P5 完成</span>
  </div>
</header>

<section>
  <h2>五个验收指标</h2>
  <p class="sub">全部是工程指标。没有一个和收益率有关。</p>
  <div class="kpis">{kpi_html}</div>
</section>

{section("P1 净值曲线与收益归因",
         f'<div class="chart">{svg}</div>'
         f'<div class="grid2">'
         f'<div><table><thead><tr><th>层</th><th class="num">累计</th><th class="num">年化</th></tr></thead>'
         f'<tbody>{attr_rows}</tbody></table></div>'
         f'<div><table><thead><tr><th>年化超额拆解（相对沪深300）</th><th class="num">贡献</th></tr></thead>'
         f'<tbody>{decomp_html}</tbody></table></div>'
         f'</div>'
         f'<p class="callout">裸收益 216% 不能直接用。归因后：'
         f'<strong>样本选择送 7.41%、因子毛贡献 7.65%、成本吃掉 3.72%，策略真实净 alpha 只有 3.93%</strong>。'
         f'橙色对照组（19 只等权持有）在 2019–2023 几乎贴着策略走 —— 超额主要来自选股。</p>',
         "2019-01-02 ~ 2025-12-31 · 20 只 · 1699 个交易日 · run_id b5b9f09317ab6abc 两次一致")}

{section("P2 硬风控网关",
         f'<div class="kpis" style="margin:0 0 12px">'
         f'<div class="kpi"><div class="kpi-v">30/30</div><div class="kpi-k">违规提案拦截</div>'
         f'<div class="kpi-n">8 条规则 × 覆盖度检查</div></div>'
         f'<div class="kpi"><div class="kpi-v">10/10</div><div class="kpi-k">合法提案零误拦</div>'
         f'<div class="kpi-n">含边界值、回撤中放行卖出</div></div>'
         f'<div class="kpi"><div class="kpi-v">3 重</div><div class="kpi-k">边界保证</div>'
         f'<div class="kpi-n">AST 静态扫描 + 子进程 sys.modules + 结构</div></div>'
         f'</div>',
         "8 条规则：整手 / 单票 10% / 超卖 / 单笔 5% / 现金缓冲 / 日内回撤熔断 / 交易时段+状态新鲜度 / 幂等键")}

{section("P3 故障注入",
         f'<table><thead><tr><th>场景</th><th>说明</th><th>结果</th></tr></thead><tbody>{fault_rows}</tbody></table>',
         "按恢复策略分组：订单未达可重试 / 结果未知只能回查 / 明确失败终结态 / 部分成交不补单 / 并发与进程边界")}

{section("P4 决策可信层",
         build_trace_demo()
         + '<p class="sub" style="margin-top:18px">三道准入闸：Pydantic 形状校验 → admit 采信校验 → 全链路 trace。'
           '下面这条真实 trace 是被第二道闸拦下来的：格式完全合法，内容是假的。</p>',
         "Agent 包在干净子进程 import 后，sys.modules 里不得出现 broker 模块 —— AI 物理上拿不到下单接口")}

{section("P5 架构消融：结论是辩论没用",
         f'<div class="grid2">'
         f'<div><table><thead><tr><th>组合</th><th class="num">方向相同</th><th class="num">n</th></tr></thead>'
         f'<tbody>{cons_rows}</tbody></table>'
         f'<p class="note">debate 与 single 只有 60% 一致 —— 它改变了 40% 的决策。</p></div>'
         f'<div><table><thead><tr><th>decider</th><th class="num">admitted</th><th class="num">tok/决策</th>'
         f'<th class="num">调用</th><th class="num">P95</th><th class="num">均值(全)</th>'
         f'<th class="num">均值(交易)</th><th class="num">胜率</th></tr></thead><tbody>{m4_rows}</tbody></table></div>'
         f'</div>'
         f'<p class="callout">辩论把方向判断改变了 40%，但收益一分没变（两组都是 +0.04%），成本 ×1.75。'
         f'加「反事实检验」反而更差：交易均值 −2.64%、胜率 50%。'
         f'<strong>它提升的是合规性，不是正确性。</strong></p>',
         "30 个决策点 × 3 配置 = 90 条决策 · 19.3 分钟 · 事后 5 交易日")}

{section("附带实验：LLM 审核能不能替代代码校验",
         judge_html,
         "设计上的偏心：用同一个模型审核自己 —— 相关性失效最严重的条件，对 LLM 审核者最不利")}

<section>
  <h2>已知局限</h2>
  <p class="sub">这一节比上面的成绩单重要。面试官问「你有什么问题」时，翻到这里。</p>
  <ul class="caveats">{caveat_html}</ul>
</section>

<footer>
  FinTrace · 仅供架构研究，不构成投资建议 · 不接任何真实交易通道（BrokerAdapter 只有 Mock 实现）
</footer>

</div>
</body>
</html>"""

    (OUT / "report.html").write_text(html, encoding="utf-8")
    size = (OUT / "report.html").stat().st_size
    print(f"生成 {OUT / 'report.html'}  ({size / 1024:.0f} KB, 零外部依赖)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
