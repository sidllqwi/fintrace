"""决策层：可插拔的 Decider。

三种实现共用同一个接口，**这样才能做消融实验**（M4）：
  SingleAgent            -> 1 次调用
  DebateAgent            -> 3 次调用（多 / 空 / 裁决）
  DebateWithCounterfactual -> 4 次调用（多三 + 一次自我否证）

注意本模块**不 import broker**。Agent 层在依赖注入层面就拿不到下单接口，
这是"AI 不碰钱"的结构性保证，不是靠注释。
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import pandas as pd

from ..data.snapshot import DataSnapshot, PriceView
from ..engine.indicators import atr, momentum, realized_vol, sma
from .llm import LLMClient, LLMResponse
from .prompts import (
    PROMPT_VERSION,
    SYSTEM_BEAR,
    SYSTEM_BULL,
    SYSTEM_COUNTERFACTUAL,
    SYSTEM_JUDGE,
    SYSTEM_REPAIR,
    SYSTEM_RESEARCH,
    debate_user_msg,
    judge_user_msg,
    research_user_msg,
)
from .schema import Proposal, admit, parse_proposal


# ---------------------------------------------------------------------------
# 上下文：指标全部由确定性代码算好，模型只读数字
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecisionContext:
    snapshot_id: str
    asof: pd.Timestamp
    candidates: list[str]
    digest: str
    prices: dict[str, float]


def build_context(
    snap: DataSnapshot,
    asof: str | pd.Timestamp,
    candidates: list[str],
    lookback: int = 60,
) -> DecisionContext:
    """在 asof 处构造决策上下文。视图已物理截断，不可能看到未来。"""
    view: PriceView = snap.as_of(asof)
    ts = view.asof

    lines: list[str] = []
    prices: dict[str, float] = {}
    for sym in candidates:
        h = view.history(sym, lookback)
        if len(h) < 22:
            continue
        close = h["close"]
        last = float(close.iloc[-1])
        prices[sym] = last
        ma20 = float(sma(close, 20).iloc[-1]) if len(close) >= 20 else float("nan")
        mom = momentum(
            view.close_matrix().loc[:, [sym]] if sym in view.close_matrix().columns
            else pd.DataFrame(), 20
        )
        mom_v = float(mom.iloc[0]) if len(mom) else float("nan")
        vol = float(realized_vol(close, 20).iloc[-1])
        atr_v = float(atr(h, 14).iloc[-1])
        lines.append(
            f"{sym}  last={last:.2f}  ma20={ma20:.2f}  mom20={mom_v:+.2%}  "
            f"vol20={vol:.1%}  atr14={atr_v:.2f}  bars={len(h)}"
        )

    digest = "\n".join(lines) if lines else "(no data)"
    return DecisionContext(
        snapshot_id=snap.snapshot_id,
        asof=ts,
        candidates=[s for s in candidates if s in prices],
        digest=digest,
        prices=prices,
    )


# ---------------------------------------------------------------------------
# 结果
# ---------------------------------------------------------------------------
@dataclass
class DecisionResult:
    decider: str
    trace_id: str
    snapshot_id: str
    asof: str
    prompt_version: str
    symbol: str
    proposal: Proposal | None = None
    problems: list[str] = field(default_factory=list)
    error: str | None = None
    calls: list[dict] = field(default_factory=list)
    raw_texts: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    counterfactual: str | None = None
    repairs: int = 0
    repair_errors: list[str] = field(default_factory=list)

    @property
    def admitted(self) -> bool:
        """能不能进风控网关。"""
        return self.proposal is not None and not self.problems and self.error is None

    def to_trace(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "decider": self.decider,
            "snapshot_id": self.snapshot_id,
            "asof": self.asof,
            "prompt_version": self.prompt_version,
            "symbol": self.symbol,
            "admitted": self.admitted,
            "problems": self.problems,
            "error": self.error,
            "proposal": self.proposal.model_dump() if self.proposal else None,
            "calls": self.calls,
            "counterfactual": self.counterfactual,
            "repairs": self.repairs,
            "repair_errors": self.repair_errors,
            "elapsed_s": round(self.elapsed_s, 3),
        }


class Decider(Protocol):
    name: str

    def decide(self, ctx: DecisionContext, symbol: str) -> DecisionResult: ...


# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------
class _Base:
    name = "base"

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def _record(self, res: DecisionResult, resp: LLMResponse) -> None:
        res.calls.append(resp.cost_note())
        res.raw_texts.append(resp.content)

    def _finalize(
        self, res: DecisionResult, text: str | None, ctx: DecisionContext, symbol: str,
        allow_repair: bool = True,
    ) -> DecisionResult:
        if text is None:
            res.error = "no output produced"
            return res

        proposal, err = parse_proposal(text)
        if err and allow_repair:
            # 修复重试：把校验错误喂回去。失败次数本身是"模型输出不合格"的证据，
            # 必须记进 trace —— 否则会显得模型一次就写对了。
            res.repairs += 1
            try:
                fix = self.client.chat(
                    [
                        {"role": "system", "content": SYSTEM_REPAIR},
                        {"role": "user",
                         "content": f"Validator error:\n{err}\n\nYour previous output:\n{text[:2000]}\n\n"
                                    f"Candidate symbol: {symbol}. Return only the corrected JSON."},
                    ],
                    json_mode=True,
                    max_tokens=700,
                    temperature=0.0,
                )
                self._record(res, fix)
                res.repair_errors.append(err)
                proposal, err = parse_proposal(fix.content)
            except Exception as exc:  # noqa: BLE001
                res.problems.append(f"repair attempt failed: {exc}")

        if err:
            res.error = err
            return res

        res.proposal = proposal
        res.problems = admit(
            proposal,
            asof=ctx.asof.date(),
            allowed_symbols=set(ctx.candidates),
            prices=ctx.prices,
        )
        return res

    def _new_result(self, ctx: DecisionContext, symbol: str) -> DecisionResult:
        return DecisionResult(
            decider=self.name,
            trace_id=uuid.uuid4().hex[:16],
            snapshot_id=ctx.snapshot_id,
            asof=ctx.asof.strftime("%Y-%m-%d"),
            prompt_version=PROMPT_VERSION,
            symbol=symbol,
        )


# ---------------------------------------------------------------------------
# 单 Agent
# ---------------------------------------------------------------------------
class SingleAgent(_Base):
    name = "single"

    def decide(self, ctx: DecisionContext, symbol: str) -> DecisionResult:
        import time

        t0 = time.time()
        res = self._new_result(ctx, symbol)
        try:
            resp = self.client.chat(
                [
                    {"role": "system", "content": SYSTEM_RESEARCH.replace("{asof}", res.asof)},
                    {"role": "user", "content": research_user_msg(ctx.digest, symbol, res.asof)},
                ],
                json_mode=True,
                max_tokens=700,
            )
            self._record(res, resp)
            self._finalize(res, resp.content, ctx, symbol)
        except Exception as exc:  # noqa: BLE001
            res.error = f"{type(exc).__name__}: {exc}"
        res.elapsed_s = time.time() - t0
        return res


# ---------------------------------------------------------------------------
# 多空辩论
# ---------------------------------------------------------------------------
class DebateAgent(_Base):
    name = "debate"

    def __init__(self, client: LLMClient, rounds: int = 1) -> None:
        super().__init__(client)
        self.rounds = max(1, rounds)

    def decide(self, ctx: DecisionContext, symbol: str) -> DecisionResult:
        import time

        t0 = time.time()
        res = self._new_result(ctx, symbol)
        try:
            bull_text, bear_text = "", ""
            for r in range(self.rounds):
                b = self.client.chat(
                    [
                        {"role": "system", "content": SYSTEM_BULL},
                        {"role": "user", "content": debate_user_msg(ctx.digest, symbol, res.asof)},
                    ],
                    max_tokens=350,
                    temperature=0.2,
                )
                self._record(res, b)
                bull_text = b.content

                s = self.client.chat(
                    [
                        {"role": "system", "content": SYSTEM_BEAR},
                        {"role": "user", "content": debate_user_msg(ctx.digest, symbol, res.asof)},
                    ],
                    max_tokens=350,
                    temperature=0.2,
                )
                self._record(res, s)
                bear_text = s.content
                res.calls[-1]["round"] = r + 1
                res.calls[-2]["round"] = r + 1

            j = self.client.chat(
                [
                    {"role": "system", "content": SYSTEM_JUDGE.replace("{asof}", res.asof)},
                    {"role": "user",
                     "content": judge_user_msg(ctx.digest, symbol, res.asof, bull_text, bear_text)},
                ],
                json_mode=True,
                max_tokens=700,
            )
            self._record(res, j)
            self._finalize(res, j.content, ctx, symbol)
        except Exception as exc:  # noqa: BLE001
            res.error = f"{type(exc).__name__}: {exc}"
        res.elapsed_s = time.time() - t0
        return res


# ---------------------------------------------------------------------------
# 辩论 + 反事实检验
# ---------------------------------------------------------------------------
class DebateWithCounterfactual(DebateAgent):
    name = "debate_cf"

    def decide(self, ctx: DecisionContext, symbol: str) -> DecisionResult:
        res = super().decide(ctx, symbol)
        if res.proposal is None:
            return res
        try:
            import time

            t0 = time.time()
            cf = self.client.chat(
                [
                    {"role": "system", "content": SYSTEM_COUNTERFACTUAL},
                    {"role": "user",
                     "content": (
                         f"My decision: {json.dumps(res.proposal.model_dump(), ensure_ascii=False)}\n"
                         f"Data:\n{ctx.digest}"
                     )},
                ],
                max_tokens=250,
                temperature=0.2,
            )
            res.calls.append(cf.cost_note())
            res.raw_texts.append(cf.content)
            res.counterfactual = cf.content
            res.elapsed_s += time.time() - t0
        except Exception as exc:  # noqa: BLE001
            res.problems.append(f"counterfactual failed: {exc}")
        return res


DECIDERS = {
    "single": SingleAgent,
    "debate": DebateAgent,
    "debate_cf": DebateWithCounterfactual,
}


def make_decider(kind: str, client: LLMClient) -> Decider:
    if kind not in DECIDERS:
        raise ValueError(f"unknown decider {kind!r}, choose from {list(DECIDERS)}")
    return DECIDERS[kind](client)
