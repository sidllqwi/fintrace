"""决策层：可插拔 Decider + 强 schema 提案。

**本包不得 import `fintrace.broker`。**
这是"AI 碰不到钱"的结构性保证，由 `tests/test_boundary.py` 静态 + 运行时双重断言。
"""
from .decider import (  # noqa: F401
    DECIDERS,
    DebateAgent,
    DebateWithCounterfactual,
    DecisionContext,
    DecisionResult,
    SingleAgent,
    build_context,
    make_decider,
)
from .llm import LLMClient, LLMError, LLMResponse  # noqa: F401
from .prompts import PROMPT_VERSION  # noqa: F401
from .schema import Evidence, Proposal, admit, parse_proposal, parse_ref  # noqa: F401

__all__ = [
    "LLMClient", "LLMResponse", "LLMError",
    "Proposal", "Evidence", "admit", "parse_proposal", "parse_ref",
    "DecisionContext", "DecisionResult", "build_context",
    "SingleAgent", "DebateAgent", "DebateWithCounterfactual",
    "DECIDERS", "make_decider", "PROMPT_VERSION",
]
