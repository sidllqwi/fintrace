"""LLM 客户端（OpenAI 兼容）。

三个实测出来的约束，都写进代码了：

1. **必须带 User-Agent。** 默认的 Python-urllib UA 会被代理 WAF 直接 502。
2. **每次调用固定约 10.2k prompt tokens 的不可见注入。**
   发一句 "hi" 也是 10301 prompt / 10138 cached。
   这部分我们看不到、改不了，只能如实记录下来 —— 见 `LLMResponse.hidden_prompt_tokens`。
3. **延迟 2.5~8 秒。** 一个决策点多轮调用就是几十秒，评测 200 个决策点要按小时算。

关于"可追溯性"的诚实说明：
   代理注入的 system prompt 不在我们的控制范围内，因此**本模块无法保证
   "模型看到的全部输入都被记录"**。trace 里会明确写出 hidden_prompt_tokens，
   把这个缺口标出来，而不是假装输入只有我们自己发的那部分。
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from ..config import LLMConfig


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    content: str
    model: str
    latency_s: float
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    hidden_prompt_tokens: int = 0      # 我们没发、但被计费的 token
    attempts: int = 1
    raw: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def cost_note(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "hidden_prompt_tokens": self.hidden_prompt_tokens,
            "latency_s": round(self.latency_s, 3),
            "attempts": self.attempts,
        }


class LLMClient:
    """最小 OpenAI 兼容客户端。不引第三方 SDK，减少依赖面。"""

    def __init__(self, cfg: LLMConfig | None = None, api_key: str | None = None) -> None:
        self.cfg = cfg or LLMConfig()
        self.api_key = api_key or os.environ.get(self.cfg.api_key_env, "")
        if not self.api_key:
            raise LLMError(
                f"missing API key: set env var {self.cfg.api_key_env}. "
                "Do NOT hardcode it."
            )
        # 实测基线：一次几乎为空的请求的 prompt_tokens。用于估算隐藏注入量。
        self._baseline_prompt_tokens: int | None = None

    # -- 底层 ---------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.cfg.user_agent,   # 不加这个会 502
        }

    def _post(self, payload: dict) -> dict:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
            return json.loads(r.read())

    @staticmethod
    def _approx_tokens(text: str) -> int:
        """粗估我们发出去的 token（英文约 4 字符/token，中文约 1.5 字符/token）。"""
        return max(1, len(text) // 3)

    # -- 对外 ---------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int = 800,
        temperature: float | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        t0 = time.time()
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                raw = self._post(payload)
                latency = time.time() - t0
                usage = raw.get("usage") or {}
                our_tokens = sum(self._approx_tokens(m.get("content", "")) for m in messages)
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                # 只有明显超出我们发出量时才算"隐藏注入"。
                # 否则近似误差会被误报成注入（flash 的 prompt=31，估算是 1，差 30 不该报警）。
                delta = prompt_tokens - our_tokens
                hidden = delta if delta > 500 else 0

                return LLMResponse(
                    content=raw["choices"][0]["message"]["content"] or "",
                    model=raw.get("model", self.cfg.model),
                    latency_s=latency,
                    prompt_tokens=prompt_tokens,
                    cached_tokens=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    hidden_prompt_tokens=hidden,
                    attempts=attempt,
                    raw=raw,
                )
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")[:300]
                except Exception:  # noqa: BLE001
                    pass
                last_err = LLMError(f"HTTP {exc.code}: {body}")
                # 4xx 除了 429 之外不重试（请求本身有问题）
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise last_err from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = LLMError(f"{type(exc).__name__}: {exc}")

            time.sleep(min(2 ** (attempt - 1), 8))

        raise LLMError(f"chat failed after {self.cfg.max_retries} attempts: {last_err}")

    def probe_hidden_prompt(self) -> int:
        """发一次极短请求，测出代理注入的固定 token 量。"""
        r = self.chat([{"role": "user", "content": "hi"}], max_tokens=8)
        ours = self._approx_tokens("hi")
        self._baseline_prompt_tokens = max(0, r.prompt_tokens - ours)
        return self._baseline_prompt_tokens
