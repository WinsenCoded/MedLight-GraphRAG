"""Unified OpenAI-compatible Async/Sync LLM Client for vLLM / SGLang HPC Serving."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from medlight_graphrag.telemetry import TokenTelemetryMiddleware, count_tokens

load_dotenv()


def parse_json_robust(text: str) -> dict[str, Any]:
    """Robustly parse JSON from LLM output, stripping thinking tags or markdown fences."""
    cleaned = text.strip()
    # Strip DeepSeek-R1 / Qwen3 <think>...</think> blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract first outermost {...}
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {}


class BaseLLMClient(Protocol):
    model_id: str

    def complete(
        self,
        prompt: str,
        phase: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str: ...

    async def acomplete(
        self,
        prompt: str,
        phase: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str: ...


class OpenAICompatibleLLMClient:
    """Connects seamlessly to local vLLM / SGLang servers spawned inside Slurm jobs."""

    def __init__(
        self,
        model_id: str,
        base_url: str | None = None,
        api_key: str | None = None,
        telemetry: TokenTelemetryMiddleware | None = None,
        timeout: float = 180.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        self._aclient = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)

    def _build_messages(self, prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def _extract_usage(self, resp: Any, prompt: str, output_text: str) -> tuple[int, int, int]:
        usage = getattr(resp, "usage", None)
        if usage is not None:
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
            return p_tok, c_tok, cached
        return count_tokens(prompt), count_tokens(output_text), 0

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    def complete(
        self,
        prompt: str,
        phase: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "qwen3" in self.model_id.lower():
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = self._client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_tok, c_tok, cached = self._extract_usage(resp, prompt, text)
        self.telemetry.record_llm_call(
            phase=phase,
            model_id=self.model_id,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached,
            latency_ms=latency_ms,
        )
        return text

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    async def acomplete(
        self,
        prompt: str,
        phase: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "qwen3" in self.model_id.lower():
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = await self._aclient.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_tok, c_tok, cached = self._extract_usage(resp, prompt, text)
        self.telemetry.record_llm_call(
            phase=phase,
            model_id=self.model_id,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached,
            latency_ms=latency_ms,
        )
        return text
