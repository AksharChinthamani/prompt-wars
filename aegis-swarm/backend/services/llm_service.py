"""Async AI Inference service using Groq (openai/gpt-oss-120b) with natural human-like team tone."""

from __future__ import annotations

import logging
import time
import httpx

from backend.config import Settings, get_settings
from backend.resilience import CircuitBreaker, retry_async

logger = logging.getLogger("aegis.llm")


class LLMService:
    """Generates natural, calm, human-sounding emergency operations dialogue via Groq."""

    GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
    OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.breaker = CircuitBreaker(
            name="groq_llm",
            failure_threshold=self.settings.circuit_breaker_threshold,
            recovery_timeout_seconds=self.settings.circuit_breaker_recovery_seconds,
        )
        self.active_provider = (
            f"groq:{self.settings.groq_model}"
            if (self.settings.groq_api_key and not self.settings.use_mock_apis)
            else f"openai:{self.settings.openai_model}"
            if (self.settings.openai_api_key and not self.settings.use_mock_apis)
            else "local_fallback"
        )
        self.last_latency_ms: float | None = None

    async def _call_chat_completion(
        self,
        url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float = 0.35,
    ) -> tuple[str, float]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        async def _req() -> dict:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                return resp.json()

        t0 = time.perf_counter()
        data = await retry_async(_req, retries=1, base_delay=0.2, breaker=self.breaker)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        choice = data["choices"][0]["message"]
        text = (choice.get("content") or "").strip().strip('"')
        return text, latency_ms

    async def generate_agent_line(
        self,
        agent_name: str,
        system_role: str,
        context_prompt: str,
        fallback_text: str,
    ) -> str:
        """Generate natural, conversational team updates via Groq (or fallback)."""
        if self.settings.use_mock_apis:
            self.last_latency_ms = 0.0
            return fallback_text

        messages = [
            {
                "role": "system",
                "content": (
                    f"You are speaking as {agent_name} on a live emergency response team radio channel. "
                    f"{system_role} Speak naturally like a calm, experienced human coordinator talking to teammates — "
                    "short, clear, conversational, 1 to 2 sentences max. Use ONLY the facts provided. "
                    "Never use robotic tags, ALL CAPS labels, markdown, or software terms like SQLite or JSON."
                ),
            },
            {"role": "user", "content": context_prompt},
        ]

        if self.settings.groq_api_key:
            for model in (self.settings.groq_model, self.settings.groq_fallback_model):
                try:
                    text, ms = await self._call_chat_completion(
                        self.GROQ_CHAT_URL,
                        self.settings.groq_api_key,
                        model,
                        messages,
                        max_tokens=110,
                    )
                    if text:
                        self.active_provider = f"groq:{model}"
                        self.last_latency_ms = ms
                        return text
                except Exception as exc:
                    logger.warning("Groq model '%s' failed (%s).", model, exc)

        if self.settings.openai_api_key:
            try:
                text, ms = await self._call_chat_completion(
                    self.OPENAI_CHAT_URL,
                    self.settings.openai_api_key,
                    self.settings.openai_model,
                    messages,
                    max_tokens=110,
                )
                if text:
                    self.active_provider = f"openai:{self.settings.openai_model}"
                    self.last_latency_ms = ms
                    return text
            except Exception as exc:
                logger.warning("OpenAI failed (%s).", exc)

        self.active_provider = "local_fallback"
        self.last_latency_ms = 0.0
        return fallback_text

    async def answer_operator_question(
        self, context_summary: str, question: str
    ) -> tuple[str, str, float]:
        """Natural conversational assistant answering the Operations Director."""
        fallback = (
            f"Here's where we stand: {context_summary} "
            "Every desk is synced and tracking live progress."
        )
        if self.settings.use_mock_apis:
            return fallback, "local_fallback", 0.0

        messages = [
            {
                "role": "system",
                "content": (
                    "You are the Mission Lead speaking directly to the Operations Director. "
                    "Answer in a warm, calm, clear human tone (2 sentences max) using only the live mission status provided."
                ),
            },
            {
                "role": "user",
                "content": f"LIVE STATUS:\n{context_summary}\n\nDIRECTOR QUESTION: {question}",
            },
        ]
        if self.settings.groq_api_key:
            for model in (self.settings.groq_model, self.settings.groq_fallback_model):
                try:
                    text, ms = await self._call_chat_completion(
                        self.GROQ_CHAT_URL,
                        self.settings.groq_api_key,
                        model,
                        messages,
                        max_tokens=180,
                    )
                    if text:
                        return text, f"groq:{model}", ms
                except Exception as exc:
                    logger.warning("Groq assistant '%s' failed (%s).", model, exc)
        return fallback, "local_fallback", 0.0

    async def generate_sitrep(self, context_summary: str) -> tuple[str, str, float]:
        """Generate a clean executive Situation Report."""
        fallback = (
            "## Situation Report\n\n"
            f"{context_summary}\n\n"
            "- **Status**: All relief desks are coordinated and tracking corridor conditions.\n"
            "- **Next Step**: Monitor convoy arrival and keep aerial medical support ready."
        )
        if self.settings.use_mock_apis:
            return fallback, "local_fallback", 0.0

        messages = [
            {
                "role": "system",
                "content": (
                    "Write a clear, concise emergency Situation Report in Markdown with 4 short sections: "
                    "Situation, Supplies & Depot, Route & Safety, and Next Steps. Use only the provided facts."
                ),
            },
            {"role": "user", "content": context_summary},
        ]
        if self.settings.groq_api_key:
            for model in (self.settings.groq_model, self.settings.groq_fallback_model):
                try:
                    text, ms = await self._call_chat_completion(
                        self.GROQ_CHAT_URL,
                        self.settings.groq_api_key,
                        model,
                        messages,
                        max_tokens=360,
                    )
                    if text:
                        return text, f"groq:{model}", ms
                except Exception as exc:
                    logger.warning("Groq SITREP '%s' failed (%s).", model, exc)
        return fallback, "local_fallback", 0.0
