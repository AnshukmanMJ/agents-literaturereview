"""Central LLM client factory — routes to OpenRouter (Nemotron) via OpenAI-compatible API."""
from __future__ import annotations

import json
import re
from typing import Optional

from openai import AsyncOpenAI

from src.config import OPENROUTER_BASE_URL, settings

_REASONING_MODELS = {
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/nemotron-3-nano-30b-a3b",
    "nvidia/nemotron-3-nano-30b-a3b:free",
}


def get_llm_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "https://github.com/lit-review-agent",
            "X-Title": "Literature Review Agent",
        },
    )


def _extract_content(choice: object) -> str:  # type: ignore[type-arg]
    msg = choice.message  # type: ignore[union-attr]
    if msg.content:
        return msg.content
    if hasattr(msg, "reasoning") and msg.reasoning:
        return msg.reasoning
    return ""


def _token_budget(model: str, requested: int) -> int:
    if model in _REASONING_MODELS:
        return max(requested * 6, 8192)
    return requested


def _extract_json(text: str) -> str:
    """Pull the first valid JSON object from a text that may contain reasoning prose."""
    text = text.strip()

    # Strip markdown fences
    if "```" in text:
        for block in re.findall(r"```(?:json)?\s*([\s\S]*?)```", text):
            try:
                json.loads(block.strip())
                return block.strip()
            except json.JSONDecodeError:
                pass

    # Try the full text directly
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # Find first {...} or [...] balanced block
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        if start == -1:
            continue
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == start_char:
                depth += 1
            elif ch == end_char:
                depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    break

    return "{}"


async def chat(
    model: str,
    messages: list[dict[str, str]],
    system: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    client = get_llm_client()
    full_messages: list[dict[str, str]] = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    response = await client.chat.completions.create(
        model=model,
        messages=full_messages,  # type: ignore[arg-type]
        max_tokens=_token_budget(model, max_tokens),
        temperature=temperature,
    )
    return _extract_content(response.choices[0])


async def chat_json(
    model: str,
    messages: list[dict[str, str]],
    system: Optional[str] = None,
    max_tokens: int = 1024,
) -> str:
    client = get_llm_client()
    full_messages: list[dict[str, str]] = []
    if system:
        full_messages.append({"role": "system", "content": system})

    # All Nemotron models reason before answering; append JSON instruction
    amended = list(messages)
    if amended:
        amended[-1] = {
            **amended[-1],
            "content": amended[-1]["content"] + "\n\nRespond with a valid JSON object only. No markdown fences. No text outside the JSON.",
        }
    full_messages.extend(amended)

    response = await client.chat.completions.create(
        model=model,
        messages=full_messages,  # type: ignore[arg-type]
        max_tokens=_token_budget(model, max_tokens),
        temperature=0.0,
    )
    raw = _extract_content(response.choices[0])
    return _extract_json(raw)
