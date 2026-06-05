"""OpenRouter compatibility shim that mimics anthropic.Anthropic().

When OPENROUTER_API_KEY is set, _get_client() in graph.py returns one of
these instead of the real Anthropic client.  The public surface is limited
to what graph.py actually uses:

    client.messages.create(
        model=..., max_tokens=..., system=..., tools=..., messages=...
    )

and the response fields: .content (list of blocks), .stop_reason.
"""
from __future__ import annotations

import json
import os
from typing import Optional


# ---------------------------------------------------------------------------
# Fake response object types (mirror anthropic SDK's shape)
# ---------------------------------------------------------------------------

class _TextBlock:
    type = "text"

    def __init__(self, text: str):
        self.text = text

    def __repr__(self):
        return f"TextBlock(text={self.text[:40]!r})"


class _ToolUseBlock:
    type = "tool_use"

    def __init__(self, id: str, name: str, input: dict):
        self.id = id
        self.name = name
        self.input = input

    def __repr__(self):
        return f"ToolUseBlock(name={self.name!r})"


class _Response:
    def __init__(self, content: list, stop_reason: str):
        self.content = content
        self.stop_reason = stop_reason


# ---------------------------------------------------------------------------
# Message format converters
# ---------------------------------------------------------------------------

def _is_fake_block(b) -> bool:
    return isinstance(b, (_TextBlock, _ToolUseBlock))


def _anthropic_to_openai_messages(system: str | None, messages: list) -> list:
    """Convert Anthropic-style message list to OpenAI-style."""
    result: list[dict] = []

    if system:
        result.append({"role": "system", "content": system})

    for msg in messages:
        role = msg["role"] if isinstance(msg, dict) else msg.role
        content = msg["content"] if isinstance(msg, dict) else msg.content

        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            result.append({"role": role, "content": str(content) if content else ""})
            continue

        # user message containing tool_result blocks
        if all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            for b in content:
                result.append({
                    "role": "tool",
                    "tool_call_id": b["tool_use_id"],
                    "content": b["content"],
                })
            continue

        # assistant message containing our fake block objects
        if any(_is_fake_block(b) for b in content):
            text_parts = [b.text for b in content if isinstance(b, _TextBlock)]
            tool_calls = [
                {
                    "id": b.id,
                    "type": "function",
                    "function": {
                        "name": b.name,
                        "arguments": json.dumps(b.input),
                    },
                }
                for b in content if isinstance(b, _ToolUseBlock)
            ]
            oai_msg: dict = {"role": "assistant"}
            oai_msg["content"] = " ".join(text_parts) if text_parts else None
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            result.append(oai_msg)
            continue

        # fallback: stringify
        result.append({"role": role, "content": " ".join(
            b.text if hasattr(b, "text") else str(b) for b in content
        )})

    return result


def _anthropic_to_openai_tools(tools: list | None) -> list | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _openai_response_to_fake(choice) -> _Response:
    msg = choice.message
    content_blocks: list = []

    if msg.content:
        content_blocks.append(_TextBlock(msg.content))

    if msg.tool_calls:
        for tc in msg.tool_calls:
            content_blocks.append(_ToolUseBlock(
                id=tc.id,
                name=tc.function.name,
                input=json.loads(tc.function.arguments or "{}"),
            ))

    stop_reason = "end_turn" if choice.finish_reason == "stop" else "tool_use"
    return _Response(content_blocks, stop_reason)


# ---------------------------------------------------------------------------
# Model name mapping
# ---------------------------------------------------------------------------

_MODEL_MAP = {
    # Anthropic internal names → OpenRouter names (add more as needed)
    "claude-sonnet-4-6":        "anthropic/claude-sonnet-4-5",
    "claude-haiku-4-5-20251001": "anthropic/claude-haiku-4-5",
    "claude-opus-4-8":          "anthropic/claude-opus-4-5",
}


def _map_model(name: str) -> str:
    """Convert an Anthropic model name to an OpenRouter model name."""
    # Allow explicit overrides via env, e.g. OPENROUTER_MODEL_claude-sonnet-4-6=anthropic/...
    env_key = f"OPENROUTER_MODEL_{name.replace('-', '_')}"
    override = os.environ.get(env_key)
    if override:
        return override
    if name in _MODEL_MAP:
        return _MODEL_MAP[name]
    # If it already looks like a provider/model slug, pass through.
    if "/" in name:
        return name
    # Otherwise, prepend anthropic/ and hope for the best.
    return f"anthropic/{name}"


# ---------------------------------------------------------------------------
# Public client interface
# ---------------------------------------------------------------------------

class _MessagesNamespace:
    def __init__(self, openai_client):
        self._client = openai_client

    def create(
        self,
        model: str,
        messages: list,
        max_tokens: int = 4096,
        system: Optional[str] = None,
        tools: Optional[list] = None,
        **kwargs,
    ) -> _Response:
        oai_model = _map_model(model)
        oai_messages = _anthropic_to_openai_messages(system, messages)
        oai_tools = _anthropic_to_openai_tools(tools)

        call_kwargs: dict = dict(
            model=oai_model,
            messages=oai_messages,
            max_tokens=max_tokens,
        )
        if oai_tools:
            call_kwargs["tools"] = oai_tools

        response = self._client.chat.completions.create(**call_kwargs)
        return _openai_response_to_fake(response.choices[0])


class OpenRouterClient:
    """Drop-in for anthropic.Anthropic() using OpenRouter's OpenAI-compatible API."""

    def __init__(self, api_key: str, **kwargs):
        from openai import OpenAI  # imported here to keep the module importable even without openai
        self._oai = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        self.messages = _MessagesNamespace(self._oai)
