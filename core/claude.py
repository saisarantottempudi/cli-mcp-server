# core/claude.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union

from anthropic import Anthropic
from anthropic.types import Message, TextBlock


def _sanitize_tool_name(name: str) -> str:
    """
    Anthropic requires tool names to match: ^[a-zA-Z0-9_-]{1,128}$.
    This function converts spaces to underscores, removes invalid chars,
    and enforces the length limit.
    """
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_-]", "", name)
    return name[:128] or "tool"


def _sanitize_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Return a sanitized copy of tools where each tool's name matches Anthropic's regex.
    Supports both shapes:
      - {"name": "...", ...}
      - {"function": {"name": "..."}, ...}
    """
    if not tools:
        return []

    sanitized: List[Dict[str, Any]] = []
    debug_names: List[str] = []

    for t in tools:
        # Make a shallow copy so we don't mutate shared objects
        tool = dict(t)

        if "name" in tool and tool["name"]:
            tool["name"] = _sanitize_tool_name(str(tool["name"]))
            debug_names.append(tool["name"])
        elif "function" in tool and isinstance(tool["function"], dict) and tool["function"].get("name"):
            tool["function"] = dict(tool["function"])
            tool["function"]["name"] = _sanitize_tool_name(str(tool["function"]["name"]))
            debug_names.append(tool["function"]["name"])
        else:
            # If no recognizable name field, give it a safe default
            tool["name"] = "tool"
            debug_names.append(tool["name"])

        sanitized.append(tool)

    # Helpful during development to see exactly what goes to Anthropic:
    #print("DEBUG TOOL NAMES:", debug_names)
    return sanitized


class Claude:
    """
    Thin wrapper over Anthropic's Messages API with a few conveniences:
    - Helper methods to append user/assistant messages
    - Safe tool name sanitization to avoid 400s
    - Optional 'thinking' (for models that support it)
    """

    def __init__(self, model: str, client: Optional[Anthropic] = None):
        self.client = client or Anthropic()
        self.model = model

    # ---- message helpers -------------------------------------------------

    def add_user_message(self, messages: List[Dict[str, Any]], message: Union[str, Message, Dict[str, Any]]) -> None:
        if isinstance(message, Message):
            content = message.content
        elif isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = message
        messages.append({"role": "user", "content": content})

    def add_assistant_message(self, messages: List[Dict[str, Any]], message: Union[str, Message, Dict[str, Any]]) -> None:
        if isinstance(message, Message):
            content = message.content
        elif isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = message
        messages.append({"role": "assistant", "content": content})

    def text_from_message(self, message: Message) -> str:
        # Extract plain text from Anthropic's block-based message content
        parts: List[str] = []
        for block in message.content:
            if isinstance(block, TextBlock) or getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "\n".join(parts)

    # ---- chat call -------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
        temperature: float = 1.0,
        stop_sequences: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking: bool = False,
        thinking_budget: int = 1024,
        max_tokens: int = 8000,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Message:
        """
        Send a chat completion request to Anthropic.

        Args:
            messages: Anthropic-formatted message list (roles 'user'/'assistant').
            system: Optional system prompt string.
            temperature: Sampling temperature.
            stop_sequences: Optional list of strings to stop generation.
            tools: Optional list of tool definitions (will be sanitized).
            thinking: Enable 'thinking' API for supported models.
            thinking_budget: Token budget for the 'thinking' phase.
            max_tokens: Max output tokens.
            extra_params: Any additional params to forward to the SDK.

        Returns:
            Anthropic Message object.
        """

        params: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "temperature": temperature,
        }

        if stop_sequences:
            params["stop_sequences"] = stop_sequences

        if thinking:
            params["thinking"] = {"type": "enabled", "budget_tokens": int(thinking_budget)}

        if tools:
            params["tools"] = _sanitize_tools(tools)

        if system:
            params["system"] = system

        if extra_params:
            params.update(extra_params)

        # Perform the request
        message: Message = self.client.messages.create(**params)
        return message