#!/usr/bin/env python3
"""Shared chat-template rendering for the custom RustBPETokenizer.

Renders a message list to the exact chat format the SFT models were trained on
(see ``tokenizer.RustBPETokenizer.render_conversation``):

    <|endoftext|><|system_start|>...<|system_end|><|user_start|>...<|user_end|>
    <|assistant_start|>...<|assistant_end|>

This module is the single source of truth for the template so that lm-eval
(``EvalLM.apply_chat_template``), ``interact.py --instruct`` and the instruct
eval entrypoint all use the same rendering.
"""
from __future__ import annotations

from typing import Any

# NOTE: "<|bos|>" is only an *alias* in the r50k-based tokenizer used at
# inference (tokenizer.from_pretrained maps "<|bos|>" -> "<|endoftext|>", id
# 50256). Encoding the literal "<|bos|>" string would BPE it into ~5 subword
# tokens instead of the single bos id, so emit the tokenizer's real bos token.
# BUG (deferred): hardcoded "<|endoftext|>" splits into subwords on custom tokenizers using "<|bos|>".
BOS = "<|endoftext|>"
SYSTEM_START = "<|system_start|>"
SYSTEM_END = "<|system_end|>"
USER_START = "<|user_start|>"
USER_END = "<|user_end|>"
ASSISTANT_START = "<|assistant_start|>"
ASSISTANT_END = "<|assistant_end|>"
THINK_START = "<|think_start|>"
THINK_END = "<|think_end|>"
TOOL_START = "<|tool_start|>"
TOOL_END = "<|tool_end|>"
CODE_START = "<|code_start|>"
CODE_END = "<|code_end|>"
PYTHON_START = "<|python_start|>"
PYTHON_END = "<|python_end|>"
OUTPUT_START = "<|output_start|>"
OUTPUT_END = "<|output_end|>"

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def _render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError(f"Unknown content part: {part!r}")
            text = part.get("text", "")
            ptype = part.get("type", "text")
            if ptype == "text":
                parts.append(text)
            elif ptype == "think":
                parts.append(f"{THINK_START}{text}{THINK_END}")
            elif ptype == "code":
                parts.append(f"{CODE_START}{text}{CODE_END}")
            elif ptype == "python":
                parts.append(f"{PYTHON_START}{text}{PYTHON_END}")
            elif ptype == "python_output":
                parts.append(f"{OUTPUT_START}{text}{OUTPUT_END}")
            else:
                raise ValueError(f"Unknown part type: {ptype}")
        return "".join(parts)
    raise ValueError(f"Unknown content type: {type(content)}")


def render_chat(
    chat_history: list[dict[str, Any]],
    add_generation_prompt: bool = True,
    include_bos: bool = True,
) -> str:
    """Render a list of ``{"role": ..., "content": ...}`` dicts to the SFT chat string.

    Args:
        chat_history: Messages to render. ``content`` may be a plain string or a
            list of parts (``text``/``think``/``code``/``python``/``python_output``).
        add_generation_prompt: If True, end with a bare ``<|assistant_start|>`` so the
            model continues with an assistant response.
        include_bos: Prepend ``<|bos|>`` (matches ``render_conversation``).
    """
    if len(chat_history) == 0:
        raise ValueError("chat_history must contain at least one message")

    out: list[str] = []
    for message in chat_history:
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Unknown role: {role!r}")
        content = message.get("content", "")

        if role == "system":
            out.append(f"{SYSTEM_START}{_render_content(content)}{SYSTEM_END}")
        elif role == "user":
            out.append(f"{USER_START}{_render_content(content)}{USER_END}")
        elif role == "assistant":
            out.append(f"{ASSISTANT_START}{_render_content(content)}{ASSISTANT_END}")
        elif role == "tool":
            out.append(f"{TOOL_START}{_render_content(content)}{TOOL_END}")

    text = "".join(out)
    if add_generation_prompt:
        text += ASSISTANT_START

    return (BOS + text) if include_bos else text
