"""Parity tests between the training-time tokenizer renderer
(``RustBPETokenizer.render_conversation``) and the inference-time string
renderer (``chat_template.render_chat``).

The SFT shards were produced with ``render_conversation`` (sft_data.py), so
any prompt built at inference must tokenize to the exact same ids. These tests
enforce that:

- ``render_chat(...)`` tokenizes identically to ``render_conversation`` ids
  (including ``<|endoftext|>`` as bos, NOT the non-special literal ``<|bos|>``)
- the supervision mask derivable from the rendered token stream matches the
  mask ``render_conversation`` assigns to assistant tokens (assistant_end is
  supervised, ``<|output_start|>``..``<|output_end|>`` regions are not)
- the generation prompt (bare trailing ``<|assistant_start|>``) matches
  ``render_conversation`` ids + assistant_start
"""
import copy
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from tokenizer import get_tokenizer  # noqa: E402
from tokenizer.chat_template import render_chat  # noqa: E402

ASSISTANT_START = "<|assistant_start|>"
ASSISTANT_END = "<|assistant_end|>"
OUTPUT_START = "<|output_start|>"
OUTPUT_END = "<|output_end|>"

CONVERSATIONS = [
    # simple single turn
    {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4."},
        ]
    },
    # multi-turn with think/code/python/python_output parts
    {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Solve: 17*23"},
            {
                "role": "assistant",
                "content": [
                    {"type": "think", "text": "compute"},
                    {"type": "text", "text": "The answer is 391."},
                    {"type": "code", "text": "print(391)"},
                ],
            },
            {"role": "user", "content": "Explain step by step."},
            {
                "role": "assistant",
                "content": [
                    {"type": "think", "text": "explain"},
                    {"type": "python", "text": "17*23"},
                    {"type": "python_output", "text": "391"},
                    {"type": "text", "text": "17 times 23 is 391."},
                ],
            },
        ]
    },
    # tool call + tool result turn
    {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Get the weather."},
            {"role": "assistant", "content": [{"type": "python", "text": "weather()"}]},
            {"role": "tool", "content": '{"temp": 21}'},
            {"role": "assistant", "content": "It is 21 degrees."},
        ]
    },
    # user-only (generation prompt)
    {"messages": [{"role": "user", "content": "hi"}]},
    # raw reasoning markers inside a plain assistant string
    {
        "messages": [
            {"role": "user", "content": "solve"},
            {"role": "assistant", "content": "<think>let me check</think>Answer: 42"},
        ]
    },
    # consecutive turns / empty assistant reply
    {
        "messages": [
            {"role": "user", "content": "end"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "ok"},
        ]
    },
]

CONV_IDS = [
    "single_turn",
    "multipart_assistant",
    "tool_turn",
    "user_only",
    "raw_think_markers",
    "consecutive_turns",
]


def _expected_mask(tokenizer, ids):
    """Derive the supervision mask from the rendered token stream with the same
    tag rules as ``render_conversation``: mask=1 on assistant content
    (including ``<|assistant_end|>``), except python_output regions."""
    a_start = tokenizer.encode_special(ASSISTANT_START)
    a_end = tokenizer.encode_special(ASSISTANT_END)
    o_start = tokenizer.encode_special(OUTPUT_START)
    o_end = tokenizer.encode_special(OUTPUT_END)
    mask = [0] * len(ids)
    in_assistant = False
    in_output = False
    for i, t in enumerate(ids):
        if t == a_start:
            in_assistant = True
            continue
        if t == a_end:
            in_assistant = False
            mask[i] = 1
            continue
        if in_assistant:
            if t == o_start:
                in_output = True
                continue
            if t == o_end:
                in_output = False
                continue
            mask[i] = 0 if in_output else 1
    return mask


@pytest.mark.parametrize("conv", CONVERSATIONS, ids=CONV_IDS)
def test_render_chat_tokenizes_like_render_conversation(conv):
    tokenizer = get_tokenizer("pretrained")
    ids, mask = tokenizer.render_conversation(copy.deepcopy(conv), max_tokens=1 << 20)
    text = render_chat(conv["messages"], add_generation_prompt=False, include_bos=True)
    ids_from_str = tokenizer.encode(text)
    assert ids_from_str == ids, f"ids mismatch: {ids_from_str} != {ids}"
    assert mask == _expected_mask(tokenizer, ids_from_str), "supervision mask mismatch"


def test_render_chat_bos_is_endoftext_not_literal_bos():
    tokenizer = get_tokenizer("pretrained")
    # "<|bos|>" is only an alias; encoding the literal string must NOT appear
    text = render_chat(CONVERSATIONS[0]["messages"], add_generation_prompt=False, include_bos=True)
    ids = tokenizer.encode(text)
    literal_bos_pieces = tokenizer.encode("<|bos|>")
    assert ids[: len(literal_bos_pieces)] != literal_bos_pieces
    assert ids[0] == tokenizer.get_bos_token_id()


def test_render_chat_generation_prompt_matches_render_for_completion():
    tokenizer = get_tokenizer("pretrained")
    conv = CONVERSATIONS[3]  # user-only
    ids, _ = tokenizer.render_conversation(copy.deepcopy(conv), max_tokens=1 << 20)
    text = render_chat(conv["messages"], add_generation_prompt=True, include_bos=True)
    assert tokenizer.encode(text) == ids + [tokenizer.encode_special(ASSISTANT_START)]
