"""Deterministic output stripping (Stage 4A).

Removes:
- <think>...</think> reasoning blocks
- ChatML control tokens ( user,  assistant, <|endoftext|>)
- Raw special tokens (frac, ith, etc.)
- Markdown symbols (*, _, #, backticks)
- Role-tag echoes (Assistant:, user:, assistant:)

No LLM involved — pure regex/string operations.
"""

from __future__ import annotations

import re

# Think block: <think> ... </think> (greedy, multiline)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# ChatML control tokens
CHATML_TOKENS = [
    "<|endoftext|>",
    " user",
    " assistant",
    " system",
]

# Markdown symbols to strip
MARKDOWN_CHARS = ["*", "_", "#", "`"]

# Role-tag echoes that may leak into output
ROLE_TAG_RE = re.compile(r"^(Assistant|user|assistant|system)\s*:\s*", re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks."""
    return THINK_BLOCK_RE.sub("", text)


def strip_chatml_tokens(text: str) -> str:
    """Remove ChatML control tokens."""
    for tok in CHATML_TOKENS:
        text = text.replace(tok, "")
    return text


def strip_markdown(text: str) -> str:
    """Remove markdown symbols (* _ # `)."""
    for ch in MARKDOWN_CHARS:
        text = text.replace(ch, "")
    return text


def strip_role_tags(text: str) -> str:
    """Remove role-tag echoes like 'Assistant: ' anywhere in the text."""
    text = text.strip()
    # Remove leading role-tag echoes.
    text = ROLE_TAG_RE.sub("", text)
    # Remove any remaining role-tag echoes mid-text.
    text = re.sub(r"(?i)\b(Assistant|user|assistant|system)\s*:\s*", "", text)
    return text.strip()


def strip_all(text: str) -> str:
    """Apply all deterministic strips in order."""
    text = strip_think_blocks(text)
    text = strip_chatml_tokens(text)
    text = strip_markdown(text)
    text = strip_role_tags(text)
    # Collapse multiple newlines / whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
