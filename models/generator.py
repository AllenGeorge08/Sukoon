"""Stage 3 — Empathetic response generation via local Q8_0 GGUF.

Runs models/Qwen3-1.7B.Q8_0.gguf locally on CPU using llama-cpp-python.
Language-aware token caps: Hindi (Devanagari) → 500, else → 300.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import List

from dotenv import load_dotenv
load_dotenv()

from llama_cpp import Llama

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts import GENERATOR_SYSTEM_PROMPT
from utils.lang_classifier import classify_language

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")


logger = logging.getLogger("sukoon.stage3")

GGUF_PATH = "models/Qwen3-1.7B.Q8_0.gguf"

# CPU performance knobs (env-overridable)
N_CTX = int(os.environ.get("GGUF_N_CTX", "1024"))
N_THREADS = int(os.environ.get("GGUF_N_THREADS", "4"))
N_BATCH = int(os.environ.get("GGUF_N_BATCH", "8"))

# Language-aware token caps
MAX_TOKENS_HINDI = 500
MAX_TOKENS_OTHER = 300

# Generation settings per training spec
TEMPERATURE = float(os.environ.get("GGUF_TEMPERATURE", "0.7"))
TOP_P = float(os.environ.get("GGUF_TOP_P", "0.8"))
TOP_K = int(os.environ.get("GGUF_TOP_K", "20"))
REPEAT_PENALTY = float(os.environ.get("GGUF_REPEAT_PENALTY", "1.0"))

# Stop sequences per training spec
STOP_SEQUENCES = ["\n", "<|endoftext|>", " assistant"]

def _max_tokens_for(language: str) -> int:
    """Return max_tokens based on language: Hindi gets more tokens."""
    return MAX_TOKENS_HINDI if language == "hi" else MAX_TOKENS_OTHER

def _strip_think_blocks(text: str) -> str:
    """Remove <think>…</think> blocks."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def _strip_helpline(text: str) -> str:
    """Drop Tele MANAS / 14416 sentences (crisis router adds helpline itself)."""
    text = re.sub(
        r"[^.?!।]*\b(?:tele[\s-]?manas|14416)\b[^.?!。]*[.?!।]?\s*",
        "",
        text,
        flags=re.I,
    )
    return text.strip()


def _trim_to_last_sentence(text: str) -> str:
    """Trim to last complete sentence ending in ., !, ?, or ।."""
    ends = list(re.finditer(r"[.?!।]", text))
    if ends:
        text = text[: ends[-1].end()]
    return text.strip()


def build_prompt(
    user_input: str,
    history: List[dict],
    language: str,
) -> str:
    """Build exact training-format prompt.

    Format:
      system\n{SYSTEM_PROMPT}{HINT}\n
      user\n{earlier user message}\n
      assistant\n{earlier assistant reply}\n
      user\n{current user message}\n
      assistant\n<think>\n\n</think>\n\n

    SYSTEM_PROMPT is the exact training prompt — not edited.
    HINT is one optional sentence appended after SYSTEM_PROMPT.
    History: at most last 4 messages.
    Past assistant turns have no think block; stored replies already cleaned.
    """
    HINTS = {
        "en": " Reply in 2-3 short sentences.",
        "hinglish": " The user is writing in Hinglish; reply in Hinglish (Roman script). Reply in 2-3 short sentences.",
        "hi": " The user is writing in Hindi; reply in Hindi (Devanagari script). Reply in 2-3 short sentences.",
    }

    hint = HINTS.get(language, HINTS["en"])

    parts: List[str] = []

    # System message
    parts.append(f" system\n{GENERATOR_SYSTEM_PROMPT}{hint}\n")

    # Recent conversation history (max 4 messages)
    recent = history[-4:] if history else []
    for msg in recent:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f" {role}\n{content}\n")

    # Current user turn
    parts.append(f" user\n{user_input}\n")

    # Assistant prefix with pre-closed thinking tags (model continues from here)
    parts.append(" assistant\n<think>\n\n</think>\n\n")

    prompt = "".join(parts)

    # Sanity check: prompt must end with required thinking tag suffix
    if not prompt.endswith("<think>\n\n</think>\n\n"):
        raise ValueError(
            f"Prompt does not end with required thinking tag suffix. "
            f"Last 50 chars: {prompt[-50:]!r}"
        )
    # Sanity check: prompt must start with system tag
    if not prompt.startswith(" system\n"):
        raise ValueError(
            f"Prompt does not start with system tag. First 20 chars: {prompt[:20]!r}"
        )

    return prompt


class Generator:
    """Local CPU GGUF generator for Sukoon using Q8_0 quantisation."""

    def __init__(self) -> None:
        self.llm: Llama | None = None
        self._load()

    def _load(self) -> None:
        logger.info(
            "Loading GGUF %s on CPU (n_ctx=%d, n_threads=%d, n_batch=%d)",
            GGUF_PATH,
            N_CTX,
            N_THREADS,
            N_BATCH,
        )
        self.llm = Llama(
            model_path=GGUF_PATH,
            n_gpu_layers=0,  # CPU only
            n_threads=N_THREADS,
            n_ctx=N_CTX,
            n_batch=N_BATCH,
            verbose=False,
        )
        logger.info("GGUF loaded: %s", GGUF_PATH)

    def generate(
        self,
        user_input: str,
        history: List[dict],
        language: str | None = None,
    ) -> str:
        """Generate an empathetic response for the current user turn.

        Returns post-processed text (think blocks stripped, helpline removed,
        trimmed to last complete sentence if cut off).
        """
        if self.llm is None:
            raise RuntimeError("Generator not loaded")

        if language is None:
            language = classify_language(user_input,OPENROUTER_API_KEY)
            # print(f"Language: {language}")

        prompt = build_prompt(user_input, history, language)
        logger.debug("Prompt:\n%s", prompt)

        max_tokens = _max_tokens_for(language)
        logger.info("Generating with language=%s max_tokens=%d", language, max_tokens)

        output = self.llm(
            prompt,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            repeat_penalty=REPEAT_PENALTY,
            max_tokens=max_tokens,
            stop=STOP_SEQUENCES,
            echo=False,
        )

        raw_text = output["choices"][0]["text"]
        finish_reason = output["choices"][0].get("finish_reason", "")

        # Strip think blocks
        text = _strip_think_blocks(raw_text)

        # Drop Tele MANAS / 14416 sentences (crisis router adds helpline itself)
        text = _strip_helpline(text)

        # If cut off at length limit, trim to last complete sentence
        if finish_reason == "length":
            text = _trim_to_last_sentence(text)

        return text.strip()


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)

    gen = Generator()

    user_input = input("Enter your message: ").strip().strip('"').strip("'")

    history = [
        {"role": "user", "content": "I'm feeling stressed about work."},
        {"role": "assistant", "content": "I hear you. Work stress can feel overwhelming."},
    ]

    reply = gen.generate(
        user_input=user_input,
        history=history
    )
    print("=== RAW GENERATOR OUTPUT ===")
    print(reply)
