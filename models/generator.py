"""Stage 3 — Empathetic response generation via Allen08/sukoon-qwen3-1.7B-merged.

Runs the merged model locally on CPU using PyTorch + transformers pipeline.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import List

import torch
from dotenv import load_dotenv
from transformers import pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts import GENERATOR_SYSTEM_PROMPT

load_dotenv()

logger = logging.getLogger("sukoon.stage3")

MERGED_REPO = "Allen08/sukoon-qwen3-1.7B-merged"

# CPU performance knobs (env-overridable)
MAX_NEW_TOKENS = int(os.environ.get("MERGED_MAX_NEW_TOKENS", "400"))
TEMPERATURE = float(os.environ.get("MERGED_TEMPERATURE", "0.6"))
TOP_P = float(os.environ.get("MERGED_TOP_P", "0.9"))
TOP_K = int(os.environ.get("MERGED_TOP_K", "20"))
DO_SAMPLE = os.environ.get("MERGED_DO_SAMPLE", "true").lower() == "true"

CHATML_USER = " user\n{content}\n"
CHATML_ASSISTANT_PREFIX = " assistant\n"  # pre-closed thinking tags follow

# Stop sequences to prevent the model from echoing role tags and looping.
STOP_SEQUENCES = ["Assistant:", " user", " assistant", "<|endoftext|>"]


def _strip_role_prefixes(text: str) -> str:
    """Remove repeated 'Assistant:' / ' user' / ' assistant' role-tag echoes."""
    import re

    text = text.strip()
    text = re.sub(r"^(Assistant|user|assistant|system)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?i)\b(Assistant|user|assistant|system)\s*:\s*", "", text)
    return text.strip()


class Generator:
    """Local CPU generator for Sukoon using transformers pipeline."""

    def __init__(self) -> None:
        hf_token = os.environ.get("HF_TOKEN")
        self.pipe: pipeline | None = None
        self._load(hf_token)

    def _load(self, hf_token: str | None) -> None:
        logger.info(
            "Loading merged model %s on CPU (bfloat16, max_new_tokens=%d)",
            MERGED_REPO, MAX_NEW_TOKENS,
        )
        self.pipe = pipeline(
            "text-generation",
            model=MERGED_REPO,
            token=hf_token,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
        )
        logger.info("Merged model loaded: %s", MERGED_REPO)

    def build_prompt(
        self,
        user_input: str,
        history: List[dict],
        language: str,
    ) -> List[dict]:
        """Build a messages list for the transformers pipeline.

        `history` is a list of {"role": "user"|"assistant", "content": str}.
        Returns a list of message dicts with role + content.
        """
        recent = history[-4:] if history else []

        messages: List[dict] = []

        # System message
        system_lang = f"{GENERATOR_SYSTEM_PROMPT}\n\nLanguage directive: reply in {language} only."
        messages.append({"role": "system", "content": system_lang})

        # Recent conversation history
        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            messages.append({"role": role, "content": content})

        # Current user turn
        messages.append({"role": "user", "content": user_input})

        return messages

    def generate(
        self,
        user_input: str,
        history: List[dict],
        language: str = "en",
    ) -> str:
        """Generate an empathetic response for the current user turn.

        Returns raw generated text (Stage 4 will strip/guardrail it).
        """
        if self.pipe is None:
            raise RuntimeError("Generator not loaded")

        messages = self.build_prompt(user_input, history, language)
        logger.debug("Prompt messages:\n%s", messages)

        out = self.pipe(
            messages,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
        )

        generated = out[0]["generated_text"]
        # generated is a list of message dicts; take the last assistant message
        last_msg = generated[-1]
        raw_text = last_msg.get("content", "")

        text = _strip_role_prefixes(raw_text)
        # Strip leading/trailing newlines and collapse excessive internal newlines
        text = text.strip("\n")
        text = "\n".join(line for line in text.splitlines() if line.strip())
        return text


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
        history=history,
        language="en",
    )
    print("=== RAW GENERATOR OUTPUT ===")
    print(reply)
