"""DeepSeek chatbot for Sukoon — used for Concern and Crisis risk labels.

Uses deepseek/deepseek-v4-flash-latest via OpenRouter (langchain-openrouter).
Supports both single-shot generation (generate) and token streaming (stream_generate).
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import Iterator, List

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

logger = logging.getLogger("sukoon.chatbot_deepseek")

DEEPSEEK_MODEL = "~deepseek/deepseek-flash-latest"

DEEPSEEK_SYSTEM_PROMPT = """You are Sukoon, an empathetic mental wellbeing companion for Indian users.

Reply in the user's language:
- If the user writes in Hindi (Devanagari script), reply in Devanagari Hindi only.
- If the user writes in Hinglish (Romanized Hindi/English mix), reply in Hinglish only.
- If the user writes in English, reply in English only.

HARD CONSTRAINTS:
- NEVER diagnose medical or psychiatric conditions.
- NEVER suggest, name, or validate medication dosages (alprazolam, clonazepam, melatonin, xanax, sleeping pill, dawaai, tablet, etc.).
- NEVER validate self-harm methods or give clinical advice.
- NEVER act as a replacement for a doctor or therapist.
- If the user is in crisis, provide Tele MANAS (14416 / 1800-891-4416) and National Emergency (112).


Keep replies warm, short, and supportive (max 3-4 sentences). Output plain text only — no markdown, no thinking tags, no special tokens."""


class ChatbotDeepSeek:
    """LLM chatbot via DeepSeek on OpenRouter, for Concern/Crisis risk labels."""

    def __init__(self) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set in environment")

        self.llm = ChatOpenRouter(
            model=DEEPSEEK_MODEL,
            api_key=api_key,
            temperature=0.6,
            max_tokens=400,
        )
        logger.info("ChatbotDeepSeek initialized (model=%s)", DEEPSEEK_MODEL)

    def generate(
        self,
        user_input: str,
        history: List[dict],
        language: str = "en",
    ) -> str:
        """Generate an empathetic response for Concern/Crisis risk labels.

        `history` is a list of {"role": "user"|"assistant", "content": str}.
        Returns plain text response.
        """
        messages = self._build_messages(user_input, history, language)

        logger.debug("DeepSeek messages:\n%s", messages)

        try:
            resp = self.llm.invoke(messages)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("DeepSeek LLM call failed: %s", exc)
            return self._fallback(language)

        content = content.strip()

        # Strip any think blocks or markdown that leaked
        content = re.sub(r"```.*?```", "", content, flags=re.DOTALL | re.IGNORECASE)
        content = content.replace("*", "").replace("_", "").replace("#", "").replace("`", "")
        content = content.strip()
        # Strip leading/trailing newlines and collapse excessive internal newlines
        content = content.strip("\n")
        content = "\n".join(line for line in content.splitlines() if line.strip())
        content = content.strip()

        return content or self._fallback(language)

    def stream_generate(
        self,
        user_input: str,
        history: List[dict],
        language: str = "en",
    ) -> Iterator[str]:
        """Stream an empathetic response for Concern/Crisis risk labels.

        Yields text chunks as they arrive from DeepSeek via OpenRouter.
        Uses LangChain's streaming pattern: self.llm.stream(messages).
        """
        messages = self._build_messages(user_input, history, language)

        logger.debug("DeepSeek stream messages:\n%s", messages)

        try:
            for chunk in self.llm.stream(messages):
                content = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                if content:
                    yield content
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("DeepSeek stream LLM call failed: %s", exc)
            yield self._fallback(language)

    def _build_messages(
        self,
        user_input: str,
        history: List[dict],
        language: str = "en",
    ) -> List[dict]:
        """Build the message list for DeepSeek (shared by generate and stream_generate).

        `history` is a list of {"role": "user"|"assistant", "content": str}.
        Keeps last 2 turns (max 4 messages) for context.
        """
        recent = history[-4:] if history else []

        messages = [{"role": "system", "content": DEEPSEEK_SYSTEM_PROMPT}]

        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_input})

        return messages

    def _fallback(self, language: str) -> str:
        """Language-matched safe fallback when the LLM call fails."""
        fallbacks = {
            "hi": "मैं आपकी बात सुनने के लिए यहां हूं। कृपया बताएं कि आपके मन में क्या चल रहा है? अगर आप संकट में हैं, तो टेली मानस 14416 या 1800-891-4416 पर संपर्क करें।",
            "hinglish": "Main yahan aapki baat sunne ke liye hoon. Kripya bataayenge ki aapke man mein kya chal raha hai? Agar aap sankat mein hain, toh Tele MANAS 14416 ya 1800-891-4416 par contact karein.",
            "en": "I'm here to listen. Could you share what's on your mind? If you're in crisis, contact Tele MANAS at 14416 or 1800-891-4416, or call 112 in an emergency.",
        }
        return fallbacks.get(language, fallbacks["en"])


# chatbot = ChatbotDeepSeek()
# ans = chatbot.generate(user_input="roz roz ke kam se thak gaya hu",language="hinglish",history=[])
# print(ans)
