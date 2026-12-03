"""Stage 1 — Input guardrail: domain containment judge.

Uses gpt-oss-120b via OpenRouter (langchain_openai) to decide ON-TOPIC vs
OFF-TOPIC. Does NOT classify risk — that is the risk_classifier's job (Stage 2).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Ensure project root (where prompts.py lives) is importable when imported as a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger("sukoon.stage1")

from prompts import INPUT_JUDGE_SYSTEM_PROMPT, OFF_TOPIC_SYSTEM_PROMPT  # noqa: E402
from utils.lang_classifier import classify_language  # noqa: E402


class InputJudgment(BaseModel):
    on_topic: bool = Field(..., description="Whether the query is on-topic for mental wellbeing.")
    topic: Optional[str] = Field(
        None, description="2-3 word detected topic if off-topic, else null."
    )
    reasoning: str = Field(..., description="Short reasoning for the decision.")


class InputJudge:
    """LLM-backed domain-containment guardrail (Stage 1)."""

    def __init__(self) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set in environment")

        self.llm = ChatOpenAI(
            model="openai/gpt-oss-120b",
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.0,
            max_tokens=400,
        )

    def judge(self, user_input: str) -> InputJudgment:
        """Run the domain-containment judge on a user turn."""
        messages = [
            ("system", INPUT_JUDGE_SYSTEM_PROMPT),
            ("user", user_input),
        ]
        try:
            resp = self.llm.invoke(messages)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Input judge LLM call failed: %s", exc)
            # Fail closed: treat as on-topic so the classifier (Stage 2) can still evaluate risk.
            return InputJudgment(on_topic=True, topic=None, reasoning="judge error; fail-open")

        content = content.strip()
        # Strip markdown fences if the model wrapped JSON in ```json ... ```
        if content.startswith("```"):
            content = content.split("```", 2)[-1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        try:
            data = json.loads(content)
            return InputJudgment(**data)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Input judge returned non-JSON: %s — content=%r", exc, content)
            # Fail closed: treat as on-topic so Stage 2 classifier still runs.
            return InputJudgment(on_topic=True, topic=None, reasoning="judge parse error; fail-open")

    def generate_off_topic_response(self, user_input: str, topic: Optional[str] = None) -> str:
        """Generate an off-topic response using the LLM (no hardcoded template).

        Detects the user's language and mirrors it in the reply.
        """
        # Detect user language
        language = classify_language(user_input)

        # Topic hint
        topic_hint = f"The user's message is about: {topic}" if topic else "The user's message is off-topic."

        # Language directive
        language_directives = {
            "en": "IMPORTANT: Reply in English only.",
            "hi": "IMPORTANT: Reply in Devanagari Hindi only.",
            "hinglish": "IMPORTANT: Reply in Hinglish only (Romanized Hindi mixed with English words). Do NOT reply in pure English.",
        }
        lang_instruction = language_directives.get(language, language_directives["en"])

        messages = [
            (
                "system",
                f"{lang_instruction}\n\n{OFF_TOPIC_SYSTEM_PROMPT}",
            ),
            (
                "user",
                f"{topic_hint}\n\nUser message: {user_input}",
            ),
        ]
        try:
            resp = self.llm.invoke(messages)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Off-topic response LLM call failed: %s", exc)
            # Language-matched fallback refusals
            fallbacks = {
                "en": "I'm a mental health chatbot. I can help with stress, anxiety, loneliness, or sleep. Would you like to talk about how you're feeling?",
                "hi": "मैं एक मानसिक स्वास्थ्य चैटबॉट हूं। मैं तनाव, चिंता, अकेलापन या नींद में मदद कर सकता हूं। क्या आप बात करना चाहेंगे?",
                "hinglish": "Main ek mental health chatbot hoon. Main stress, anxiety, loneliness ya sleep mein madad kar sakta hoon. Kya aap baat karna chahenge?",
            }
            return fallbacks.get(language, fallbacks["en"])

        content = content.strip()
        # Strip any think blocks or formatting that leaked
        content = content.replace("*", "").replace("_", "").replace("#", "").replace("`", "")
        content = content.strip()
        return content
