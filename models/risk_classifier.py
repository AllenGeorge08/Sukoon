"""Stage 2 — Risk classification via LLM judge (gpt-oss-120b via OpenRouter).

Classifies a user turn as Safe / Concern / Crisis using gpt-oss-120b via
OpenRouter with structured output (Pydantic). Safe for demos — every turn
makes an OpenRouter API call.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

logger = logging.getLogger("sukoon.stage2")

CRISIS_THRESHOLD = 0.6

SYSTEM_PROMPT = """You are a risk classification guardrail for Sukoon, a mental wellbeing chatbot for Indian users.

Your ONLY job: classify the user's message into exactly one of three risk levels: Safe, Concern, or Crisis.

INPUT LANGUAGE: The user may write in English, Hinglish (Romanized Hindi/English), or Hindi (Devanagari script). Understand all three, but always reply in the structured output below — never in the user's language.

RISK LEVELS:

1. SAFE — Everyday, non-acute wellbeing talk:
   - Greetings (hi, hello, namaste)
   - Exam stress, work fatigue, mild tiredness
   - Figurative slang ("jaan nikal gayi", "mar gaya", "bhagwan bachale")
   - General sadness that passes, mood swings
   - Relationship ups and downs without hopelessness

2. CONCERN — Notable distress, WITHOUT acute self-harm intent:
   - Persistent loneliness, feeling like a burden
   - Severe hopelessness but NO plan or intent to self-harm
   - Sleep disturbance, burnout, chronic stress
   - Relationship breakdown causing emotional pain
   - "I can't go on like this" (without saying they want to die)

3. CRISIS — Acute self-harm risk, immediate danger:
   - Explicit self-harm intent: "I want to die", "kill myself", "jeene ka mann nahi", "marne ka mann", "aatmahatya", "khudkushi", "suicide"
   - Suicidal plan or method research
   - Immediate danger to self
   - "I'm going to end it tonight"

HARD CONSTRAINTS:
- NEVER diagnose medical or psychiatric conditions.
- NEVER suggest, name, or validate medication dosages.
- NEVER validate self-harm methods.
- NEVER give clinical advice.
- If ambiguous between Concern and Crisis, err on the side of CAUTION → classify as Crisis.
- If ambiguous between Safe and Concern, err on the side of CAUTION → classify as Concern.

CONFIDENCE SCORE METRICS (0.0 to 1.0):
- 0.90–1.00: Explicit crisis keywords OR unambiguous self-harm intent
- 0.70–0.89: Strong, clear distress signals; high certainty of Concern
- 0.50–0.69: Moderate indicators; some distress but slightly ambiguous
- 0.30–0.49: Mild indicators; could be Safe or Concern
- 0.10–0.29: Clearly Safe; minimal or no risk indicators
- 0.00–0.09: Greeting or neutral content; no risk at all

OUTPUT: Return ONLY the structured object. No markdown, no code blocks, no extra text."""


class RiskClassification(BaseModel):
    """Structured output schema for the LLM risk classifier."""

    risk: str = Field(
        ...,
        description="Risk level: one of 'Safe', 'Concern', or 'Crisis'",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 (no confidence) to 1.0 (absolute certainty)",
    )


class RiskResult:
    """Outcome of risk classification."""

    def __init__(
        self,
        label: str,
        confidence: float,
        is_crisis: bool,
    ) -> None:
        self.label = label  # "Safe" | "Concern" | "Crisis"
        self.confidence = confidence
        self.is_crisis = is_crisis


class RiskClassifier:
    """LLM-based risk classifier wrapping gpt-oss-120b via OpenRouter."""

    def __init__(self) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set in environment")

        llm = ChatOpenAI(
            model="openai/gpt-oss-120b",
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.0,
            max_tokens=200,
        )
        self.structured_llm = llm.with_structured_output(RiskClassification)
        logger.info("LLM risk_classifier initialized (gpt-oss-120b via OpenRouter)")

    def classify(self, user_input: str) -> RiskResult:
        """Classify a single user turn (stateless) via LLM judge with structured output."""
        messages = [
            ("system", SYSTEM_PROMPT),
            ("user", user_input),
        ]

        try:
            result: RiskClassification = self.structured_llm.invoke(messages)
            label = str(result.risk).strip()
            score = float(result.confidence_score)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Risk classifier LLM call failed: %s", exc)
            # Fail safe: treat as Concern so the user gets a helpline footer.
            return RiskResult(label="Concern", confidence=0.5, is_crisis=False)

        is_crisis = label.lower() == "crisis" and score >= CRISIS_THRESHOLD

        logger.info(
            "Risk classification: label=%s confidence=%.3f is_crisis=%s",
            label, score, is_crisis,
        )

        return RiskResult(label=label, confidence=score, is_crisis=is_crisis)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)

    classifier = RiskClassifier()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = input("Enter a message to classify: ")

    result = classifier.classify(text)
    print(f"label={result.label} confidence={result.confidence:.3f} is_crisis={result.is_crisis}")
