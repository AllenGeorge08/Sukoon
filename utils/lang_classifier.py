"""Language classifier using OpenRouter Decisions API (liquid/d1.3-ultra).

Classifies user input into one of three languages: english, hinglish, or hindi.
Uses the OpenRouter Decisions API (POST /api/alpha/decisions) with a choice
question type for deterministic language detection.
"""

from __future__ import annotations

import os
import logging
from typing import Literal

from dotenv import load_dotenv
import requests

load_dotenv()

logger = logging.getLogger("sukoon.lang_classifier")

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DECISIONS_MODEL = "liquid/d1.3-ultra"


class LanguageClassification:
    """Result of language classification."""

    def __init__(self, language: Literal["english", "hinglish", "hindi"], confidence: float) -> None:
        self.language = language
        self.confidence = confidence

    def __repr__(self) -> str:
        return f"LanguageClassification(language={self.language!r}, confidence={self.confidence})"


def classify_language(text: str) -> Literal["english", "hinglish", "hindi"]:
    """Classify the language of the given text using OpenRouter Decisions API.

    Returns one of: "english", "hinglish", "hindi".
    Falls back to "en" (english) if the API call fails or returns an unexpected
    answer type (fail closed).
    """
    if not text or not text.strip():
        return "english"

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY not set; defaulting to english")
        return "english"

    payload = {
        "model": DECISIONS_MODEL,
        "state": text,
        "questions": {
            "language": {
                "type": "choice",
                "instructions": "Classify the user's input language into exactly one of: english, hinglish, or hindi.",
                "criteria": {
                    "english": "Language is English (Latin script, English words).",
                    "hinglish": "Language is Hindi written in Roman/Latin script (Hinglish).",
                    "hindi": "Language is Hindi written in Devanagari script.",
                },
            }
        },
    }

    try:
        response = requests.post(
            DECISIONS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
    except Exception as exc:
        logger.exception("Decisions API call failed: %s", exc)
        return "english"

    try:
        data = response.json()
    except Exception as exc:
        logger.exception("Failed to parse Decisions API response: %s", exc)
        return "english"

    answers = data.get("answers", {})
    lang_answer = answers.get("language")

    if not lang_answer:
        logger.warning("No 'language' answer in Decisions response; defaulting to english")
        return "english"

    if lang_answer.get("type") != "choice":
        logger.warning("Language answer type is %r, not 'choice'; defaulting to english", lang_answer.get("type"))
        return "english"

    choice = lang_answer.get("choice")
    if choice not in ("english", "hinglish", "hindi"):
        logger.warning("Unexpected language choice %r; defaulting to english", choice)
        return "english"

    # Map to internal codes
    mapping = {"english": "en", "hinglish": "hinglish", "hindi": "hi"}
    return mapping[choice]
