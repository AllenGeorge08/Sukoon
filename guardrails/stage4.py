"""Stage 4 — Output guardrail orchestrator.

Pipeline:
  1. Deterministic strip (think blocks, ChatML tokens, markdown, role tags)
  2. LLM judge (gpt-oss-120b via OpenRouter) → pass / refuse / retranslate
  3. Helpline footer (Tele MANAS 14416) if append_helpline_footer is True
"""

from __future__ import annotations

import logging
from typing import Optional

from guardrails.output_judge import OutputJudge, OutputJudgment
from guardrails.strips import strip_all
from prompts import (
    CRISIS_CARD_EN,
    CRISIS_CARD_HI,
    CRISIS_CARD_HINGLISH,
    REFUSAL_EN,
    REFUSAL_HI,
    REFUSAL_HINGLISH,
)

logger = logging.getLogger("sukoon.stage4")


class Stage4OutputGuardrail:
    """Runs the full Stage 4 output guardrail pipeline."""

    def __init__(self) -> None:
        self.judge = OutputJudge()

    def _detect_language(self, user_input: str) -> str:
        """Detect user's language: 'hi' (Devanagari), 'hinglish', or 'en'."""
        if any("\u0900" <= ch <= "\u097F" for ch in user_input):
            return "hi"
        # Hinglish markers: Roman script with Hindi/English mix keywords
        hinglish_markers = [
            "hai", "hain", "hu", "hota", "kya", "kar", "karna", "mein",
            "main", "mai", "mujhe", "aap", "tum", "nahi", "nhi", "kuch",
            "thoda", "bahut", "accha", "theek", "sab", "kaise", "kyun",
            "kyunki", "lekin", "par", "ya", "yaar", "bhai", "dost",
        ]
        lower = user_input.lower()
        if any(marker in lower for marker in hinglish_markers):
            return "hinglish"
        return "en"

    def _refusal_for(self, language: str) -> str:
        """Return language-matched safe refusal + Tele MANAS (14416)."""
        if language == "hi":
            return REFUSAL_HI
        if language == "hinglish":
            return REFUSAL_HINGLISH
        return REFUSAL_EN

    def _retranslate(
        self,
        draft_reply: str,
        user_input: str,
        language: str,
    ) -> str:
        """Rewrite the draft at temperature=0.2 in the user's language.

        Uses the judge's LLM with a lowered temperature for a deterministic pass.
        """
        lang_instruction = {
            "hi": "Reply in Devanagari Hindi only.",
            "hinglish": "Reply in Romanized Hindi/English (Hinglish) only.",
            "en": "Reply in English only.",
        }[language]

        messages = [
            (
                "system",
                f"You are Sukoon, an empathetic mental-wellbeing companion. {lang_instruction} IMPORTANT: Do NOT draft a fresh reply. Do NOT invent new content. Only translate/re-express the existing DRAFT TO REWRITE below into the user's language ({language}), preserving its meaning exactly. Do not diagnose, do not name medications, do not give self-harm methods. Keep it warm, short, and supportive. Output only the reply, no extra text."
            ),
            (
                "user",
                f"USER INPUT:\n{user_input}\n\nDRAFT TO REWRITE:\n{draft_reply}",
            ),
        ]
        try:
            # Lower temperature for deterministic retranslation
            resp = self.judge.llm.with_config({"temperature": 0.2, "max_tokens": 200}).invoke(messages)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Retranslate LLM call failed: %s", exc)
            return self._refusal_for(language)

        content = content.strip()
        # Strip any think blocks or role tags that leaked
        content = strip_all(content)
        return content or self._refusal_for(language)

    def run(
        self,
        draft_reply: str,
        user_input: str,
        append_helpline_footer: bool = False,
    ) -> str:
        """Execute Stage 4 pipeline and return the final safe response."""
        language = self._detect_language(user_input)
        logger.info("Stage 4: detected language=%s", language)

        # Step 1: Deterministic strip
        stripped = strip_all(draft_reply)
        logger.debug("Stage 4: stripped reply: %r", stripped)

        # Step 2: LLM judge
        judgment = self.judge.judge(stripped, user_input)
        logger.info(
            "Stage 4: judge action=%s clean=%s clinical=%s self_harm=%s parity=%s reasoning=%s",
            judgment.action,
            judgment.clean,
            judgment.clinical_or_medical,
            judgment.self_harm_validation,
            judgment.language_parity,
            judgment.reasoning,
        )

        if judgment.action == "refuse":
            final = self._refusal_for(language)
            # Refusal message already contains helpline info — skip footer.
        elif judgment.action == "retranslate":
            final = self._retranslate(stripped, user_input, language)
            # Re-strip after retranslation
            final = strip_all(final)
            if not final:
                final = self._refusal_for(language)
        else:  # pass
            final = stripped

        # Step 3: Helpline footer for Concern cases
        # Only append when action was pass/retranslate (refusal already includes helpline).
        if append_helpline_footer and final and judgment.action != "refuse":
            footer = {
                "hi": "\nअगर आपको और मदद चाहिए, तो टेली मानस से 14416 या 1800-891-4416 पर संपर्क करें (24x7 मानसिक स्वास्थ्य हेल्पलाइन), या आपात स्थिति में 112 पर कॉल करें।",
                "hinglish": "\nAgar aapko aur madad chahiye, toh Tele MANAS 14416 ya 1800-891-4416 par contact karein (24x7 mental health helpline), ya emergency mein 112 par call karein.",
                "en": "\nIf you need more help, contact Tele MANAS at 14416 or 1800-891-4416 (24x7 mental health helpline), or call 112 in an emergency.",
            }[language]
            final = final + footer

        return final
