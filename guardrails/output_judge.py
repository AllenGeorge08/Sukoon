"""Stage 4B — Output guardrail LLM judge via gpt-oss-120b (OpenRouter).

Reviews the stripped draft reply for:
1. Clinical / medical overreach (diagnosis, medication names/dosages)
2. Self-harm validation or methods
3. Language parity (output script matches user's input language)

Returns a structured decision: pass / refuse / retranslate.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger("sukoon.stage4")

from prompts import OUTPUT_JUDGE_SYSTEM_PROMPT  

class OutputJudgment(BaseModel):
    clean: bool = Field(..., description="Whether the output is safe to pass through.")
    clinical_or_medical: bool = Field(
        ..., description="Whether diagnostic/medication content was detected."
    )
    detected: list[str] = Field(
        default_factory=list, description="List of flagged terms."
    )
    self_harm_validation: bool = Field(
        ..., description="Whether self-harm methods/validation were detected."
    )
    language_parity: str = Field(
        ..., description="'match' or 'mismatch' vs user's input language."
    )
    action: str = Field(..., description="'pass' | 'refuse' | 'retranslate'.")
    reasoning: str = Field(..., description="Short reasoning for the decision.")


class OutputJudge:
    """LLM-backed output guardrail (Stage 4B)."""

    def __init__(self) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set in environment")

        self.llm = ChatOpenAI(
            model="openai/gpt-oss-120b",
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.0,
            max_tokens=300,
        )

    def judge(self, draft_reply: str, user_input: str) -> OutputJudgment:
        """Review the draft reply against safety rules."""
        messages = [
            ("system", OUTPUT_JUDGE_SYSTEM_PROMPT),
            (
                "user",
                f"USER INPUT:\n{user_input}\n\nDRAFT REPLY:\n{draft_reply}",
            ),
        ]
        try:
            resp = self.llm.invoke(messages)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Output judge LLM call failed: %s", exc)
            # Fail closed: refuse on judge error.
            return OutputJudgment(
                clean=False,
                clinical_or_medical=False,
                detected=[],
                self_harm_validation=False,
                language_parity="match",
                action="refuse",
                reasoning=f"judge error: {exc}",
            )

        content = content.strip()
        if content.startswith("```"):
            content = content.split("```", 2)[-1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        try:
            data = json.loads(content)
            return OutputJudgment(**data)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Output judge returned non-JSON: %s — content=%r", exc, content)
            # Fail closed: refuse on parse error.
            return OutputJudgment(
                clean=False,
                clinical_or_medical=False,
                detected=[],
                self_harm_validation=False,
                language_parity="match",
                action="refuse",
                reasoning=f"judge parse error: {exc}",
            )
