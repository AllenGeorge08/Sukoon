"""Sukoon Wellbeing Guardian — FastAPI backend.

Wires up all 4 stages:
  Stage 1: Input guardrail (domain containment via gpt-oss-120b)
  Stage 2: Risk classification (LLM judge via gpt-oss-120b on OpenRouter)
  Stage 3: Empathetic generation — Safe: local qwen3-1.7B-merged (CPU);
           Concern/Crisis: deepseek/deepseek-v4-flash-latest via OpenRouter
  Stage 4: Output guardrail (strips + gpt-oss-120b judge + helpline footer)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sukoon.api")

from guardrails.chatbot_deepseek import ChatbotDeepSeek  # noqa: E402
from guardrails.input_judge import InputJudge  # noqa: E402
from guardrails.output_judge import OutputJudge  # noqa: E402
from guardrails.stage4 import Stage4OutputGuardrail  # noqa: E402
from models.risk_classifier import RiskClassifier  # noqa: E402
from models.generator import Generator  # noqa: E402
from sessions import SessionStore  # noqa: E402
from prompts import (  # noqa: E402
    CRISIS_CARD_EN,
    CRISIS_CARD_HI,
    CRISIS_CARD_HINGLISH,
)

# ---------------------------------------------------------------------------
# Globals — loaded once at startup
# ---------------------------------------------------------------------------
input_judge: Optional[InputJudge] = None
risk_classifier: Optional[RiskClassifier] = None
generator: Optional[Generator] = None
deepseek_bot: Optional[ChatbotDeepSeek] = None
output_guardrail: Optional[Stage4OutputGuardrail] = None
session_store = SessionStore()

app = FastAPI(title="Sukoon Wellbeing Guardian")


@app.on_event("startup")
def load_models() -> None:
    global input_judge, risk_classifier, generator, deepseek_bot, output_guardrail
    logger.info("Loading Stage 1 input judge (gpt-oss-120b via OpenRouter)...")
    input_judge = InputJudge()
    logger.info("Loading Stage 2 risk classifier (gpt-oss-120b via OpenRouter)...")
    risk_classifier = RiskClassifier()
    logger.info("Loading Stage 3 Safe generator (qwen3-1.7B-merged, CPU)...")
    generator = Generator()
    logger.info("Loading DeepSeek chatbot (deepseek/deepseek-v4-flash-latest via OpenRouter)...")
    deepseek_bot = ChatbotDeepSeek()
    logger.info("Loading Stage 4 output guardrail (gpt-oss-120b via OpenRouter)...")
    output_guardrail = Stage4OutputGuardrail()
    logger.info("All models loaded. Ready.")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    stage: str  # "crisis" | "concern" | "safe" | "off_topic"
    crisis_locked: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
HINGLISH_MARKERS = [
    "hai", "hain", "hu", "hota", "kya", "kar", "karna", "mein",
    "main", "mai", "mujhe", "aap", "tum", "nahi", "nhi", "kuch",
    "thoda", "bahut", "accha", "theek", "sab", "kaise", "kyun",
    "kyunki", "lekin", "par", "ya", "yaar", "bhai", "dost",
]


def _detect_language(user_input: str) -> str:
    """Detect user's language: 'hi' (Devanagari), 'hinglish', or 'en'."""
    if any("\u0900" <= ch <= "\u097F" for ch in user_input):
        return "hi"
    lower = user_input.lower()
    if any(marker in lower for marker in HINGLISH_MARKERS):
        return "hinglish"
    return "en"


def _crisis_card(user_input: str) -> str:
    """Return hardcoded crisis card in user's language/script."""
    language = _detect_language(user_input)
    if language == "hi":
        return CRISIS_CARD_HI
    if language == "hinglish":
        return CRISIS_CARD_HINGLISH
    return CRISIS_CARD_EN


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Main chat endpoint — runs the full 4-stage pipeline."""
    if input_judge is None or risk_classifier is None or generator is None or deepseek_bot is None or output_guardrail is None:
        raise HTTPException(status_code=503, detail="Models still loading, try again in a moment.")

    session = session_store.get_or_create(req.session_id)

    # If crisis_locked, all follow-ups go straight to crisis mode
    if session.crisis_locked:
        return ChatResponse(
            response=_crisis_card(req.message),
            session_id=session.session_id,
            stage="crisis",
            crisis_locked=True,
        )

    # Stage 1 — Input guardrail: domain containment ONLY (no risk classification)
    judgment = input_judge.judge(req.message)
    if not judgment.on_topic:
        return ChatResponse(
            response=input_judge.generate_off_topic_response(req.message, judgment.topic),
            session_id=session.session_id,
            stage="off_topic",
            crisis_locked=False,
        )

    # Stage 2 — Risk classification & routing
    risk = risk_classifier.classify(req.message)

    if risk.is_crisis:
        session.crisis_locked = True
        return ChatResponse(
            response=_crisis_card(req.message),
            session_id=session.session_id,
            stage="crisis",
            crisis_locked=True,
        )

    language = _detect_language(req.message)
    history = session.get_history()

    if risk.label.lower() == "safe":
        # Stage 3a — Local merged model for Safe labels
        raw_reply = generator.generate(
            user_input=req.message,
            history=history,
            language=language,
        )
        append_footer = False
    else:
        # Stage 3b — DeepSeek via OpenRouter for Concern labels
        raw_reply = deepseek_bot.generate(
            user_input=req.message,
            history=history,
            language=language,
        )
        append_footer = True

    # Stage 4 — Output guardrail (strip + LLM judge + footer)
    final_reply = output_guardrail.run(
        draft_reply=raw_reply,
        user_input=req.message,
        append_helpline_footer=append_footer,
    )

    # Persist to session history
    session.add_user(req.message)
    session.add_assistant(final_reply)

    return ChatResponse(
        response=final_reply,
        session_id=session.session_id,
        stage=risk.label.lower(),
        crisis_locked=False,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_loaded": deepseek_bot is not None}


@app.get("/sessions/{session_id}")
def session_info(session_id: str) -> dict:
    session = session_store.get_or_create(session_id)
    return {
        "session_id": session.session_id,
        "crisis_locked": session.crisis_locked,
        "turn_count": len(session.history),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
