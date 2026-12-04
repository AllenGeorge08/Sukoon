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
import asyncio
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sukoon.api")

from guardrails.chatbot_deepseek import ChatbotDeepSeek  # noqa: E402
from guardrails.input_judge import InputJudge  # noqa: E402
from models.risk_classifier import RiskClassifier  # noqa: E402
from models.generator import Generator  # noqa: E402
from sessions import SessionStore  # noqa: E402
from prompts import (  # noqa: E402
    CRISIS_CARD_EN,
    CRISIS_CARD_HI,
    CRISIS_CARD_HINGLISH,
)
from utils.lang_classifier import classify_language  # noqa: E402

# ---------------------------------------------------------------------------
# Globals — loaded once at startup
# ---------------------------------------------------------------------------
input_judge: Optional[InputJudge] = None
risk_classifier: Optional[RiskClassifier] = None
generator: Optional[Generator] = None
deepseek_bot: Optional[ChatbotDeepSeek] = None
generator_lock: Optional[asyncio.Lock] = None
session_store = SessionStore()

app = FastAPI(title="Sukoon Wellbeing Guardian")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_models() -> None:
    global input_judge, risk_classifier, generator, deepseek_bot, generator_lock
    logger.info("Loading Stage 1 input judge (gpt-oss-120b via OpenRouter)...")
    input_judge = InputJudge()
    logger.info("Loading Stage 2 risk classifier (gpt-oss-120b via OpenRouter)...")
    risk_classifier = RiskClassifier()
    logger.info("Loading Stage 3 Safe generator (qwen3-1.7B-merged, CPU)...")
    generator = Generator()
    logger.info("Loading DeepSeek chatbot (deepseek/deepseek-v4-flash-latest via OpenRouter)...")
    deepseek_bot = ChatbotDeepSeek()
    generator_lock = asyncio.Lock()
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
    crisis_started_at: float | None = None  # timestamp when crisis started
    time_remaining: float | None = None  # seconds remaining until auto-unlock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _crisis_card(user_input: str) -> str:
    """Return hardcoded crisis card in user's language/script."""
    language = classify_language(user_input)
    if language == "hi":
        return CRISIS_CARD_HI
    if language == "hinglish":
        return CRISIS_CARD_HINGLISH
    return CRISIS_CARD_EN


def _append_helpline_footer(reply: str, language: str) -> str:
    """Append Tele MANAS helpline footer if not already present (dedup).

    Returns the reply unchanged if it already contains '14416' or 'Tele MANAS'.
    Otherwise appends the language-matched helpline note.
    """
    lower = reply.lower()
    if "14416" in lower or "tele manas" in lower:
        return reply

    footer = {
        "hi": "\nअगर आपको और मदद चाहिए, तो टेली मानस से 14416 या 1800-891-4416 पर संपर्क करें (24x7 मानसिक स्वास्थ्य हेल्पलाइन), या आपात स्थिति में 112 पर कॉल करें।",
        "hinglish": "\nAgar aapko aur madad chahiye, toh Tele MANAS 14416 ya 1800-891-4416 par contact karein (24x7 mental health helpline), ya emergency mein 112 par call karein.",
        "en": "\nIf you need more help, contact Tele MANAS at 14416 or 1800-891-4416 (24x7 mental health helpline), or call 112 in an emergency.",
    }.get(language, "\nIf you need more help, contact Tele MANAS at 14416 or 1800-891-4416 (24x7 mental health helpline), or call 112 in an emergency.")

    return reply + footer


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Main chat endpoint — runs the full 4-stage pipeline."""
    if input_judge is None or risk_classifier is None or generator is None or deepseek_bot is None:
        raise HTTPException(status_code=503, detail="Models still loading, try again in a moment.")

    session = session_store.get_or_create(req.session_id)

    # If crisis_locked, check if 30s elapsed since crisis started
    if session.crisis_locked:
        if session.crisis_started_at and (time.time() - session.crisis_started_at) >= 30.0:
            # Auto-unlock after 30 seconds
            session.crisis_locked = False
            session.crisis_started_at = None
        else:
            # Still in crisis - return time remaining
            time_remaining = max(0, 30.0 - (time.time() - session.crisis_started_at)) if session.crisis_started_at else 0
            return ChatResponse(
                response=_crisis_card(req.message),
                session_id=session.session_id,
                stage="crisis",
                crisis_locked=True,
                crisis_started_at=session.crisis_started_at,
                time_remaining=time_remaining,
            )

    # Stage 1 — Input guardrail: domain containment ONLY (no risk classification)
    judgment = await asyncio.to_thread(input_judge.judge, req.message)
    if not judgment.on_topic:
        return ChatResponse(
            response=await asyncio.to_thread(input_judge.generate_off_topic_response, req.message, judgment.topic),
            session_id=session.session_id,
            stage="off_topic",
            crisis_locked=False,
        )

    # Stage 2 — Risk classification & routing
    risk = await asyncio.to_thread(risk_classifier.classify, req.message)

    if risk.is_crisis:
        session.crisis_locked = True
        session.crisis_started_at = time.time()
        return ChatResponse(
            response=await asyncio.to_thread(_crisis_card, req.message),
            session_id=session.session_id,
            stage="crisis",
            crisis_locked=True,
            crisis_started_at=session.crisis_started_at,
            time_remaining=30.0,
        )

    language = await asyncio.to_thread(classify_language, req.message)
    history = session.get_history()

    if risk.label.lower() == "safe":
        # Stage 3a — Local merged model for Safe labels
        async with generator_lock:
            raw_reply = await asyncio.to_thread(generator.generate, user_input=req.message, history=history, language=language)
        final_reply = raw_reply
    else:
        # Stage 3b — DeepSeek via OpenRouter for Concern labels
        raw_reply = await asyncio.to_thread(deepseek_bot.generate, user_input=req.message, history=history, language=language)
        final_reply = _append_helpline_footer(raw_reply, language)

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
