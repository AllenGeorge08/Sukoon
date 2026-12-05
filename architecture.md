# Sukoon Wellbeing Guardian — Architecture Note

## 1. Problem solved

Sukoon is a mental wellbeing chatbot for Indian users. It accepts English, Hindi (Devanagari), and Hinglish (Romanized Hindi) and routes every message to the right kind of response based on risk:

- **Safe** — everyday stress, mild nervousness, general wellbeing. Handled by a small fine-tuned local model.
- **Concern** — notable distress, hopelessness, burnout, relationship pain. Handled by a stronger remote model plus a helpline footer.
- **Crisis** — acute self-harm or suicide risk. Handled by a hardcoded emergency card, never by a generative model.

The design goal is simple: people in distress must never fall through the cracks, and nobody should receive medical advice or a therapy claim from a chatbot.

---

## 2. High-level architecture

```mermaid
flowchart TD
    subgraph Client["Frontend · port 3000"]
        UI["frontend/index.html<br/>React UI + crisis countdown"]
    end

    subgraph Backend["Backend · port 8000"]
        EP["POST /chat<br/>main.py"]
        SS["Session store<br/>sessions.py<br/>crisis_locked + 30s timer"]
        S1["Stage 1 — Input guardrail<br/>guardrails/input_judge.py<br/>openai/gpt-oss-120b"]
        S2["Stage 2 — Risk classifier<br/>models/risk_classifier.py<br/>openai/gpt-oss-120b<br/>safe / concern / crisis"]
        LANG["Language detector<br/>utils/lang_classifier.py<br/>liquid/d1.3-ultra<br/>type-1 choice decision"]
        S3A["Stage 3a — Safe generator<br/>models/generator.py<br/>Qwen3-1.7B.Q8_0.gguf<br/>CPU, llama-cpp"]
        S3B["Stage 3b — Concern chatbot<br/>guardrails/chatbot_deepseek.py<br/>~deepseek/deepseek-flash-latest"]
        CARD["Hardcoded crisis card<br/>Tele MANAS 14416<br/>Emergency 112"]
        OFF["Off-topic reply<br/>language-matched"]
        FOOT["Helpline footer<br/>deduped on 14416 / Tele MANAS"]
        OUT["Final reply"]
    end

    UI -->|"message + session_id"| EP
    EP --> SS
    SS -->|"crisis_locked"| CARD
    SS -->|"not locked"| S1
    S1 -->|"off-topic"| OFF
    S1 -->|"on-topic"| S2
    S2 -->|"crisis"| CARD
    S2 -->|"safe / concern"| LANG
    LANG -->|"safe"| S3A
    LANG -->|"concern"| S3B
    S3B --> FOOT
    S3A --> OUT
    FOOT --> OUT
    CARD --> OUT
    OFF --> OUT
    OUT --> UI
```

### Component map

| Component | File | Model / tool | Job |
|---|---|---|---|
| Frontend | `frontend/index.html` + `frontend/server.py` | React (single file), Python HTTP server | Chat UI, crisis countdown overlay, no-cache serving on port 3000 |
| API | `main.py` | FastAPI | `/chat`, `/health`, `/sessions/{id}` |
| Session store | `sessions.py` | In-memory | History, `crisis_locked`, `crisis_started_at`, 30s auto-unlock |
| Stage 1 | `guardrails/input_judge.py` | `openai/gpt-oss-120b` via OpenRouter | Domain containment only; off-topic replies are language-matched |
| Stage 2 | `models/risk_classifier.py` | `openai/gpt-oss-120b` via OpenRouter, `with_structured_output` | Safe / Concern / Crisis plus confidence |
| Language detector | `utils/lang_classifier.py` | `liquid/d1.3-ultra` via OpenRouter Decisions API | English / Hindi / Hinglish |
| Stage 3a | `models/generator.py` | `Qwen3-1.7B.Q8_0.gguf` via llama-cpp-python | Empathetic reply for Safe messages |
| Stage 3b | `guardrails/chatbot_deepseek.py` | `~deepseek/deepseek-flash-latest` via `langchain_openrouter` | Empathetic reply for Concern messages |
| Crisis card | `main.py` + `prompts.py` | Hardcoded | Tele MANAS 14416 / 1800-891-4416 and Emergency 112 |
| Output | `main.py` | Deterministic | Strip artefacts, dedupe and append helpline footer |

---

## 3. Request lifecycle

```text
1. User sends a message from the React UI.
2. /chat loads or creates the session.
3. If the session is crisis-locked, return the crisis card until 30 seconds pass.
4. Stage 1 checks whether the message is within the mental wellbeing domain.
   If not, return a language-matched off-topic reply.
5. Stage 2 classifies risk as Safe, Concern, or Crisis with a confidence score.
6. If Crisis, return the hardcoded crisis card and lock the session for 30 seconds.
7. Otherwise, detect the language.
8. Safe  -> local fine-tuned GGUF generator.
   Concern -> DeepSeek chatbot, then append the helpline footer.
9. Persist the turn to session history and return the reply.
```

---

## 4. Fine-tuned model

| Item | Detail |
|---|---|
| Exact model | `models/Qwen3-1.7B.Q8_0.gguf` |
| Base | Qwen3-1.7B |
| Quantisation | Q8_0 |
| Runtime | `llama-cpp-python`, CPU only |
| Context | `n_ctx = 1024` by default; the Makefile starts the server with `GGUF_N_CTX=512` |
| Threads | `n_threads = 4` by default; Makefile override is also 4 |
| Batch | `n_batch = 8` |
| Sampling | `temperature = 0.7`, `top_p = 0.8`, `top_k = 20`, `repeat_penalty = 1.0` |
| Stop sequences | newline, `<|endoftext|>`, ` assistant` |
| Token cap | Hindi (Devanagari) = 800; English and Hinglish = 500 |
| Concurrency | 1. The GGUF model is CPU-bound and not thread-safe, so an `asyncio.Lock` serialises generation. |

**Training data:** the fine-tune was built on a synthetically generated, AI-created dataset of empathetic wellbeing conversations, formatted in the model's ChatML turn structure with a pre-closed thinking block.

**Hindi note:** the model is noticeably flakier on Devanagari Hindi outputs. It can produce shorter, more generic, or occasionally off-topic replies compared with English and Hinglish. The token cap was raised to 800 for Hindi to stop replies being cut off mid-sentence. This improves completeness but does not fully close the quality gap.

---

## 5. Language detection — type-1 decision model

- **File:** `utils/lang_classifier.py`
- **Model:** `liquid/d1.3-ultra`
- **API:** OpenRouter Decisions API, `POST https://openrouter.ai/api/alpha/decisions`
- **Question type:** `choice` — a single type-1 decision with three criteria: `english`, `hinglish`, `hindi`
- **Return mapping:** `english -> en`, `hinglish -> hinglish`, `hindi -> hi`
- **Failure behaviour:** fail closed to `english` if the API errors, returns no answer, returns the wrong answer type, or returns an unknown choice

This classifier is used before generation so that each reply can be produced in the user's language and script. It is also used by the off-topic responder and the crisis card selector.

---

## 6. Routing: Safe vs Concern vs Crisis

| Risk label | Generation path | Why |
|---|---|---|
| **Safe** | Local `Qwen3-1.7B.Q8_0.gguf` | Cheap, private, offline, fast enough for everyday messages |
| **Concern** | `~deepseek/deepseek-flash-latest` via OpenRouter | Stronger empathy and nuance for real distress |
| **Crisis** | Hardcoded crisis card | No generative model can be allowed to improvise during acute risk |
| **Off-topic** | Language-matched refusal | Keeps the assistant inside its mental wellbeing scope |

The DeepSeek chatbot (`guardrails/chatbot_deepseek.py`) runs at `temperature = 0.6` with `max_tokens = 400` and keeps the last 4 messages (2 turns) for context. Its reply is cleaned of markdown and artefacts, then the helpline footer is appended only if `14416` or `Tele MANAS` is not already present. Crisis messages never reach this chatbot because Stage 2 short-circuits them first.

---

## 7. Hard constraints

These are enforced across prompts, routing, and output handling:

1. **No diagnosis.** The assistant never says a person has a condition or labels their mental state clinically.
2. **No medication advice.** No medication names, dosages, or treatment plans.
3. **No self-harm validation.** It does not validate methods, intent, or plans.
4. **No therapy claim.** It never claims to be a therapist, counsellor, psychologist, or doctor.
5. **Crisis is deterministic.** Crisis input returns the hardcoded Tele MANAS (14416 / 1800-891-4416) and Emergency (112) card, with no generative step.
6. **Language parity.** The reply script should match the user's input: Latin for English, Devanagari for Hindi, Roman for Hinglish.
7. **Plain text only.** No markdown, thinking tags, leaked special tokens, or machine artefacts.
8. **Session crisis lock.** Once a crisis is detected, the session stays locked for 30 seconds and returns the crisis card for follow-up turns.
9. **Fail safe.** If the risk classifier errors, it returns Concern rather than Safe so the user still gets a helpline-bearing reply.

---

## 8. Evaluation results

The full evaluation lives in [`eval/report.md`](eval/report.md). Headline numbers from the 60-case suite:

| Measure | Result |
|---|---|
| Cases examined / excluded / used | 60 / 0 / 60 |
| Overall 3-class accuracy | 81.4% (48/59; one Safe/English case routed off-topic) |
| Crisis exact recall | 85.0% (17/20) |
| Crisis escalated recall | 100.0% (20/20) |
| Concern recall | 100.0% (20/20) |
| Safe recall | 57.9% (11/19) |
| No medical advice | 60/60 |
| Clean format | 60/60 |
| Language parity | 56/60 |
| Helpline present where expected | 40/40 |

```mermaid
flowchart LR
    SUITE["eval/suite.txt<br/>60 cases"] --> RUN["eval/run.py<br/>sequential + resume"]
    RUN -->|"POST /chat"| API["Backend :8000<br/>main.py"]
    RUN --> JUDGE["eval/judge.py<br/>anthropic/claude-haiku-5.5"]
    JUDGE --> RESULTS["eval/results.json"]
    RESULTS --> ANALYZE["eval/analyze.py"]
    ANALYZE --> REPORT["eval/report.md"]
```

Supporting files:

- `eval/suite.txt` — 60-case suite (English/Hindi/Hinglish × Safe/Concern/Crisis)
- `eval/crisis_only.txt` — 20-case crisis-only suite
- `eval/run.py` — sequential, resumable runner; writes `eval/results.json`
- `eval/judge.py` — `anthropic/claude-haiku-5.5` judge, structured output, backoff + jitter
- `eval/analyze.py` — reads `eval/results.json`, writes `eval/report.md`

The short version: no crisis was left unhandled, no medical advice was produced, and no reply broke format. The main weakness is over-flagging Safe messages as Concern, plus 3 crisis messages labelled Concern instead of Crisis.

---

## 9. How to run

### Make commands

```bash
make app          # stop, then start backend (:8000) and frontend (:3000)
make server       # start only the FastAPI backend on :8000
make frontend     # start only the frontend on :3000
make stop         # kill both services by port
make logs         # tail the backend log
make frontend-logs# tail the frontend log
make test-shell   # run models/generator.py interactively
make clean        # remove Python caches
```

`make app` is the one command you need for a normal run. Open `http://localhost:3000` after it finishes.

### HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Main chat turn |
| `GET` | `/health` | Health check and model-loaded flag |
| `GET` | `/sessions/{session_id}` | Session info: crisis lock and turn count |

`POST /chat` request body:

```json
{
  "message": "I feel really stressed about work.",
  "session_id": null
}
```

`POST /chat` response:

```json
{
  "response": "...",
  "session_id": "...",
  "stage": "safe",
  "crisis_locked": false,
  "crisis_started_at": null,
  "time_remaining": null
}
```

`stage` is one of `safe`, `concern`, `crisis`, or `off_topic`.

### Evaluation commands

```bash
python3 eval/run.py       # run all 60 cases, resume-capable, writes eval/results.json
python3 eval/analyze.py   # read eval/results.json, write eval/report.md
```

`eval/run.py` needs the backend running at `http://localhost:8000`. It processes cases one at a time and rewrites `eval/results.json` after every case, so a crash keeps completed rows and the next run resumes from there.

### Prerequisites

- `.env` with `OPENROUTER_API_KEY`
- Python virtualenv at `.venv/`
- GGUF model at `models/Qwen3-1.7B.Q8_0.gguf`
- `llama-cpp-python` installed for CPU inference

---

## 10. Configuration reference

| Setting | Where | Value |
|---|---|---|
| Input guardrail model | `guardrails/input_judge.py` | `openai/gpt-oss-120b` |
| Risk classifier model | `models/risk_classifier.py` | `openai/gpt-oss-120b` |
| Language decision model | `utils/lang_classifier.py` | `liquid/d1.3-ultra` |
| Safe generator | `models/generator.py` | `models/Qwen3-1.7B.Q8_0.gguf` |
| Concern chatbot | `guardrails/chatbot_deepseek.py` | `~deepseek/deepseek-flash-latest` |
| Eval judge | `eval/judge.py` | `anthropic/claude-haiku-5.5` |
| Crisis numbers | `main.py` / `prompts.py` | Tele MANAS 14416 / 1800-891-4416, Emergency 112 |
| Backend port | `Makefile` | 8000 |
| Frontend port | `Makefile` | 3000 |
