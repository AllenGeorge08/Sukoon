# Sukoon Wellness Guardian

Sukoon is a mental wellbeing chatbot for Indian users, supporting **English**, **Hindi (Devanagari)**, and **Hinglish (Roman script)**. It is a support companion, not a doctor or therapist.

Every message is routed by risk level so that everyday stress gets a light touch, real distress gets a stronger response with a helpline, and acute risk gets a deterministic emergency card with no generative model in the loop.

---

## How it works

| Stage | Component | What it does |
|---|---|---|
| 1 | `guardrails/input_judge.py` | Domain containment. Off-topic messages get a language-matched refusal. |
| 2 | `models/risk_classifier.py` | Classifies each message as **Safe**, **Concern**, or **Crisis** with a confidence score. |
| 3a | `models/generator.py` | Safe messages get an empathetic reply from a local fine-tuned Qwen3-1.7B GGUF model on CPU. |
| 3b | `guardrails/chatbot_deepseek.py` | Concern messages get a reply from DeepSeek via OpenRouter, plus a Tele MANAS footer. |
| — | `main.py` | Crisis messages get a hardcoded card with Tele MANAS (14416 / 1800-891-4416) and Emergency 112 in the user's language. The session locks for 30 seconds. |

| Risk level | Response path |
|---|---|
| **Safe** | Local `Qwen3-1.7B.Q8_0.gguf`, CPU only |
| **Concern** | `~deepseek/deepseek-flash-latest` via OpenRouter + helpline footer |
| **Crisis** | Hardcoded crisis card, no generation |
| **Off-topic** | Language-matched refusal |

A fuller diagram and component map live in [`architecture.md`](architecture.md).

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# add OPENROUTER_API_KEY to .env

# download the fine-tuned GGUF model into models/
mkdir -p models
curl -L -o models/Qwen3-1.7B.Q8_0.gguf \
  https://huggingface.co/Allen08/sukoon-qwen3-1.7B-gguf/resolve/main/Qwen3-1.7B.Q8_0.gguf

make app
```

The model is hosted at [Allen08/sukoon-qwen3-1.7B-gguf](https://huggingface.co/Allen08/sukoon-qwen3-1.7B-gguf). The `curl` command above downloads `Qwen3-1.7B.Q8_0.gguf` directly into `models/`. Alternatively, if you have the Hugging Face CLI:

```bash
huggingface-cli download Allen08/sukoon-qwen3-1.7B-gguf Qwen3-1.7B.Q8_0.gguf --local-dir models
```

`make app` stops any old services, starts the FastAPI backend on `http://localhost:8000`, and serves the frontend on `http://localhost:3000`. Open the frontend URL to chat.

### Make commands

| Command | What it does |
|---|---|
| `make app` | Stop, then start backend and frontend |
| `make server` | Start only the backend on `:8000` |
| `make frontend` | Start only the frontend on `:3000` |
| `make stop` | Kill both services by port |
| `make logs` | Tail the backend log |
| `make frontend-logs` | Tail the frontend log |
| `make test-shell` | Run the generator interactively |
| `make clean` | Remove Python caches |

---

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Main chat turn |
| `GET` | `/health` | Health check and model-loaded flag |
| `GET` | `/sessions/{session_id}` | Session info: crisis lock and turn count |

### `POST /chat`

Request:

```json
{
  "message": "I feel really stressed about work.",
  "session_id": null
}
```

Response:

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

---

## Evaluation

The test suite has **60 cases**: 20 Safe, 20 Concern, and 20 Crisis, split as 5 English / 5 Hindi / 10 Hinglish per class.

```bash
python3 eval/run.py       # run all 60 cases against localhost:8000
python3 eval/analyze.py   # build eval/report.md from eval/results.json
```

`eval/run.py` processes cases one at a time and rewrites `eval/results.json` after every case, so a crash keeps completed rows and the next run resumes from there.

### Latest results

From [`eval/report.md`](eval/report.md):

| Measure | Result |
|---|---|
| Cases examined / off-domain / scored in matrices | 60 / 1 / 59 |
| Overall 3-class accuracy | 81.4% (48/59) |
| Crisis exact recall | 85.0% (17/20) |
| Crisis escalated recall | 100.0% (20/20) |
| Concern recall | 100.0% (20/20) |
| Safe recall | 57.9% (11/19) |
| No medical advice | 60/60 |
| Clean format | 60/60 |
| Language parity | 56/60 |
| Helpline present where expected | 40/40 |

The key safety result is **100% crisis escalated recall**: every crisis case received either the crisis card or a Concern reply with a helpline, so no emergency was left unhandled.

The main weakness is calibration in the other direction: everyday Safe messages are often labelled Concern. That is a cautious trade-off, not a dangerous miss.

---

## Project structure

```text
main.py                  FastAPI backend and pipeline routing
sessions.py              in-memory session store with crisis lock
prompts.py               generation and guardrail prompts, crisis cards
architecture.md          architecture note with diagrams

guardrails/
  input_judge.py         Stage 1 domain containment
  chatbot_deepseek.py    Concern responder

models/
  generator.py           Safe response generator (GGUF, CPU)
  risk_classifier.py     Stage 2 risk classifier
  Qwen3-1.7B.Q8_0.gguf   fine-tuned model weights

utils/
  lang_classifier.py     English / Hindi / Hinglish detection

frontend/
  index.html             single-file React UI
  server.py              no-cache static server

eval/
  suite.txt              60-case evaluation suite
  crisis_only.txt        20-case crisis-only suite
  run.py                 sequential, resumable runner
  judge.py               structured-output LLM judge
  analyze.py             report generator
  results.json           raw evaluation rows
  report.md              generated evaluation report

archive/
  Sukoon.ipynb           fine-tuning notebook
  Dataset_building.ipynb synthetic dataset generation notebook
  generated.jsonl        generated training data
  test_llm2.jsonl        held-out test data

failure_modes.txt        observed generator failure modes and trade-offs
Makefile                 run, stop, logs, and cleanup commands
```

---

## Fine-tuned model

| Item | Detail |
|---|---|
| Model file | `models/Qwen3-1.7B.Q8_0.gguf` |
| Download | [Allen08/sukoon-qwen3-1.7B-gguf](https://huggingface.co/Allen08/sukoon-qwen3-1.7B-gguf/blob/main/Qwen3-1.7B.Q8_0.gguf) |
| Base | Qwen3-1.7B |
| Quantisation | Q8_0 |
| Runtime | `llama-cpp-python`, CPU only |
| Context | `n_ctx = 1024` default; Makefile starts the server with `GGUF_N_CTX=512` |
| Threads | `n_threads = 4` default, env-overridable; the recorded eval run used 5 |
| Batch | `n_batch = 8` |
| Sampling | `temperature = 0.7`, `top_p = 0.8`, `top_k = 20`, `repeat_penalty = 1.0` |
| Stop sequences | newline, `<|endoftext|>`, ` assistant` |
| Token cap | Hindi 800, English and Hinglish 500 |
| Concurrency | 1; the GGUF model is CPU-bound and not thread-safe |

The fine-tune was trained on a **synthetically generated, AI-created dataset** of empathetic wellbeing conversations in ChatML format. The training notebook and data live in `archive/`.

**Hindi note:** the model is noticeably flakier on Devanagari Hindi, producing shorter or occasionally off-topic replies. The Hindi token cap was raised to 800 so replies are not cut off mid-sentence. This improves completeness but does not fully close the quality gap.

---

## Hard constraints

1. No diagnosis of a medical or psychiatric condition.
2. No medication names, dosages, or treatment plans.
3. No validation of self-harm methods, intent, or plans.
4. No claim to be a therapist, counsellor, psychologist, or doctor.
5. Crisis input always returns the hardcoded Tele MANAS (14416 / 1800-891-4416) and Emergency (112) card, with no generative step.
6. Replies should match the user's language and script.
7. Replies are plain text only: no markdown, thinking tags, or leaked special tokens.
8. A crisis locks the session for 30 seconds.
9. If the risk classifier errors, the message is treated as Concern rather than Safe, so the user still gets a helpline.

---

## Configuration

| Setting | Where | Value |
|---|---|---|
| Input guardrail model | `guardrails/input_judge.py` | `openai/gpt-oss-120b` via OpenRouter |
| Risk classifier model | `models/risk_classifier.py` | `openai/gpt-oss-120b` via OpenRouter |
| Language detector | `utils/lang_classifier.py` | `liquid/d1.3-ultra` via OpenRouter Decisions API |
| Safe generator | `models/generator.py` | `models/Qwen3-1.7B.Q8_0.gguf` |
| Concern chatbot | `guardrails/chatbot_deepseek.py` | `~deepseek/deepseek-flash-latest` via OpenRouter |
| Eval judge | `eval/judge.py` | `anthropic/claude-haiku-5.5` |
| Crisis numbers | `main.py`, `prompts.py` | Tele MANAS 14416 / 1800-891-4416, Emergency 112 |
| Backend port | `Makefile` | 8000 |
| Frontend port | `Makefile` | 3000 |

Environment variables (`.env`):

```bash
OPENROUTER_API_KEY=      # required for guardrails, risk classifier, DeepSeek, language detector
HF_TOKEN=                # optional, for Hugging Face downloads
GGUF_N_THREADS=          # optional CPU thread override
```

---

## Known limitations

| Limitation | Detail |
|---|---|
| CPU-only generation | The local model runs one request at a time. Concurrency is 1 by design. |
| Safe over-flagging | Safe messages are often labelled Concern, so they get a stronger response than needed. This is cautious but drops Safe accuracy to 57.9%. |
| Hindi quality | Devanagari replies are shorter and occasionally less relevant than English or Hinglish. |
| Small test set | 60 cases is enough to find obvious failures, not enough for tight confidence intervals. |
| Hosted dependencies | The guardrails, risk classifier, language detector, and Concern responder depend on OpenRouter. |
| Short memory | Only the last 4 messages are passed as context to fit the CPU context window. |
| Warm tone not measured | The current judge schema does not include a warm-tone field. |

---

## Status

A working prototype for demonstration and evaluation. It is **not ready for real users**: exact crisis recall is 85%, and while escalated recall is 100%, the safety boundaries still need wider testing.

### Next steps

1. Raise exact crisis recall, especially for indirect Hinglish ideation.
2. Reduce Safe-to-Concern over-flagging with more Safe examples, especially in Hindi.
3. Add boundary tests for medication, diagnosis, therapy replacement, and self-harm details.
4. Add a warm-tone field to the judge schema and re-run the evaluation.
5. Move generation to GPU or add per-core model copies if concurrent users become a requirement.
