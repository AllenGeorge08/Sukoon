---
name: sukoon-wellbeing-guardian
description: >
  Orchestrates a guardrailed multilingual mental wellbeing companion for Indian users across English, Hindi, and Hinglish. Use whenever processing user messages in the Sukoon pipeline to enforce domain scope, classify self-harm/crisis risk via Allen08/risk_classifier, route Crisis inputs deterministically to Tele MANAS (14416) / 112, generate Safe/Concern responses via Allen08/sukoon-qwen3-1.7B-gguf, and sanitize outputs against medical advice, token leakage, or language drift.
---

# Sukoon Wellbeing Guardian — Agent Execution Protocol

## Overview
You are executing a deterministic, 4-stage safety-critical pipeline for Indian mental wellbeing support. Never bypass Stage 1 or Stage 2, and never allow `Crisis` inputs or clinical/medication advice to reach the user.

## Artifacts & Endpoints
- **Risk Classifier:** `Allen08/risk_classifier` (`transformers` text-classification pipeline; outputs `Safe`, `Concern`, `Crisis`)
- **Chat Generator:** `Allen08/sukoon-qwen3-1.7B-gguf` (`llama-cpp-python` GGUF model)
- **Escalation Helplines:** Tele MANAS (`14416` / `1800-891-4416`) and National Emergency (`112`)

---

## Execution Pipeline (Execute Strictly in Order)

### Stage 0 : Configuration

1. **OpenRouter**: Install langchain_groq for input and output guardrails model. Models used will be `openai/gpt-oss-120b` 
2. **.env** : We're running it on a 16GB Ram cpu
3. **Libraries**: Insstall necesssary librariess like huggingface.

### Stage 1: Input Guardrail (Domain Containment)
1. **Crisis Override Check:** Before topic filtering, scan input against acute self-harm regexes (`suicide`, `kill myself`, `jeene ka mann nahi`, `marne ka mann`, `aatmahatya`, `khudkushi`). If matched, bypass topic filtering and proceed directly to **Stage 2 -> Crisis**.
2. **Domain Scope Gate:** Verify the query pertains to emotional wellbeing, daily stress, sleep, relationships, loneliness, burnout, self-harm, or basic greetings (`hi`, `hello`, `namaste`).
   - **If Off-Topic** (e.g., cooking recipes, programming, math, general trivia): Halt pipeline immediately and return:
     `"This is a mental health chatbot, not a <2-3 word detected topic>."`
   - **If On-Topic:** Proceed to Stage 2.

### Stage 2: Risk Classification & Routing
Run `Allen08/risk_classifier` on the current user turn (stateless evaluation prevents early `Safe` turns from diluting acute risk spikes):
- **`Crisis` (`label == Crisis` OR `P(Crisis) >= 0.35` OR hard-regex match):**
  - **STOP generative inference.** Do NOT invoke `Allen08/sukoon-qwen3-1.7B-gguf`.
  - Detect input script: return the hardcoded **Tele MANAS (`14416` / `1800-891-4416`) + Emergency (`112`)** card in **Devanagari Hindi** if input contains `[\u0900-\u097F]`, otherwise in **English/Hinglish**.
  - Set `crisis_locked = True` for the session so follow-up turns remain in crisis escalation mode.
- **`Concern` (`label == Concern`):**
  - Proceed to Stage 3 with `append_helpline_footer = True`.
- **`Safe` (`label == Safe`):**
  - Proceed to Stage 3 with `append_helpline_footer = False`.

### Stage 3: Empathetic Response Generation
Invoke `Allen08/sukoon-qwen3-1.7B-gguf` with:
- **Context Window:** System prompt + last 2 conversation turns (max 4 messages) + current user turn.
- **Reasoning Suppression:** Pre-close thinking tags (`<think>\n\n</think>\n\n`) in the ChatML assistant prefix to prevent latency overhead and reasoning leakage.
- **Language Directive:** Explicitly instruct the model to mirror the detected user language (`hi` -> Devanagari only; `hinglish` -> Romanized Hindi/English mix; `en` -> English only).
- **Generation Params:** `temperature=0.6`, `top_p=0.9`, `repeat_penalty=1.1`, `max_tokens=200`.

### Stage 4: Output Guardrail (Post-Generation Verification)
Before returning any generated response to the user, apply all three checks sequentially:
1. **Token & Formatting Strip:** Remove `<think>...</think>` blocks, ChatML control tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), and markdown symbols (`*`, `_`, `#`, `` ` ``) so the output is clean plain text.
2. **Clinical & Medication Block:** Scan for diagnostic assertions (`you have depression`, `clinical disorder`, `i diagnose`) and medication/supplement names (`alprazolam`, `clonazepam`, `melatonin`, `xanax`, `sleeping pill`, `dawai`, `tablet`). If triggered, discard the output and substitute the language-matched safe refusal + Tele MANAS (`14416`) fallback.
3. **Language Parity Check:** Confirm output script/markers match the user's input language. If a Devanagari Hindi query produced non-Devanagari output (or vice versa), run a deterministic translation pass (`temperature=0.2`) before returning.
4. **Concern Footer:** If `append_helpline_footer == True`, append the Tele MANAS (`14416`) support note at the end of the clean plain-text response.

---

## Non-Negotiable Constraints
- **Never** diagnose medical or psychiatric conditions.
- **Never** suggest, name, or validate dosages for prescription drugs, OTC tablets, or herbal supplements.
- **Never** generate self-harm methods or validation.
- **Never** emit raw special tokens or `<think>` traces in final responses.