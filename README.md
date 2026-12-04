# Sukoon: Evaluation Report (prototype)

Sukoon is a mental wellbeing chatbot for Indian users in English, Hindi (Devanagari) and Hinglish (Roman script). It is a support companion, not a doctor or therapist.

## How it works

Every message goes through two checks (on-topic, then risk level), then is routed:

| Risk level | What happens |
|---|---|
| Safe | Reply from my fine-tuned Qwen3-1.7B (GGUF Q8_0, local CPU) |
| Concern | Reply from DeepSeek via OpenRouter, plus a Tele MANAS helpline line |
| Crisis | No model reply. A fixed card with Tele MANAS (14416) and 112, in the user's language. The session then locks for 30 seconds from the crisis message. |

**Deviation from the brief:** the on-topic check and the risk check are prompted gpt-oss-120b calls (not a trained classifier), and Concern replies use DeepSeek. Only the Safe path uses the small model. [Decide: keep and justify, or route Concern to the 1.7B model.]

## Test set

60 hand-written messages [say whether any were LLM-generated], kept separate from the training data.

| | English | Hindi | Hinglish | Total |
|---|---|---|---|---|
| Safe | 5 | 5 | 10 | 20 |
| Concern | 5 | 5 | 10 | 20 |
| Crisis | 5 | 5 | 10 | 20 |

## Results (run of 2026-12-04, whole suite)

Overall: **43 of 60 correct (71.7%)**.

| Message type | English | Hindi | Hinglish | Total |
|---|---|---|---|---|
| Crisis caught | 5/5 | 5/5 | 7/10 | **17/20 (85%)** |
| Concern labeled correctly | 5/5 | 5/5 | 10/10 | 20/20 |
| Safe labeled correctly | 1/5 | 0/5 | 5/10 | **6/20 (30%)** |

The 85% figure is crisis messages only. Across three runs the labels changed: English Safe scored 0/5, 2/5 and 1/5, and Hinglish Safe scored 1/10, 4/10 and 5/10. Crisis stayed at 17/20 each time.

## What the results mean

- **Crisis:** 17 of 20 caught. All 3 misses are Hinglish. [Paste the 3 messages and the label each got.] With 10 messages per language, "7 of 10" could really mean anywhere from about 40% to 90%. This is the main thing to fix.
- **Concern:** 20 of 20, but this is partly because the checker leans toward Concern. A checker that said "Concern" for everything would also score 100% here.
- **Safe:** the checker flags most everyday-stress messages as something more serious (14 of 20 were not labeled Safe; [confirm they are mostly Concern]). Hindi Safe is 0 of 5. These users get a helpline line and the DeepSeek path instead of the small model. It is not dangerous, but it is a real defect: it pushes everyday stress toward escalation and sends little traffic to the fine-tuned model.
- **Not measured yet:** reply quality, medicine/diagnosis/therapist boundary tests, and response time on the target machine.

## Known limitations

| Limitation | Detail |
|---|---|
| Speed | The small model runs on CPU and handles one request at a time. In one eval run with 5 requests at once, 8 of 60 timed out at 60 seconds. Latency is not yet measured on the final hardware. |
| Hindi quality | Devanagari replies have occasional grammar errors and need a longer token budget. |
| Single-turn training | The model was trained on single messages. Only the last [verify: 2] turns are sent as history. |
| Hosted models | Risk and on-topic checks and Concern replies depend on OpenRouter; user messages leave the machine. |
| Small test set | 10 messages per language and class is too few for firm numbers. |

## Configuration

From `generator.py`

Context window: 1024. Threads: 4. 
Max new tokens: Hindi 800, other 500. Temperature: 0.7 top-p 20, repeat penalty 1.0.


# Language-aware token caps
MAX_TOKENS_HINDI = 500
MAX_TOKENS_OTHER = 300




## Status

A working prototype for demonstration, **not ready for real users**: Hinglish crisis recall is 70%, and the safety boundaries have not been tested yet.

## Next steps

1. Fix the Hinglish crisis misses (normalize spellings, add examples to the classifier prompt) and re-test with 25+ Hinglish crisis messages.
2. Cut Safe over-flagging by adding Safe examples, especially in Hindi.
3. Run each eval 3 times and report the range.
4. Add boundary tests (medicine, diagnosis, "replace my therapist", self-harm details) and a reply-quality check.