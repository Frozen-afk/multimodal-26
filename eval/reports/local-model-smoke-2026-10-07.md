# Local laptop model smoke check — 2026-10-07

This is a development check on the editor laptop, not a quality benchmark or the final multi-machine profile. Tests used already-installed Ollama models with no downloads. The repository's ignored `.env` still names larger deployment targets; `.env.laptop.example` records the tested smaller role combination.

| Installed model | Smoke result |
|---|---|
| `qwen2.5:1.5b` | Answered `2 + 3` correctly. |
| `qwen2.5:3b` | Answered the same prompt correctly and produced a schema-valid tutor draft in an isolated contract check. |
| `gemma3:1b` | Answered the same arithmetic prompt incorrectly; do not use as the verifier. |
| `gemma3:4b` | Answered correctly and distinguished a supported force question from an off-material pizza question in the sufficiency schema. |
| `qwen2.5vl:3b` | Read a generated `F = m x a` image; the app's vision caption contract returned `F = m x a`. |
| `glm-ocr:q8_0` | Read the formula but emitted repetitive Markdown fences in the brief OCR check. |
| `nomic-embed-text:latest` | Returned a nonzero 768-dimensional embedding. |

With `qwen2.5:3b` generation, `gemma3:4b` verification, `qwen2.5vl:3b` vision, and `nomic-embed-text:latest` embeddings, all four configured roles reported ready in a temporary local profile. The separate Pip endpoint returned HTTP 200 with a generated caption script. The independent verifier accepted it, although a human should still audit factual fidelity: the script added the name “Newton's Second Law” to a passage that supplied the equation and worked example but did not explicitly name the law.

Two real-model PDF upload runs reached `ready` with eight readable source units. The subsequent simple question, “How is force calculated?”, was declined. After adding a bounded retry for false generator refusals, the same flow still declined after three attempts. An isolated run with eight directly seeded units did produce a cited, verifier-approved answer. This demonstrates small-model variability or pipeline sensitivity; it does not establish which stage caused the uploaded-PDF refusal. The deterministic test suite passes, but this laptop profile does **not** pass the live tutor acceptance gate yet.

The current ignored `.env` points at unavailable larger model tags and a vLLM generator without a reachable vLLM server, so its role health check reports all roles unready. Docker's API returned HTTP 500 during this check, preventing a Compose run. No browser voice-playback or accessibility check was completed.

Next checks: trace the sufficiency verdict, draft, and claim verdicts for real uploaded material; audit false refusals on a small human-checked question set; compare with the team-machine models; then run the same journey through Compose and a browser. Keep the laptop profile for integration smoke tests, not as a substitute for measured answer quality.
