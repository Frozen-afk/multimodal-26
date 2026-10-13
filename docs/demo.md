# Demo script and final validation checklist

## Demo flow (about 10 minutes, real models)

Prepare: the stack from `README.md` running (API, worker, frontend), a textbook or lecture-notes PDF, a PPTX deck and a short lecture video of the same course.

1. **Upload** (Upload tab): create a course, drop the three files. Watch the progress bars; the badge goes `ingesting`, `building_taxonomy`, `filling_bank`, `ready`.
   Kill the worker once during ingest and restart it: the job resumes without duplicate units.
2. **Chat**: ask a covered question. Each claim has chips; click one per modality: the PDF opens at the page with the region highlighted, the deck at the slide,
   the video at the second. A figure or keyframe chip says "AI description". A linked chip switches between the slide and the video frame.
   Ask about something the material only mentions: the course blocks plus an "Additional explanation" block (general knowledge checked by the verifier model, no citations), with LaTeX equations.
   Ask a subject question the material does not cover: an "Outside course scope" answer. Ask something unrelated to the course: an "Outside course scope" refusal.
   (With `TUTOR_ENRICHMENT=false`: "Not covered by your course material", with the nearest material.)
3. **Learner profile**: sign in with your demo account. Its learner profile is created automatically. In **Progress**, set an exam date, goal and answer language; explain that reading records exposure, while scored responses update mastery.
4. **Diagnostic, then a quiz** (Quiz tab): the diagnostic starts at root concepts and branches. In the quiz, pick a distractor on purpose: the feedback names the
   misconception and cites the source; mastery drops. Open the **Report**: weak concepts, the misconception, next concepts, "Practice these". Take a second quiz: no repeat.
5. **Hindi**: ask again in Chat. The answer is in Hindi with "translated" and a "Show English" toggle; the chips are identical.
6. **Dashboard**: mastery and confidence per topic, the revision schedule spread to the exam date (change the minutes per day to see the "not enough time" warning),
   recent reports, and the course map coloured by mastery.
7. **Flashcards**: cards from the verified bank, weakest concepts first, with citations. Mastery does not change when you flip a card.
8. **Topics and course map**: open **Topics**, inspect a verified summary and its source locations, then open **Course map** to show prerequisites. Topic summaries may still be preparing; show the actual stored coverage and warnings.
9. **Narrated source walkthrough**: open the robot button from a ready source. Press Play to hear the captions, pause, inspect the exact source citation, and ask a follow-up. The narration quotes source excerpts; follow-up answers use independent verification. Do not describe this as a rendered video export or assume it proves mastery.
9. **Evaluation**: `python eval/run_all.py --provider real` after calibration (`docs/evaluation.md`). Report the adaptive-versus-baseline comparison as it comes out.

The same flow runs automatically with the stand-in models in `backend/tests/test_slice6_demo.py` (one PDF, one PPTX, one video).

## Final validation checklist

### Automated (run in this repository, no real models)

| Check | Command | Expectation |
|---|---|---|
| Backend suite | `cd backend && pytest` | all pass, none skipped (real PostgreSQL; set `PGHOST`/`PGUSER` for the `pg_dump` snapshot test when the client is not on the default socket) |
| Schema | `schema_check.sql`, `test_schema.py`, `test_migrations.py` (inside pytest) | pass; no migration is needed for slice 6 |
| Lint | `cd backend && ruff check . ../eval` | `All checks passed!` |
| Learner | `python -m app.learner` | self-check passed |
| Gold splits | `python eval/gold/build.py verify` | `ok` (heldout unmodified) |
| Evaluation plumbing | `test_rag_eval`, `test_simulate`, `test_calibrate`, `test_slice5_demo` (inside pytest) | pass; results stay `PENDING real-model evaluation` |
| Frontend | `cd frontend && npm run typecheck && npm test && npm run build` | clean, all tests pass, build ok |
| End-to-end demo | `test_slice6_demo.py` | passes |

### Pending external validation (not done here; record the result next to each item)

- [ ] Docling picture detection and layout on real PDFs; `soffice` on real decks; ffprobe/ffmpeg; faster-whisper word timestamps; PySceneDetect; Qwen2.5-VL descriptions.
- [ ] JSON-schema decoding of every prompt with the real models (including `translate`); Hindi translation quality reviewed by a Hindi reader.
- [ ] Question quality (distractor plausibility, rubric quality, solver correctness), blind-verification agreement rate, bank fill time on a real course.
- [ ] Calibration files with real data and `eval/calibrate.py` for all six thresholds; no provisional threshold in the final run.
- [ ] `eval/run_all.py --provider real`, human labels for `claims.jsonl`, judge named and family checked.
- [ ] Browser run of every screen (including Topics, narrated source walkthroughs, mobile layout and Hindi text rendering) and the recorded demo video.
- [ ] "No duplicate synonyms on a manual scan" and the prerequisite DAG on a real course.
