"""Hindi answers. SPEC §10.5 step 4, §15: output translation only, after grounding.

The grounded English answer is final before this module runs: retrieval, claim verification, citations, learner
events and chat history were all produced from English. `translate_answer` only swaps the display text of the shown
claims (the English stays in `Claim.original_text`) and records the run in `answers.translation_run_id`. It never
touches `citation_ids`, `Answer.citations`, `answer_claims` or any learner table, and it fails closed: when the model
output is unusable the English answer is returned unchanged with `translation_failed` set.
"""

import logging
import re

import psycopg

from app.llm import LLMError, Models
from app.models import Answer, TranslatedClaims

log = logging.getLogger("translate")

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_DEVANAGARI = re.compile("[ऀ-ॿ]")
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _numbers(text: str) -> list[str]:
    return sorted(_NUMBER.findall(text.translate(_DIGITS)))


def check(original: list[str], out: TranslatedClaims) -> list[str]:
    """Texts in claim order, or ValueError. Exactly one translation per claim; Devanagari present; no passage label;
    every number of the English claim kept (a changed figure would change the claim)."""
    by_idx: dict[int, str] = {}
    for c in out.claims:
        if c.idx in by_idx or not 0 <= c.idx < len(original):
            raise ValueError(f"translation idx {c.idx} is duplicated or out of range")
        by_idx[c.idx] = c.text.strip()
    if set(by_idx) != set(range(len(original))):
        raise ValueError("one translation per claim is required")
    for i, text in by_idx.items():
        if not text or not _DEVANAGARI.search(text):
            raise ValueError(f"claim {i} was not translated into Hindi")
        if re.search(r"\[U\d+\]", text):
            raise ValueError(f"claim {i} contains a passage label")
        if _numbers(text) != _numbers(original[i]):
            raise ValueError(f"claim {i} changed a number")
    return [by_idx[i] for i in range(len(original))]


def translate_answer(conn: psycopg.Connection, models: Models, ans: Answer) -> None:
    """Translate the shown claims of a grounded, non-refused answer into Hindi, in place."""
    if ans.refused or not ans.claims:
        return
    original = [c.text for c in ans.claims]
    try:
        done = models.complete("gen", "translate", {"claims": "\n".join(f"[{i}] {t}" for i, t in enumerate(original))},
                               TranslatedClaims, conn=conn)
        texts = check(original, done.output)
    except (LLMError, ValueError) as e:
        log.warning("hindi translation failed, English shown: %s", e)
        ans.translation_failed = True
        return
    for claim, text in zip(ans.claims, texts, strict=True):
        claim.original_text, claim.text = claim.text, text
    ans.translated_to = "hi"
    conn.execute("UPDATE answers SET translation_run_id = %s WHERE id = %s", (done.run_id, ans.answer_id))
