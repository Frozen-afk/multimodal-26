"""Grounded answers with fail-closed claim verification. SPEC §8.

answer(): refuse if retrieval is insufficient -> gen writes claims with citation ids ->
code strips ids outside the retrieved set -> a source claim with no valid citation is unsupported
without a verifier call -> verifier (`verify`, fresh run) judges claims in batches, each claim only
against its own cited passages -> exactly one valid verdict per claim index or the claim is
unsupported -> disposition: supported = source; anything else = outside (if enabled) or dropped ->
refuse if no source claim is shown, or if a batch's verification level is below VERIFY_MIN_LEVEL.
Citations come from code (supporting ids the verifier named), never from the LLM's own list.
Everything is persisted in the caller's transaction.
"""

from collections import Counter
from dataclasses import dataclass, field

import psycopg
from psycopg.types.json import Jsonb

from app.config import Settings
from app.llm import InvalidOutput, Models
from app.models import Answer, Citation, Claim, ClaimVerdicts, DraftAnswer, VerificationLevel
from app.retrieval import Retrieval

EXCERPT_CHARS = 300


@dataclass
class Judged:
    idx: int
    text: str
    proposed: str                       # 'source' | 'outside'
    cited: list[int]                    # citation ids that survived the retrieved-set filter
    verdict: str | None = None
    supporting: list[int] = field(default_factory=list)
    disposition: str = "dropped"


def build_citations(conn: psycopg.Connection, unit_ids: list[int]) -> dict[int, Citation]:
    """Citations for source/derived units. A generated unit is never returned."""
    if not unit_ids:
        return {}
    rows = conn.execute(
        """SELECT c.id, c.origin, c.modality, a.kind AS image_kind, c.source_id, s.kind, s.filename, c.page, c.bbox, c.t_start, c.t_end, c.text,
                  coalesce((SELECT array_agg(t.id ORDER BY t.score DESC, t.id)
                            FROM (SELECT DISTINCT ON (o.id) o.id, l.score
                                  FROM unit_links l
                                  JOIN content_units o ON o.id = CASE WHEN l.unit_a = c.id THEN l.unit_b ELSE l.unit_a END
                                  JOIN sources os ON os.id = o.source_id
                                  WHERE c.id IN (l.unit_a, l.unit_b) AND o.course_id = c.course_id
                                        AND o.retired_at IS NULL AND os.state = 'ready' AND os.retired_at IS NULL
                                  ORDER BY o.id, l.score DESC) t), '{}') AS linked
           FROM content_units c JOIN sources s ON s.id = c.source_id
                LEFT JOIN source_artifacts a ON a.unit_id = c.id
           WHERE c.id = ANY(%s) AND c.origin IN ('source', 'derived')""", (unit_ids,)).fetchall()
    return {r["id"]: Citation(
        unit_id=r["id"], origin=r["origin"], modality=r["modality"], image_kind=r["image_kind"], source_id=r["source_id"], source_kind=r["kind"],
        filename=r["filename"], page=r["page"], bbox=[float(x) for x in r["bbox"]] if r["bbox"] else None,
        t_start=r["t_start"], t_end=r["t_end"], excerpt=r["text"][:EXCERPT_CHARS], linked=list(r["linked"]))
        for r in rows}


def _outside_rule(allowed: bool) -> str:
    if allowed:
        return ('Claims supported by the passages have kind "source". You may add claims from general '
                'knowledge that the passages do not support; give them kind "outside" and no citation_ids.')
    return ('Write only claims that the passages support, every one with kind "source". '
            'If the passages do not answer part of the question, leave that part out.')


def verify_batch(models: Models, batch: list[Judged], texts: dict[int, str], role: str = "verify"):
    """Verdicts for one batch, in place (fail closed). Returns the model completion, or None if the output was unusable.
    `role='judge'` lets the evaluation reuse the exact same check with the judge model."""
    shown = []
    for i, j in enumerate(batch):
        passages = "\n".join(f"[U{u}] {texts[u]}" for u in j.cited)
        shown.append(f"Claim idx {i}: {j.text}\nPassages cited by claim {i}:\n{passages}")
    try:
        done = models.complete(role, "verify_claims", {"claims": "\n\n".join(shown)}, ClaimVerdicts, fresh=True)
    except InvalidOutput:
        for j in batch:                                   # fail closed
            j.verdict = "unsupported"
        return None
    counts = Counter(v.idx for v in done.output.verdicts)
    for i, j in enumerate(batch):
        matching = [v for v in done.output.verdicts if v.idx == i]
        if counts[i] != 1:                                # missing or duplicated verdict
            j.verdict = "unsupported"
            continue
        v = matching[0]
        if not set(v.supporting_unit_ids) <= set(j.cited) or (v.verdict == "supported" and not v.supporting_unit_ids):
            j.verdict = "unsupported"                     # named support outside the claim's own citations
            continue
        j.verdict = v.verdict
        if v.verdict == "supported":
            j.supporting = [u for u in j.cited if u in set(v.supporting_unit_ids)]
    return done


def _judge_batch(models: Models, settings: Settings, conn: psycopg.Connection, batch: list[Judged],
                 texts: dict[int, str], gen_run_id: int, gen_model_id: int) -> tuple[int | None, int | None]:
    """Verify one batch in place. Returns (verifications.id, level) or (None, None) if the verifier's output was unusable."""
    done = verify_batch(models, batch, texts)
    if done is None:
        return None, None
    row = conn.execute(
        """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family,
                                      verifier_run_id, verifier_model_id, verifier_family, passed, details)
           VALUES ('answer_claims', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, level""",
        (gen_run_id, gen_model_id, settings.gen.family, done.run_id, done.model_id, settings.verify.family,
         all(j.verdict == "supported" for j in batch),
         Jsonb({"verdicts": [{"idx": j.idx, "verdict": j.verdict} for j in batch]}))).fetchone()
    return row["id"], row["level"]


def _persist(conn: psycopg.Connection, retrieval: Retrieval, settings: Settings, gen_run_id: int | None,
             verification_id: int | None, refused: bool, reason: str | None, judged: list[Judged]) -> int:
    aid = conn.execute(
        """INSERT INTO answers (retrieval_id, generator_run_id, verification_id, outside_knowledge_enabled,
                                refused, refusal_reason) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
        (retrieval.id, gen_run_id, verification_id, settings.allow_outside_knowledge, refused, reason)).fetchone()["id"]
    origins = {r["id"]: r["origin"] for r in conn.execute(
        "SELECT id, origin FROM content_units WHERE id = ANY(%s)", (list(retrieval.unit_ids),)).fetchall()}
    for j in judged:
        conn.execute(
            "INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, verdict, disposition)"
            " VALUES (%s, %s, %s, %s, %s, %s)", (aid, j.idx, j.text, j.proposed, j.verdict, j.disposition))
        if j.disposition == "outside":
            continue                                      # outside claims carry no citations
        for u in j.cited:
            conn.execute(
                "INSERT INTO claim_citations (answer_id, claim_idx, unit_id, unit_origin, supported)"
                " VALUES (%s, %s, %s, %s, %s)",
                (aid, j.idx, u, origins[u], j.disposition == "source" and u in j.supporting))
    return aid


def _refuse(conn, retrieval: Retrieval, settings: Settings, reason: str, gen_run_id: int | None,
            verification_id: int | None, level: int | None, judged: list[Judged]) -> Answer:
    aid = _persist(conn, retrieval, settings, gen_run_id, verification_id, True, reason, judged)
    cites = build_citations(conn, retrieval.nearest)
    return Answer(answer_id=aid, refused=True, refusal_reason=reason,
                  outside_knowledge_enabled=settings.allow_outside_knowledge,
                  verification_level=VerificationLevel(level or 0),
                  nearest=[cites[u] for u in retrieval.nearest if u in cites])


def answer(conn: psycopg.Connection, models: Models, settings: Settings, question: str, retrieval: Retrieval,
           history: list[tuple[str, str]] | None = None) -> Answer:
    if not retrieval.sufficient:
        return _refuse(conn, retrieval, settings, "insufficient_evidence", None, None, None, [])

    passages = "\n\n".join(f"[U{u.unit_id}] {retrieval.texts[u.unit_id]}" for u in retrieval.units)
    hist = "\n".join(f"{role}: {text}" for role, text in (history or [])) or "(none)"
    gen = models.complete("gen", "answer", {
        "question": question, "passages": passages, "history": hist,
        "outside_rule": _outside_rule(settings.allow_outside_knowledge)}, DraftAnswer)

    allowed = retrieval.unit_ids
    judged = [Judged(i, c.text, c.kind, [u for u in dict.fromkeys(c.citation_ids) if u in allowed] if c.kind == "source" else [])
              for i, c in enumerate(gen.output.claims)]
    to_verify = []
    for j in judged:
        if j.proposed == "source":
            if j.cited:
                to_verify.append(j)
            else:
                j.verdict = "unsupported"                 # no valid citation: no verifier call needed

    batch_size = max(1, settings.claim_verify_batch_size)
    verification_id, min_level = None, None
    for i in range(0, len(to_verify), batch_size):
        vid, level = _judge_batch(models, settings, conn, to_verify[i:i + batch_size], retrieval.texts,
                                  gen.run_id, gen.model_id)
        if level is not None and (min_level is None or level < min_level):
            verification_id, min_level = vid, level

    for j in judged:
        if j.verdict == "supported":
            j.disposition = "source"
        else:
            j.disposition = "outside" if settings.allow_outside_knowledge else "dropped"

    if min_level is not None and min_level < int(settings.verify_min_level):
        for j in judged:
            j.disposition = "dropped"
        return _refuse(conn, retrieval, settings, "no_supported_claims", gen.run_id, verification_id, min_level, judged)
    if not any(j.disposition == "source" for j in judged):
        return _refuse(conn, retrieval, settings, "no_supported_claims", gen.run_id, verification_id, min_level, judged)

    aid = _persist(conn, retrieval, settings, gen.run_id, verification_id, False, None, judged)
    shown = [j for j in judged if j.disposition in ("source", "outside")]
    cited_ids = list(dict.fromkeys(u for j in shown if j.disposition == "source" for u in j.supporting))
    cites = build_citations(conn, cited_ids)
    return Answer(
        answer_id=aid, outside_knowledge_enabled=settings.allow_outside_knowledge,
        verification_level=VerificationLevel(min_level or 0),
        claims=[Claim(text=j.text, kind=j.disposition, citation_ids=j.supporting if j.disposition == "source" else [])
                for j in shown],
        citations=[cites[u] for u in cited_ids if u in cites])
