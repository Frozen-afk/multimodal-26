"""Grounded answers with fail-closed claim verification. SPEC §8.

answer(): refuse if retrieval is insufficient -> gen writes claims with citation ids ->
code strips ids outside the retrieved set -> a source claim with no valid citation is unsupported
without a verifier call -> verifier (`verify`, fresh run) judges claims in batches, each claim only
against its own cited passages -> exactly one valid verdict per claim index or the claim is
unsupported -> disposition: supported = source; anything else = outside (if enabled) or dropped ->
refuse if no source claim is shown, or if a batch's verification level is below VERIFY_MIN_LEVEL.
Citations come from code (supporting ids the verifier named), never from the LLM's own list.
Everything is persisted in the caller's transaction.

A retrieval made with `enrich=True` carries a category, and the answer follows SPEC §8.1 instead:
off_topic is refused; course_related is answered from general knowledge only; course_supported and
course_mentioned get a teaching-style answer (prompt `tutor_answer`, Markdown + LaTeX) whose source
blocks pass the same verification, while everything else is an uncited `outside` block. A block the
verifier finds contradicted by the course is dropped, never shown as general knowledge. Every general-knowledge
block then goes through a second, separate verifier call (`verify_enrichment`, fresh run): only a block judged
factually `supported` is shown; contradicted, unsupported, missing, duplicated or unparsable verdicts drop it. The
run, its level and the verdict are stored per claim. Course figures worth showing are picked by code from the
retrieved set (`_diagrams`).

Tutor lessons (SPEC §8.2): the generator returns a typed `DraftLesson` of optional parts. Every point, equation and
diagram walkthrough is one claim, so all of the above is unchanged and claim-level. Equations are validated with KaTeX
before verification (one isolated repair run, else the plain-language explanation is the claim). A walkthrough is a
`source` claim on a figure unit that code listed, cited with the course text around it. After verification the parts
that lost a claim are reworded by one `repair_lesson` run from the accepted claims only, and every changed text is
checked again. The shown structure (`Answer.lesson`) only points at shown claims.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import get_args

import psycopg
from psycopg.types.json import Jsonb

from app.config import Settings
from app.llm import InvalidOutput, LLMError, Models
from app.mathcheck import MathUnavailable
from app.models import (
    Answer,
    Citation,
    Claim,
    ClaimVerdicts,
    DiagramWalkthrough,
    DraftAnswer,
    DraftDiagram,
    DraftLesson,
    DraftMath,
    FactVerdicts,
    Lesson,
    LessonBlock,
    LessonSection,
    MathBlock,
    RepairedLesson,
    RepairedMath,
    SectionType,
    VerificationLevel,
)
from app.retrieval import Retrieval
from app.translate import _numbers

log = logging.getLogger("grounding")

EXCERPT_CHARS = 300
SECTION_CHARS = 80
SECTIONS: tuple[str, ...] = get_args(SectionType)      # lesson parts in reading order
CONTEXT_UNITS = 3                                       # course text units around a figure given to a walkthrough
# What the generator is told per category (SPEC §8.1). Subject-neutral on purpose.
POLICY = {
    "course_supported": 'The passages cover this question. Build the whole lesson from them with "source" points. '
                        'Add an "outside" point only for a clarification the passages lack.',
    "course_mentioned": 'The passages cover this question only briefly. First state what they say in "source" points: '
                        'that is the foundation. Then complete the lesson with "outside" points.',
    "course_related": 'The uploaded course material does not cover this question. Answer from general knowledge: '
                      'every point and equation has kind "outside" and no citation_ids, and diagram_walkthroughs is empty.',
}

@dataclass
class Judged:
    idx: int
    text: str
    proposed: str                       # 'source' | 'outside'
    cited: list[int]                    # citation ids that survived the retrieved-set filter
    verdict: str | None = None
    supporting: list[int] = field(default_factory=list)
    disposition: str = "dropped"
    section: str = ""                   # lesson part of a tutor answer
    fact: str | None = None             # enrichment verdict; None = never sent to the enrichment check
    fact_vid: int | None = None         # verifications.id of the enrichment batch
    fact_level: int | None = None
    shown: str | None = None            # text after the post-verification repair; None = `text` is shown
    source_only: bool = False           # a diagram walkthrough: never shown as general knowledge
    math: MathBlock | None = None       # the typed formula this claim stands for
    walk: DraftDiagram | None = None    # the typed walkthrough this claim stands for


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


def _check_enrichment(models: Models, settings: Settings, conn: psycopg.Connection, claims: list[Judged], question: str,
                      passages: str, gen_run_id: int, gen_model_id: int) -> None:
    """Fact-check general-knowledge claims in place (SPEC §8.1), in batches, each a fresh verifier run that is separate
    from the generator and from the course-claim check. A claim stays `outside` only with exactly one `supported`
    verdict from a run at or above VERIFY_MIN_LEVEL; anything else (other verdict, missing or duplicated index, invalid
    output, verifier failure) drops it."""
    size = max(1, settings.claim_verify_batch_size)
    for start in range(0, len(claims), size):
        batch = claims[start:start + size]
        for j in batch:
            j.fact, j.disposition = "unsupported", "dropped"          # fail closed until a verdict says otherwise
        try:
            done = models.complete("verify", "verify_enrichment", {
                "question": question, "passages": passages,
                "claims": "\n\n".join(f"Claim idx {i}: {j.text}" for i, j in enumerate(batch))}, FactVerdicts, fresh=True)
        except LLMError as e:                                         # includes InvalidOutput and timeouts
            log.warning("enrichment check failed, %d general-knowledge claims dropped: %s", len(batch), e)
            continue
        counts = Counter(v.idx for v in done.output.verdicts)
        for v in done.output.verdicts:
            if 0 <= v.idx < len(batch) and counts[v.idx] == 1:
                batch[v.idx].fact = v.verdict
        row = conn.execute(
            """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family,
                                          verifier_run_id, verifier_model_id, verifier_family, passed, details)
               VALUES ('enriched_claims', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, level""",
            (gen_run_id, gen_model_id, settings.gen.family, done.run_id, done.model_id, settings.verify.family,
             all(j.fact == "supported" for j in batch),
             Jsonb({"verdicts": [{"idx": j.idx, "verdict": j.fact} for j in batch]}))).fetchone()
        for j in batch:
            j.fact_vid, j.fact_level = row["id"], row["level"]
            if j.fact == "supported" and row["level"] >= int(settings.verify_min_level):
                j.disposition = "outside"


def _persist(conn: psycopg.Connection, retrieval: Retrieval, outside: bool, gen_run_id: int | None,
             verification_id: int | None, refused: bool, reason: str | None, judged: list[Judged],
             category: str | None, lesson: Lesson | None = None) -> int:
    aid = conn.execute(
        """INSERT INTO answers (retrieval_id, generator_run_id, verification_id, outside_knowledge_enabled,
                                refused, refusal_reason, category, lesson, repair_run_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (retrieval.id, gen_run_id, verification_id, outside, refused, reason, category,
         Jsonb(lesson.model_dump(mode="json")) if lesson else None, lesson.repair_run_id if lesson else None)).fetchone()["id"]
    origins = {r["id"]: r["origin"] for r in conn.execute(
        "SELECT id, origin FROM content_units WHERE id = ANY(%s)", ([u for j in judged for u in j.cited],)).fetchall()}
    for j in judged:
        conn.execute(
            "INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, verdict, disposition, section,"
            " enrichment_verdict, enrichment_verification_id, shown_text) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (aid, j.idx, j.text, j.proposed, j.verdict, j.disposition, j.section, j.fact, j.fact_vid,
             j.shown if j.disposition != "dropped" else None))
        if j.disposition == "outside":
            continue                                      # outside claims carry no citations
        for u in j.cited:
            conn.execute(
                "INSERT INTO claim_citations (answer_id, claim_idx, unit_id, unit_origin, supported)"
                " VALUES (%s, %s, %s, %s, %s)",
                (aid, j.idx, u, origins[u], j.disposition == "source" and u in j.supporting))
    return aid


def _refuse(conn, retrieval: Retrieval, outside: bool, reason: str, gen_run_id: int | None,
            verification_id: int | None, level: int | None, judged: list[Judged], category: str | None) -> Answer:
    aid = _persist(conn, retrieval, outside, gen_run_id, verification_id, True, reason, judged, category)
    nearest = [] if category == "off_topic" else retrieval.nearest     # nothing of the course is near an off-topic question
    cites = build_citations(conn, nearest)
    return Answer(answer_id=aid, refused=True, refusal_reason=reason, outside_knowledge_enabled=outside,
                  category=category, verification_level=VerificationLevel(level or 0),
                  nearest=[cites[u] for u in nearest if u in cites])


def _diagrams(conn: psycopg.Connection, retrieval: Retrieval, cited: list[int]) -> list[int]:
    """Course figures to show with the answer, best first: figure units of the retrieved set that have a stored image
    and are cited, are exact-term evidence, or share an accepted concept with a cited unit. Chosen by code from
    stored units only; the model never names or draws a figure."""
    if not cited:
        return []
    rows = conn.execute(
        """SELECT c.id FROM content_units c JOIN source_artifacts a ON a.unit_id = c.id
           WHERE c.id = ANY(%(final)s) AND c.modality = 'figure'
                 AND (c.id = ANY(%(cited)s) OR c.id = ANY(%(strong)s) OR EXISTS (
                      SELECT 1 FROM unit_concepts x JOIN unit_concepts y ON y.concept_id = x.concept_id
                      WHERE x.unit_id = c.id AND y.unit_id = ANY(%(cited)s) AND x.status = 'accepted'
                            AND y.status = 'accepted' AND x.taxonomy_version_id =
                                (SELECT taxonomy_version_id FROM retrievals WHERE id = %(rid)s)))""",
        {"final": list(retrieval.unit_ids), "cited": cited, "strong": retrieval.strong, "rid": retrieval.id}).fetchall()
    found = {r["id"] for r in rows}
    return [u.unit_id for u in retrieval.units if u.unit_id in found]


# --- tutor lessons (SPEC §8.2) -------------------------------------------------------------------------------------

def _same(text: str) -> str:
    """Case and spacing only: punctuation is meaning in a formula."""
    return " ".join(text.split()).casefold()


def _bare(latex: str) -> str:
    """Raw LaTeX without the delimiters a model may add although the field is already math."""
    t = latex.strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if len(t) > len(a) + len(b) and t.startswith(a) and t.endswith(b):
            return t[len(a):-len(b)].strip()
    return t


def _settle_math(models: Models, eqs: list[DraftMath]) -> list[tuple[str | None, str, int | None]]:
    """(latex or None, status, repair run id) per equation. KaTeX decides; an invalid formula gets one repair run
    that sees nothing but that formula; still invalid means no LaTeX is shown, only the explanation."""
    if not eqs:
        return []
    clean = [_bare(m.latex) for m in eqs]
    try:
        errors = models.math.errors([(c, m.mode == "display") for c, m in zip(clean, eqs, strict=True)])
    except MathUnavailable as e:
        log.warning("equations not validated (the browser validates them): %s", e)
        return [(c or None, "unchecked" if c else "fallback", None) for c in clean]
    out: list[tuple[str | None, str, int | None]] = []
    for m, latex, err in zip(eqs, clean, errors, strict=True):
        if not latex:                                     # nothing to parse and nothing to fix
            out.append((None, "fallback", None))
            continue
        if err is None:
            out.append((latex, "valid", None))
            continue
        fixed, run_id = None, None
        try:
            done = models.complete("gen", "repair_equation", {
                "latex": latex, "error": err, "explanation": m.explanation,
                "symbols": "; ".join(f"{s.symbol}: {s.meaning}" for s in m.symbols) or "(none)"}, RepairedMath)
            run_id, candidate = done.run_id, _bare(done.output.latex)
            if candidate and models.math.errors([(candidate, m.mode == "display")])[0] is None:
                fixed = candidate
        except (LLMError, MathUnavailable) as e:
            log.warning("equation repair failed, explanation shown instead: %s", e)
        out.append((fixed, "repaired" if fixed else "fallback", run_id))
    return out


def _math_text(m: DraftMath, latex: str | None) -> str:
    """The equation as one checkable claim: what the verifier judges, what is stored and what history carries."""
    symbols = "; ".join(f"${s.symbol}$ is {s.meaning}" for s in m.symbols)
    return " ".join(p for p in (f"$${latex}$$" if latex else "", m.explanation, f"Here {symbols}." if symbols else "") if p)


def _walk_text(d: DraftDiagram) -> str:
    parts = ["; ".join(f"{c.label}: {c.role}" for c in d.components), " ".join(d.flow), d.takeaway]
    return " ".join(p for p in parts if p.strip())


def _figures(conn: psycopg.Connection, retrieval: Retrieval) -> dict[int, dict]:
    """Figures a lesson may walk through: figure units of the retrieved set with a stored image, each with the course
    text of its own page, slide or video segment. Read from stored rows; the model only ever picks an id from here."""
    rows = conn.execute(
        """SELECT c.id, c.text, s.filename, s.kind, c.page, c.t_start,
                  coalesce((SELECT jsonb_agg(jsonb_build_array(x.id, x.text) ORDER BY x.order_idx)
                            FROM (SELECT o.id, o.text, o.order_idx FROM content_units o
                                  WHERE o.source_id = c.source_id AND o.origin = 'source' AND o.retired_at IS NULL
                                        AND (o.page = c.page OR o.id = c.parent_unit_id)
                                  ORDER BY o.order_idx LIMIT %s) x), '[]') AS context
           FROM content_units c JOIN sources s ON s.id = c.source_id JOIN source_artifacts a ON a.unit_id = c.id
           WHERE c.id = ANY(%s) AND c.modality = 'figure'""", (CONTEXT_UNITS, list(retrieval.unit_ids))).fetchall()
    found = {r["id"]: r for r in rows}
    return {u.unit_id: found[u.unit_id] for u in retrieval.units if u.unit_id in found}


def _figure_list(figures: dict[int, dict]) -> str:
    out = []
    for f in figures.values():
        where = f"at {f['t_start']:.0f} s" if f["page"] is None else f"{'slide' if f['kind'] == 'pptx' else 'page'} {f['page']}"
        around = " ".join(t for _, t in f["context"]) or "(none)"
        out.append(f"[F{f['id']}] {f['filename']} {where}\nDescription of the image: {f['text']}\nCourse text around it: {around}")
    return "\n\n".join(out) or "(none)"


def _flatten(models: Models, lesson: DraftLesson, grounded: bool, allowed: set[int], figures: dict[int, dict]) -> list[Judged]:
    """Every point, equation and walkthrough of the lesson as one claim, in reading order."""
    def cited(kind: str, ids: list[int]) -> list[int]:
        return [u for u in dict.fromkeys(ids) if u in allowed] if kind == "source" else []

    settled = iter(_settle_math(models, lesson.equations))
    judged: list[Judged] = []
    for part in SECTIONS:
        for item in getattr(lesson, part):
            idx = len(judged)
            if isinstance(item, DraftMath):
                latex, status, run_id = next(settled)
                kind = item.kind if grounded else "outside"
                judged.append(Judged(idx, _math_text(item, latex), kind, cited(kind, item.citation_ids), section=part,
                                     math=MathBlock(claim=idx, latex=latex, mode=item.mode, explanation=item.explanation,
                                                    symbols=item.symbols, status=status, repair_run_id=run_id)))
            elif isinstance(item, DraftDiagram):
                fig = figures.get(item.figure_unit_id)
                # ponytail: only a word-for-word copy of the image description is refused here; a paraphrase that adds
                # nothing is the prompt's job and is counted in the real-model review (NEEDED I6).
                usable = (fig is not None and item.components and item.takeaway.strip()
                          and _same(item.takeaway) not in _same(fig["text"]) and _same(fig["text"]) not in _same(_walk_text(item)))
                judged.append(Judged(idx, _walk_text(item) or "(empty walkthrough)", "source",
                                     [fig["id"], *(u for u, _ in fig["context"])] if usable else [],
                                     section=part, source_only=True, walk=item))
            else:
                kind = item.kind if grounded else "outside"
                judged.append(Judged(idx, item.text, kind, cited(kind, item.citation_ids), section=part))
    return judged


def _repair(models: Models, settings: Settings, conn: psycopg.Connection, judged: list[Judged], texts: dict[int, str],
            question: str, passages: str) -> tuple[int | None, set[str]]:
    """Reword the prose parts that lost a claim, from their accepted claims only (SPEC §8.2). Returns the repair run
    and the parts whose text changed. One text per accepted claim, so each rewording keeps its claim's provenance; a
    changed text must keep the claim's numbers and formulas and pass the same check again (course claims against
    their own citations, general knowledge through the enrichment check). Anything else keeps the accepted text."""
    damaged = [p for p in SECTIONS if any(j.section == p and j.disposition == "dropped" for j in judged)]
    keep = [j for j in judged if j.section in damaged and j.disposition != "dropped" and not j.math and not j.walk]
    if not keep:
        return None, set()
    listing = "\n\n".join(
        f"Part: {p} ({sum(j.section == p and j.disposition == 'dropped' for j in judged)} removed)\n"
        + "\n".join(f"[{j.idx}] {j.text}" for j in keep if j.section == p)
        for p in damaged if any(j.section == p for j in keep))
    try:
        done = models.complete("gen", "repair_lesson", {"sections": listing}, RepairedLesson)
    except LLMError as e:
        log.warning("lesson repair failed, accepted claims shown as written: %s", e)
        return None, set()
    new = {p.idx: p.text.strip() for p in done.output.parts}
    if len(new) != len(done.output.parts) or set(new) != {j.idx for j in keep}:
        log.warning("lesson repair ignored: it must return exactly one text per accepted claim")
        return done.run_id, set()

    def faithful(j: Judged) -> bool:
        t = new[j.idx]
        return bool(t) and not re.search(r"\[U\d+\]", t) and _numbers(t) == _numbers(j.text) \
            and sorted(re.findall(r"[$\\]\w*", t)) == sorted(re.findall(r"[$\\]\w*", j.text))
    changed = [Judged(j.idx, new[j.idx], j.disposition, j.supporting) for j in keep if new[j.idx] != j.text and faithful(j)]
    course = [c for c in changed if c.proposed == "source"]
    size = max(1, settings.claim_verify_batch_size)
    for i in range(0, len(course), size):
        batch = course[i:i + size]
        _, level = _judge_batch(models, settings, conn, batch, texts, done.run_id, done.model_id)
        for c in batch:
            if c.verdict == "supported" and level is not None and level >= int(settings.verify_min_level):
                c.disposition = "source"
    _check_enrichment(models, settings, conn, [c for c in changed if c.proposed == "outside"], question, passages,
                      done.run_id, done.model_id)
    accepted = {c.idx: c.text for c in changed if c.disposition == c.proposed}
    for j in keep:
        j.shown = accepted.get(j.idx)
    return done.run_id, {j.section for j in keep if j.shown}


def _lesson(judged: list[Judged], cites: dict[int, Citation], repaired: set[str], repair_run_id: int | None) -> Lesson:
    """The shown structure: per part, runs of same-provenance claims, equations and walkthroughs. Claim numbers are
    positions in Answer.claims. A part with nothing shown is left out."""
    shown = [j for j in judged if j.disposition != "dropped"]
    sections = []
    for part in SECTIONS:
        sec = LessonSection(type=part, repaired=part in repaired)
        for n, j in enumerate(shown):
            if j.section != part:
                continue
            if j.math:
                sec.equations.append(j.math.model_copy(update={"claim": n}))
            elif j.walk:
                if j.walk.figure_unit_id in cites:
                    sec.diagrams.append(DiagramWalkthrough(claim=n, figure=cites[j.walk.figure_unit_id],
                                                           components=j.walk.components, flow=j.walk.flow, takeaway=j.walk.takeaway))
            elif sec.blocks and sec.blocks[-1].kind == j.disposition:
                sec.blocks[-1].claims.append(n)
            else:
                sec.blocks.append(LessonBlock(kind=j.disposition, claims=[n]))
        if sec.blocks or sec.equations or sec.diagrams:
            sections.append(sec)
    return Lesson(sections=sections, repair_run_id=repair_run_id)


# Brief and detailed answers (POST /chat `response_mode`). The rules go to the model with the question; a brief lesson
# is then cut to BRIEF_PARTS by code, so it stays an overview even when the model writes more.
MODE_RULES = {
    "brief": ("Brief = an overview for a student who wants the gist quickly. Use only these parts: direct_answer (the core "
              "idea in two or three short sentences), core_explanation (at most three key ideas, one sentence each), at most "
              "one short example or one formula when the idea cannot be understood without it, and at most one "
              "next_topics item. Leave every other part empty: no derivations, no figure walkthroughs, no comparisons, "
              "limitations or common confusions."),
    "deep": ("Detailed = a complete lesson for a student who wants to understand the topic fully. Use every part the "
             "passages and figures support, in reading order: the direct answer; intuition (an everyday picture or "
             "analogy); core_explanation from first principles, defining every term; working_steps for any procedure, "
             "algorithm or derivation, one step per point; at least one fully worked example, with numbers when the "
             "material allows; every relevant formula with all its symbols; a diagram walkthrough when a listed figure "
             "fits; comparisons with neighbouring ideas; limitations; common confusions; exam_summary; next_topics. "
             "Explain every step in full and do not shorten."),
}
BRIEF_PARTS = {"direct_answer": 3, "prerequisite_bridge": 1, "core_explanation": 3, "examples": 1, "equations": 1,
               "next_topics": 1}
BRIEF_CLAIMS = 5                                       # strict (course-only) chat: claims of a brief answer


def fit_mode(lesson: DraftLesson, response_mode: str) -> DraftLesson:
    """A brief lesson keeps only BRIEF_PARTS, each cut to its count; a detailed lesson is kept whole."""
    if response_mode != "brief":
        return lesson
    return lesson.model_copy(update={part: getattr(lesson, part)[:BRIEF_PARTS.get(part, 0)] for part in SECTIONS})


def answer(conn: psycopg.Connection, models: Models, settings: Settings, question: str, retrieval: Retrieval,
           history: list[tuple[str, str]] | None = None, *, learner_context: str = "(not supplied)",
           response_mode: str = "deep") -> Answer:
    cat = retrieval.category                              # set by an enriched retrieval; None = strict course-only
    outside = cat is not None or settings.allow_outside_knowledge
    grounded = cat != "course_related"                    # course_related: general knowledge only, no passages
    if cat == "off_topic" or (grounded and not retrieval.sufficient):
        return _refuse(conn, retrieval, outside, "insufficient_evidence", None, None, None, [], cat)

    passages = "\n\n".join(f"[U{u.unit_id}] {retrieval.texts[u.unit_id]}" for u in retrieval.units)
    hist = "\n".join(f"{role}: {text}" for role, text in (history or [])) or "(none)"
    allowed = retrieval.unit_ids
    texts = dict(retrieval.texts)
    if cat is None:
        gen = models.complete("gen", "answer", {
            "question": question, "passages": passages, "history": hist,
            "outside_rule": _outside_rule(settings.allow_outside_knowledge)}, DraftAnswer)
        if response_mode == "brief":
            gen.output.claims = gen.output.claims[:BRIEF_CLAIMS]
        judged = [Judged(i, c.text, c.kind, [u for u in dict.fromkeys(c.citation_ids) if u in allowed] if c.kind == "source" else [],
                         section=" ".join(c.section.split())[:SECTION_CHARS]) for i, c in enumerate(gen.output.claims)]
    else:
        figures = _figures(conn, retrieval) if grounded else {}
        gen = models.complete("gen", "tutor_answer", {
            "question": question, "passages": passages if grounded else "(none)", "history": hist,
            "policy": POLICY[cat], "figures": _figure_list(figures), "learner_context": learner_context,
            "response_mode": response_mode, "mode_rules": MODE_RULES.get(response_mode, MODE_RULES["deep"])}, DraftLesson)
        judged = _flatten(models, fit_mode(gen.output, response_mode), grounded, allowed, figures)
        texts.update({u: t for f in figures.values() for u, t in f["context"]})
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
        vid, level = _judge_batch(models, settings, conn, to_verify[i:i + batch_size], texts, gen.run_id, gen.model_id)
        if level is not None and (min_level is None or level < min_level):
            verification_id, min_level = vid, level

    for j in judged:
        if j.verdict == "supported":
            j.disposition = "source"
        elif outside and j.verdict != "contradicted" and not j.source_only:   # the course says the opposite: never shown as knowledge
            j.disposition = "outside"

    if min_level is not None and min_level < int(settings.verify_min_level):
        for j in judged:
            j.disposition = "dropped"
        return _refuse(conn, retrieval, outside, "no_supported_claims", gen.run_id, verification_id, min_level, judged, cat)
    if cat is not None:                                   # enriched: general knowledge is shown only when fact-checked
        # ponytail: only a word-for-word repeat of a shown block is removed here; a paraphrase of course material in an
        # "outside" block is the prompt's job (tutor_answer) and is counted in the real-model review (NEEDED I6).
        seen = {_same(j.text) for j in judged if j.disposition == "source"}
        for j in judged:
            if j.disposition == "outside":
                if _same(j.text) in seen:
                    j.disposition = "dropped"
                seen.add(_same(j.text))
        _check_enrichment(models, settings, conn, [j for j in judged if j.disposition == "outside"], question,
                          passages if grounded else "(none)", gen.run_id, gen.model_id)
    if not any(j.disposition == "source" for j in judged):
        if cat is None or not any(j.disposition == "outside" for j in judged):
            return _refuse(conn, retrieval, outside, "no_supported_claims", gen.run_id, verification_id, min_level,
                           judged, cat)
        cat = "course_related"                            # nothing of the course backs the answer: say so

    repair_run_id, repaired = (_repair(models, settings, conn, judged, texts, question, passages if grounded else "(none)")
                               if cat is not None else (None, set()))
    shown = [j for j in judged if j.disposition in ("source", "outside")]
    cited_ids = list(dict.fromkeys(u for j in shown if j.disposition == "source" for u in j.supporting))
    figures = _diagrams(conn, retrieval, cited_ids) if cat is not None else []
    cites = build_citations(conn, [*cited_ids, *figures, *(j.walk.figure_unit_id for j in shown if j.walk)])
    lesson = _lesson(judged, cites, repaired, repair_run_id) if cat is not None else None
    aid = _persist(conn, retrieval, outside, gen.run_id, verification_id, False, None, judged, cat, lesson)
    return Answer(
        answer_id=aid, outside_knowledge_enabled=outside, category=cat,
        verification_level=VerificationLevel(min_level or 0),
        claims=[Claim(text=j.shown or j.text, kind=j.disposition, section=j.section,
                      citation_ids=j.supporting if j.disposition == "source" else [],
                      verification_level=VerificationLevel((min_level if j.disposition == "source" else j.fact_level) or 0))
                for j in shown],
        citations=[cites[u] for u in cited_ids if u in cites], diagrams=[cites[u] for u in figures if u in cites],
        lesson=lesson)
