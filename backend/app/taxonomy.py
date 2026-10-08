"""Versioned concept taxonomy build. SPEC §6.1, §6.2. Migration and activation: taxonomy_migration.py.

start_build() creates the next `building` version and its `build_taxonomy` job in the caller's
transaction. The handler then runs the whole pipeline in memory (model calls commit their own
`model_runs` rows) and writes the version in ONE fenced transaction that also marks it `candidate`,
enqueues `activate_taxonomy` and finishes the job. A failed or abandoned attempt therefore leaves no
partial rows, a retry starts from scratch (model runs are reused by input hash; verifier runs only
within the same job), and the active version keeps serving throughout. A model failure that escapes a
step fails the attempt with a TaxonomyError naming the step, role, model, prompt and cause.

Steps: extract (gen) -> canonicalize (embed + agglomerative clustering + gen) -> size check
(advisory) -> topics (gen) -> tags -> prerequisites (structural + semantic + LLM candidates, evidence
packs, batched cross-model verification, cycle handling). No step forces a target: too few or too many
concepts become warnings, and a unit that matches no concept stays untagged or needs review.
"""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import psycopg
from psycopg import errors
from psycopg.types.json import Jsonb

from app import courses, jobs
from app.config import Settings
from app.llm import InvalidOutput, LLMError, Models, vec_literal
from app.models import (
    CanonicalConcept,
    EdgeVerdicts,
    PrereqProposals,
    TopicGroups,
    UnitConcepts,
)
from app.retrieval import get_threshold
from app.worker import Handler, JobContext

log = logging.getLogger("taxonomy")

MIN_WORDS = 30              # shorter non-figure units are not sent to extraction
MAX_UNIT_CHARS = 6000
SEMANTIC_TOP_K = 8          # semantic candidates per concept
PACK_SIZE = 4               # evidence units per candidate edge
PACK_MENTIONS = PACK_SIZE - 1
UNIT_EXCERPT = 1200         # characters of an evidence unit shown to the verifier
MIN_FORM_CHARS = 3          # names/aliases shorter than this are not searched for in text
ROLE_RANK = {"definition": 0, "derivation": 1, "example": 2, "figure": 3, "mention": 4}
BUILD_PROMPTS = ("extract_concepts", "canonicalize", "group_topics", "propose_prereqs", "verify_prereqs")


class TaxonomyError(RuntimeError):
    """The build cannot produce a usable version (for example no concept was extracted)."""


class TaxonomyBusy(TaxonomyError):
    """A version is already being built or waits for activation."""


def norm(name: str) -> str:
    return " ".join(name.casefold().split())


def _form_pattern(forms: list[str]) -> re.Pattern | None:
    forms = [f for f in dict.fromkeys(forms) if len(f.strip()) >= MIN_FORM_CHARS]
    if not forms:
        return None
    return re.compile("|".join(rf"(?<!\w){re.escape(f.strip())}(?!\w)" for f in forms), re.I)


# --- Start a build -----------------------------------------------------------------------------

def check_thresholds(conn: psycopg.Connection, settings: Settings, models: Models) -> dict[str, dict]:
    """The calibrated (or allowed provisional) rows the build uses. Raises ThresholdMissing."""
    embed, verify = models.model_id("embed"), models.model_id("verify")
    return {"cluster_distance": get_threshold(conn, settings, "cluster_distance", embed),
            "tag_min_cosine": get_threshold(conn, settings, "tag_min_cosine", embed),
            "edge_confidence": get_threshold(conn, settings, "edge_confidence", verify)}


def start_build(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int,
                reason: str) -> tuple[dict, dict]:
    """Create the next `building` version and queue its build job; returns (version, job).

    Runs in the caller's transaction and takes the course row lock. If a build job is already
    queued or running, returns that one. Raises TaxonomyBusy if a version is pending without a job
    (a dead build waiting for retry, or a candidate waiting for activation).
    """
    course = courses.get_course(conn, course_id, lock=True)
    key = f"build_taxonomy:course:{course_id}"
    active = conn.execute("SELECT * FROM jobs WHERE dedupe_key = %s AND status IN ('queued', 'running')",
                          (key,)).fetchone()
    if active:
        return conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s",
                            (active["taxonomy_version_id"],)).fetchone(), active
    pending = conn.execute("SELECT version, status FROM taxonomy_versions WHERE course_id = %s"
                           " AND status IN ('building', 'candidate')", (course_id,)).fetchone()
    if pending:
        raise TaxonomyBusy(f"taxonomy version {pending['version']} is {pending['status']}; "
                           "retry or finish it before starting another build")
    number = conn.execute("SELECT coalesce(max(version), 0) + 1 AS n FROM taxonomy_versions WHERE course_id = %s",
                          (course_id,)).fetchone()["n"]
    config = {"models": {r: models.model_id(r) for r in ("gen", "verify", "embed")},
              "prompts": {n: settings.prompt_versions[n] for n in BUILD_PROMPTS}, "reason": reason}
    version = conn.execute(
        """INSERT INTO taxonomy_versions (course_id, version, parent_version_id, config)
           VALUES (%s, %s, %s, %s) RETURNING *""",
        (course_id, number, course["active_taxonomy_version_id"], Jsonb(config))).fetchone()
    job, _ = jobs.enqueue(conn, "build_taxonomy", course_id, key, taxonomy_version_id=version["id"],
                          max_attempts=settings.job_max_attempts)
    return version, job


def needs_crosslink(conn: psycopg.Connection, course_id: int) -> bool:
    """A ready video with keyframe descriptions and a ready PDF/slide source with units: there is something to link."""
    return conn.execute(
        """SELECT EXISTS (SELECT 1 FROM content_units k JOIN sources s ON s.id = k.source_id
                          WHERE k.course_id = %(c)s AND k.origin = 'derived' AND k.t_start IS NOT NULL
                                AND k.retired_at IS NULL AND s.state = 'ready')
              AND EXISTS (SELECT 1 FROM content_units p JOIN sources s ON s.id = p.source_id
                          WHERE p.course_id = %(c)s AND p.page IS NOT NULL AND p.retired_at IS NULL
                                AND s.state = 'ready' AND s.kind IN ('pdf', 'pptx')) AS n""", {"c": course_id}
    ).fetchone()["n"]


def after_source_ready(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int,
                       job_id: int | None, source_id: int | None = None) -> None:
    """Pipeline step after `ingest_source` (SPEC §5.0). Runs in the ingest job's final transaction.
    With a video and page/slide material to link, queue `crosslink` (it advances the course when it finishes);
    otherwise advance now."""
    if needs_crosslink(conn, course_id):
        jobs.enqueue(conn, "crosslink", course_id, f"crosslink:course:{course_id}:source:{source_id}",
                     max_attempts=settings.job_max_attempts)
        return
    advance_after_ingest(conn, settings, models, course_id, job_id)


def advance_after_ingest(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int,
                         job_id: int | None) -> None:
    """After all pending sources finish, build or refresh the taxonomy.

    Runs under the course lock so simultaneous uploads cannot each start a build. Sources that finish during an
    existing build are picked up by taxonomy_migration.catch_up after activation.
    """
    course = courses.get_course(conn, course_id, lock=True)
    if course["state"] not in ("ingesting", "ready"):
        return
    if conn.execute("SELECT 1 FROM sources WHERE course_id = %s AND state IN ('queued', 'processing') LIMIT 1",
                    (course_id,)).fetchone():
        return
    if course["state"] == "ingesting":
        courses.transition(conn, course_id, "building_taxonomy", "sources_ready", from_state="ingesting", job_id=job_id)
        start_build(conn, settings, models, course_id, "first_build")
    else:
        start_build(conn, settings, models, course_id, "new_sources")
        courses.transition(conn, course_id, "updating", "new_sources_ready", from_state="ready", job_id=job_id)


# --- In-memory build state -------------------------------------------------------------------------

@dataclass
class Mention:
    unit_id: int
    name: str
    definition: str
    role: str

    @property
    def text(self) -> str:
        return f"{self.name}: {self.definition}"


@dataclass
class Concept:
    key: int                          # index in concept order
    name: str
    definition: str
    aliases: list[str]
    order: int                        # min position of a unit that mentions it
    vector: np.ndarray
    run_id: int | None                # canonicalization run, None for a single-name cluster
    forms: list[str] = field(default_factory=list)   # name + aliases, for text search
    topic: int | None = None          # index into topics
    db_id: int | None = None


@dataclass
class Topic:
    name: str
    definition: str
    order: int
    members: list[int] = field(default_factory=list)
    db_id: int | None = None


@dataclass
class Tag:
    unit_id: int
    concept: int
    role: str
    cosine: float
    status: str
    weight: float


@dataclass
class Candidate:
    a: int                            # concept that first appears earlier
    b: int
    sources: set[str] = field(default_factory=set)
    gen_run: int | None = None        # proposal run, when an LLM proposed the pair
    pack: list[int] = field(default_factory=list)


@dataclass
class EdgeRow:
    src: int
    dst: int
    status: str
    sources: list[str]
    confidence: float | None = None
    reason: str | None = None
    batch: int | None = None          # index into verification batches
    evidence: list[int] = field(default_factory=list)


@dataclass
class Batch:
    gen_run: int | None
    verify_run: int
    verify_model: int
    passed: bool
    details: dict
    db_id: int | None = None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


def cluster(vectors: np.ndarray, distance: float) -> list[int]:
    """Agglomerative clustering, cosine distance, average linkage (UPGMA). The closest pair of clusters
    is merged while its distance is below `distance`. Ties go to the lowest indices, and labels are
    numbered by first member, so the result is deterministic."""
    n = len(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(norms == 0, 1.0, norms)
    dist = np.clip(1.0 - unit @ unit.T, 0.0, 2.0)
    np.fill_diagonal(dist, np.inf)
    size = np.ones(n)
    members: list[list[int] | None] = [[i] for i in range(n)]
    while True:
        flat = int(np.argmin(dist))
        i, j = divmod(flat, n)
        if not dist[i, j] < distance:
            break
        i, j = min(i, j), max(i, j)
        merged = (size[i] * dist[i] + size[j] * dist[j]) / (size[i] + size[j])   # Lance-Williams, average linkage
        dist[i, :], dist[:, i] = merged, merged
        dist[i, i] = np.inf
        dist[j, :], dist[:, j] = np.inf, np.inf
        size[i] += size[j]
        members[i] = sorted(members[i] + members[j])
        members[j] = None
    label: dict[int, int] = {}
    out = [0] * n
    for group in sorted((m for m in members if m), key=lambda m: m[0]):
        for k in group:
            out[k] = len(label)
        label[group[0]] = len(label)
    return out


# --- Build -----------------------------------------------------------------------------------------

@contextmanager
def _stage(name: str) -> Iterator[None]:
    try:
        yield
    except LLMError as e:
        raise TaxonomyError(f"taxonomy stage {name!r} failed: {e}") from e


def make_build_taxonomy(settings: Settings, models: Models) -> Handler:
    def build_taxonomy(ctx: JobContext) -> None:
        _build(ctx, settings, models)
    return build_taxonomy


def _load_units(conn: psycopg.Connection, course_id: int) -> list[dict]:
    """Eligible units in syllabus order: source upload order, then position."""
    return conn.execute(
        """SELECT c.id, c.modality, c.text, c.source_id FROM content_units c JOIN sources s ON s.id = c.source_id
           WHERE c.course_id = %s AND c.origin IN ('source', 'derived') AND c.retired_at IS NULL
                 AND s.state = 'ready' AND s.retired_at IS NULL
           ORDER BY s.id, c.order_idx, c.id""", (course_id,)).fetchall()


def _build(ctx: JobContext, settings: Settings, models: Models) -> None:
    job = ctx.job
    with ctx.pool.connection() as conn:
        version = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s", (job["taxonomy_version_id"],)).fetchone()
        if version is None or version["status"] != "building":
            log.warning("build job %s: version %s is not building; nothing to do", ctx.id, job["taxonomy_version_id"])
            with ctx.transaction() as c:
                ctx.finish(c)
            return
        units = _load_units(conn, job["course_id"])
        thresholds = check_thresholds(conn, settings, models)
    if not units:
        raise TaxonomyError("the course has no ingested units")
    tag_min = thresholds["tag_min_cosine"]["value"]
    edge_min = thresholds["edge_confidence"]["value"]
    warnings: list[str] = []

    # 1. Extract --------------------------------------------------------------------------------
    with _stage("extract concepts"):
        mentions, tagging = _extract(ctx, models, units)
    if not mentions:
        raise TaxonomyError("no concept was extracted from any unit")

    # 2. Canonicalize -------------------------------------------------------------------------------
    ctx.progress(0.55)
    with _stage("canonicalize"):
        concepts, vec_of = _canonicalize(ctx, models, units, mentions, thresholds["cluster_distance"]["value"], warnings)
    concept_of = {norm(f): c.key for c in concepts for f in c.forms}

    # 3. Size check (advisory) ------------------------------------------------------------------------
    lo, hi = settings.concept_count_range
    if not lo <= len(concepts) <= hi:
        warnings.append(f"concept count {len(concepts)} is outside the advisory range {lo}-{hi}")

    # 4. Topics ---------------------------------------------------------------------------------------
    ctx.progress(0.65)
    with _stage("group topics"):
        topics, topic_run = _topics(ctx, models, concepts, warnings)
    tlo, thi = settings.topic_count_range
    if not tlo <= len(topics) <= thi:
        warnings.append(f"topic count {len(topics)} is outside the advisory range {tlo}-{thi}")

    # 5. Tags (accepted / needs_review / untagged) ---------------------------------------------------------
    tags = _tag(mentions, concepts, concept_of, vec_of, tag_min)
    status_of = {uid: "tagged" if any(t.status == "accepted" for t in ts) else "needs_review"
                 for uid, ts in tags.items()}

    # 6. Prerequisites ----------------------------------------------------------------------------------
    ctx.progress(0.7)
    by_id = {u["id"]: u for u in units}
    with _stage("propose prerequisites"):
        cands, dropped = _candidates(ctx, models, concepts, topics, tags, by_id, warnings)
    ctx.progress(0.8)
    edges, batches = _verify(ctx, models, settings, concepts, cands, by_id, thresholds["edge_confidence"], edge_min,
                             warnings)

    # 7. Write the version atomically ------------------------------------------------------------------
    ctx.check_lease()
    stats = {"units": len(units), "tagged": sum(1 for s in status_of.values() if s == "tagged"),
             "needs_review": sum(1 for s in status_of.values() if s == "needs_review"),
             "concepts": len(concepts), "topics": len(topics), "dropped_proposals": dropped}
    stats["untagged"] = stats["units"] - stats["tagged"] - stats["needs_review"]
    with ctx.transaction() as conn:
        cur = conn.execute("SELECT status FROM taxonomy_versions WHERE id = %s FOR UPDATE", (version["id"],)).fetchone()
        if cur["status"] != "building":
            raise TaxonomyError(f"version {version['id']} is {cur['status']}, not building")
        _write(conn, models, version["id"], units, tagging, status_of, concepts, topics, topic_run, tags, edges, batches,
               thresholds)
        stats["accepted_edges"] = sum(1 for e in edges if e.status == "accepted")
        config = {"thresholds": {n: t["id"] for n, t in thresholds.items()},
                  "source_ids": sorted({u["source_id"] for u in units}), "stats": stats}
        conn.execute("UPDATE taxonomy_versions SET status = 'candidate', warnings = %s, config = config || %s"
                     " WHERE id = %s", (Jsonb(warnings), Jsonb(config), version["id"]))
        jobs.enqueue(conn, "activate_taxonomy", job["course_id"], f"activate_taxonomy:course:{job['course_id']}",
                     taxonomy_version_id=version["id"], max_attempts=settings.job_max_attempts)
        ctx.finish(conn)
    log.info("taxonomy version %s built: %s", version["id"], stats)


def _extract(ctx: JobContext, models: Models, units: list[dict]
             ) -> tuple[dict[int, list[Mention]], dict[int, tuple[int | None, str | None]]]:
    """Per unit: candidate concepts (gen, reused by input hash). tagging[unit] = (run id, reason if untagged)."""
    mentions: dict[int, list[Mention]] = {}
    tagging: dict[int, tuple[int | None, str | None]] = {}
    for i, u in enumerate(units):
        ctx.check_lease()
        if i % 5 == 0:
            ctx.progress(0.5 * i / len(units))
        if len(u["text"].split()) < MIN_WORDS and u["modality"] != "figure":
            tagging[u["id"]] = (None, "too_short")
            continue
        try:
            done = models.complete("gen", "extract_concepts",
                                   {"modality": u["modality"], "text": u["text"][:MAX_UNIT_CHARS]},
                                   UnitConcepts, job_id=ctx.id)
        except InvalidOutput:
            tagging[u["id"]] = (None, "extraction_invalid")   # fail closed: the unit stays untagged
            continue
        found: dict[str, Mention] = {}
        for c in done.output.concepts:
            name = " ".join(c.name.split())
            if not name:
                continue
            m = Mention(u["id"], name, c.definition.strip() or name, c.role)
            old = found.get(norm(name))
            if old is None or ROLE_RANK[m.role] < ROLE_RANK[old.role]:
                found[norm(name)] = m
        tagging[u["id"]] = (done.run_id, None if found else "no_concepts")
        if found:
            mentions[u["id"]] = list(found.values())
    return mentions, tagging


def _canonicalize(ctx: JobContext, models: Models, units: list[dict], mentions: dict[int, list[Mention]],
                  distance: float, warnings: list[str]) -> tuple[list[Concept], dict[str, np.ndarray]]:
    pos = {u["id"]: i for i, u in enumerate(units)}
    first: dict[str, Mention] = {}
    surface: dict[str, dict[str, int]] = {}
    where: dict[str, int] = {}
    for uid in sorted(mentions, key=pos.__getitem__):
        for m in mentions[uid]:
            k = norm(m.name)
            first.setdefault(k, m)
            surface.setdefault(k, {}).setdefault(m.name, 0)
            surface[k][m.name] += 1
            where.setdefault(k, pos[uid])
    keys = list(first)                                      # unique names in order of first appearance

    texts = list(dict.fromkeys(m.text for ms in mentions.values() for m in ms))
    vec_of = dict(zip(texts, (np.array(v, dtype=float) for v in models.embed(texts, job_id=ctx.id)), strict=True))
    labels = cluster(np.stack([vec_of[first[k].text] for k in keys]), distance)

    groups: dict[int, list[str]] = {}
    for k, lab in zip(keys, labels, strict=True):
        groups.setdefault(lab, []).append(k)
    drafts = []
    for members in groups.values():
        shown = {k: max(surface[k], key=lambda s: (surface[k][s], -list(surface[k]).index(s))) for k in members}
        ctx.check_lease()
        canon, run_id = members[0], None
        name, definition = shown[canon], first[canon].definition
        if len(members) > 1:
            listing = "\n".join(f"- {shown[k]}: {first[k].definition}" for k in members)
            try:
                done = models.complete("gen", "canonicalize", {"members": listing}, CanonicalConcept, job_id=ctx.id)
                pick = next((k for k in members if k == norm(done.output.name)), None)
                if pick is None:
                    raise InvalidOutput(f"canonical name {done.output.name!r} is not one of the members")
                canon, run_id = pick, done.run_id
                name, definition = shown[pick], done.output.definition.strip() or first[pick].definition
            except InvalidOutput as e:
                warnings.append(f"canonical name fallback for cluster of {[shown[k] for k in members]}: {e}")
                canon = max(members, key=lambda k: (sum(surface[k].values()), -members.index(k)))
                name, definition = shown[canon], first[canon].definition
        aliases = list(dict.fromkeys(s for k in members for s in surface[k] if norm(s) != norm(name)))
        drafts.append((min(where[k] for k in members), name, definition, aliases, run_id, members))

    drafts.sort(key=lambda d: (d[0], d[1]))
    canon_texts = [f"{d[1]}: {d[2]}" for d in drafts]
    missing = [t for t in dict.fromkeys(canon_texts) if t not in vec_of]
    if missing:
        vec_of.update(zip(missing, (np.array(v, dtype=float) for v in models.embed(missing, job_id=ctx.id)),
                          strict=True))
    # forms = every name that resolves to the concept (canonical name, aliases, member names)
    concepts = [Concept(i, d[1], d[2], d[3], d[0], vec_of[canon_texts[i]], d[4],
                        forms=list(dict.fromkeys([d[1], *d[3], *(first[k].name for k in d[5])])))
                for i, d in enumerate(drafts)]
    return concepts, vec_of


def _topics(ctx: JobContext, models: Models, concepts: list[Concept], warnings: list[str]
            ) -> tuple[list[Topic], int | None]:
    listing = "\n".join(f"{c.order}. {c.name}: {c.definition}" for c in concepts)
    run_id = None
    groups: list[tuple[str, str, list[str]]] = []
    try:
        done = models.complete("gen", "group_topics", {"concepts": listing}, TopicGroups, job_id=ctx.id)
        run_id = done.run_id
        groups = [(t.name.strip(), t.definition.strip(), t.concepts) for t in done.output.topics if t.name.strip()]
    except InvalidOutput as e:
        warnings.append(f"topic grouping failed ({e}); all concepts are in one topic")
    by_name = {norm(c.name): c for c in concepts}
    topics: list[Topic] = []
    unknown = 0
    for name, definition, members in groups:
        t = Topic(name, definition, 0)
        for m in members:
            c = by_name.get(norm(m))
            if c is None:
                unknown += 1
            elif c.topic is None:
                c.topic = len(topics)
                t.members.append(c.key)
        if t.members:
            topics.append(t)
    if unknown:
        warnings.append(f"topic grouping named {unknown} unknown concept(s); ignored")
    leftover = [c for c in concepts if c.topic is None]
    if leftover:
        if groups:
            warnings.append(f"{len(leftover)} concept(s) were not assigned to a topic by the model")
        topics.append(Topic("Uncategorized" if groups else "Course material", "", 0, [c.key for c in leftover]))
        for c in leftover:
            c.topic = len(topics) - 1
    taken = {norm(c.name) for c in concepts}
    for t in topics:
        t.order = min(concepts[k].order for k in t.members)
    topics.sort(key=lambda t: (t.order, t.name))
    for i, t in enumerate(topics):
        for k in t.members:
            concepts[k].topic = i
        n = t.name
        while norm(n) in taken:                              # concept and topic names share one namespace
            n += " (topic)" if not n.endswith("(topic)") else " 2"
        t.name = n
        taken.add(norm(n))
    return topics, run_id


def _tag(mentions: dict[int, list[Mention]], concepts: list[Concept], concept_of: dict[str, int],
         vec_of: dict[str, np.ndarray], tag_min: float) -> dict[int, list[Tag]]:
    """Map each unit's candidates to canonical concepts. Accepted if the candidate is close enough to the
    canonical concept; otherwise needs_review. No unit is ever tagged with its merely nearest concept."""
    out: dict[int, list[Tag]] = {}
    for uid, ms in mentions.items():
        best: dict[int, tuple[float, str, str]] = {}
        for m in ms:
            k = concept_of[norm(m.name)]
            cos = cosine(vec_of[m.text], concepts[k].vector)
            cur = best.get(k)
            if cur is None or (cos, -ROLE_RANK[m.role]) > (cur[0], -ROLE_RANK[cur[1]]):
                best[k] = (cos, m.role, m.name)
        accepted = [k for k, (cos, _, _) in best.items() if cos >= tag_min]
        out[uid] = [Tag(uid, k, role, cos, "accepted" if k in accepted else "needs_review",
                        1.0 / len(accepted) if k in accepted else 1.0 / len(best))
                    for k, (cos, role, _) in sorted(best.items())]
    return out


# --- Prerequisites ----------------------------------------------------------------------------------

def _candidates(ctx: JobContext, models: Models, concepts: list[Concept], topics: list[Topic],
                tags: dict[int, list[Tag]], by_id: dict[int, dict], warnings: list[str]
                ) -> tuple[dict[frozenset, Candidate], int]:
    cands: dict[frozenset, Candidate] = {}

    def add(x: int, y: int, source: str, gen_run: int | None = None) -> Candidate | None:
        if x == y:
            return None
        a, b = (x, y) if x < y else (y, x)                   # concept keys follow syllabus order
        c = cands.setdefault(frozenset((a, b)), Candidate(a, b))
        c.sources.add(source)
        if gen_run is not None and c.gen_run is None:
            c.gen_run = gen_run
        return c

    accepted: dict[int, list[Tag]] = {}                      # concept -> accepted tags, syllabus order
    for ts in tags.values():
        for t in ts:
            if t.status == "accepted":
                accepted.setdefault(t.concept, []).append(t)
    unit_pos = {uid: i for i, uid in enumerate(by_id)}
    for ts in accepted.values():
        ts.sort(key=lambda t: unit_pos[t.unit_id])
    pattern = {c.key: _form_pattern(c.forms) for c in concepts}

    # structural: A first appears before B and A is named in B's defining text, or A defines what B works with
    for b in concepts:
        defining = [(t, by_id[t.unit_id]["text"]) for t in accepted.get(b.key, []) if t.role in ("definition", "derivation")]
        working = {t.unit_id for t in accepted.get(b.key, []) if t.role in ("derivation", "example")}
        for a in concepts[:b.key]:
            pat = pattern[a.key]
            named = bool(pat) and any(pat.search(text) for _, text in defining)
            defines = any(t.role == "definition" and t.unit_id in working for t in accepted.get(a.key, []))
            if named or defines:
                add(a.key, b.key, "structural")

    # semantic: nearest concepts by embedding
    if len(concepts) > 1:
        mat = np.stack([c.vector for c in concepts])
        mat = mat / np.where(np.linalg.norm(mat, axis=1, keepdims=True) == 0, 1, np.linalg.norm(mat, axis=1, keepdims=True))
        sims = mat @ mat.T
        for c in concepts:
            order = [j for j in np.argsort(-sims[c.key], kind="stable") if j != c.key][:SEMANTIC_TOP_K]
            for j in order:
                add(c.key, int(j), "semantic")

    # LLM proposals, one call per topic
    names = {norm(f): c.key for c in concepts for f in c.forms}
    dropped = 0
    for ti, t in enumerate(topics):
        ctx.check_lease()
        earlier = [concepts[k] for tt in topics[:ti] for k in tt.members]
        listing = "\n".join(f"{concepts[k].order}. {concepts[k].name}: {concepts[k].definition}" for k in t.members)
        try:
            done = models.complete("gen", "propose_prereqs", {
                "topic_concepts": listing, "earlier_concepts": "\n".join(c.name for c in earlier) or "(none)"},
                PrereqProposals, job_id=ctx.id)
        except InvalidOutput as e:
            warnings.append(f"prerequisite proposals for topic {t.name!r} failed: {e}")
            continue
        for item in done.output.items:
            p, d = names.get(norm(item.prerequisite)), names.get(norm(item.dependent))
            if p is None or d is None or p == d:
                dropped += 1
                log.info("dropped proposal %r -> %r: name does not match a concept or alias",
                         item.prerequisite, item.dependent)
                continue
            add(p, d, "llm", done.run_id)
    if dropped:
        warnings.append(f"{dropped} proposed prerequisite(s) named no known concept and were dropped")

    # evidence pack: A's definition unit, plus B's definition/derivation units that name A
    for c in cands.values():
        a_defs = [t.unit_id for t in accepted.get(c.a, []) if t.role == "definition"][:1]
        pat = pattern[c.a]
        b_mentions = [t.unit_id for t in accepted.get(c.b, [])
                      if t.role in ("definition", "derivation") and pat and pat.search(by_id[t.unit_id]["text"])]
        c.pack = list(dict.fromkeys([*a_defs, *b_mentions[:PACK_MENTIONS]]))[:PACK_SIZE]
    return cands, dropped


def _candidate_text(i: int, a: Concept, b: Concept, pack: list[int], by_id: dict[int, dict]) -> str:
    ev = "\n".join(f"[U{u}] {by_id[u]['text'][:UNIT_EXCERPT]}" for u in pack)
    return f"Candidate idx {i}:\nA: {a.name}: {a.definition}\nB: {b.name}: {b.definition}\nEvidence passages:\n{ev}"


def _verify(ctx: JobContext, models: Models, settings: Settings, concepts: list[Concept],
            cands: dict[frozenset, Candidate], by_id: dict[int, dict], threshold: dict, edge_min: float,
            warnings: list[str]) -> tuple[list[EdgeRow], list[Batch]]:
    rows: list[EdgeRow] = []
    batches: list[Batch] = []
    todo: list[Candidate] = []
    for c in sorted(cands.values(), key=lambda c: (c.a, c.b)):
        if c.pack:
            todo.append(c)
        else:                                                # no evidence: rejected without a model call
            rows.append(EdgeRow(c.a, c.b, "rejected", sorted(c.sources), reason="no_evidence_units"))
    # one verification row has one generator run: group by the proposal run, structural/semantic-only last
    todo.sort(key=lambda c: (c.gen_run is None, c.gen_run or 0, c.a, c.b))
    size = max(1, settings.edge_verify_batch_size)
    groups: list[list[Candidate]] = []
    for c in todo:
        if groups and groups[-1][0].gen_run == c.gen_run and len(groups[-1]) < size:
            groups[-1].append(c)
        else:
            groups.append([c])
    for gi, group in enumerate(groups):
        ctx.check_lease()
        ctx.progress(0.8 + 0.15 * gi / max(1, len(groups)))
        text = "\n\n".join(_candidate_text(i, concepts[c.a], concepts[c.b], c.pack, by_id) for i, c in enumerate(group))
        where = f"verify prerequisites, batch {gi + 1}/{len(groups)}"
        try:
            done = models.complete("verify", "verify_prereqs", {"candidates": text}, EdgeVerdicts, fresh=True,
                                   resume=True, job_id=ctx.id)
        except InvalidOutput as e:                           # fail closed: nothing from this batch is accepted
            rows += [EdgeRow(c.a, c.b, "rejected", sorted(c.sources), reason=f"verifier_invalid: {str(e)[:200]}")
                     for c in group]
            warnings.append(f"{where}: {len(group)} candidate edge(s) rejected, {e}")
            continue
        except LLMError as e:
            raise TaxonomyError(f"taxonomy stage {where!r} failed: {e}") from e
        seen: dict[int, list] = {}
        for v in done.output.verdicts:
            seen.setdefault(v.idx, []).append(v)
        ok = set(seen) == set(range(len(group))) and all(len(v) == 1 for v in seen.values())
        batches.append(Batch(group[0].gen_run, done.run_id, done.model_id, ok,
                             {"candidates": len(group), "threshold_id": threshold["id"],
                              "gen_run_id": group[0].gen_run}))
        bi = len(batches) - 1
        for i, c in enumerate(group):
            vs = seen.get(i, [])
            if len(vs) != 1:                                 # missing or duplicated verdict: fail closed
                rows.append(EdgeRow(c.a, c.b, "rejected", sorted(c.sources), batch=bi,
                                    reason="verdict missing" if not vs else "duplicate verdicts"))
                continue
            v = vs[0]
            cited = [u for u in dict.fromkeys(v.evidence_unit_ids) if u in c.pack]
            src, dst = (c.b, c.a) if v.relation == "b_prereq_of_a" else (c.a, c.b)
            row = EdgeRow(src, dst, "rejected", sorted(c.sources), v.confidence, v.reason[:500], bi, cited)
            if v.relation == "none":
                row.reason = v.reason[:500] or "relation none"
            elif v.confidence < edge_min:
                row.reason = f"confidence {v.confidence:.2f} below threshold {edge_min:.2f}"
            elif not cited:
                row.reason = "no cited evidence unit belongs to the candidate's pack"
            else:
                row.status = "accepted"
            rows.append(row)
    return rows, batches


# --- Persist ---------------------------------------------------------------------------------------

def _cycle_path(adj: dict[int, list[int]], start: int, goal: int) -> list[int] | None:
    """Path start -> goal over accepted edges (src -> dst), or None."""
    prev: dict[int, int] = {}
    queue = [start]
    seen = {start}
    while queue:
        x = queue.pop(0)
        if x == goal:
            path = [x]
            while path[-1] != start:
                path.append(prev[path[-1]])
            return path[::-1]
        for y in adj.get(x, []):
            if y not in seen:
                seen.add(y)
                prev[y] = x
                queue.append(y)
    return None


def _write(conn: psycopg.Connection, models: Models, version_id: int, units: list[dict],
           tagging: dict[int, tuple[int | None, str | None]], status_of: dict[int, str], concepts: list[Concept],
           topics: list[Topic], topic_run: int | None, tags: dict[int, list[Tag]], edges: list[EdgeRow],
           batches: list[Batch], thresholds: dict[str, dict]) -> None:
    embed = models.model_id("embed")
    for t in topics:
        t.db_id = conn.execute(
            """INSERT INTO concepts (taxonomy_version_id, kind, name, definition, syllabus_order, created_by_run_id)
               VALUES (%s, 'topic', %s, %s, %s, %s) RETURNING id""",
            (version_id, t.name, t.definition, t.order, topic_run)).fetchone()["id"]
    for c in concepts:
        c.db_id = conn.execute(
            """INSERT INTO concepts (taxonomy_version_id, kind, name, definition, aliases, parent_id, syllabus_order,
                                     embedding, embedding_model_id, created_by_run_id)
               VALUES (%s, 'concept', %s, %s, %s, %s, %s, %s::vector, %s, %s) RETURNING id""",
            (version_id, c.name, c.definition, c.aliases, topics[c.topic].db_id, c.order,
             vec_literal(c.vector.tolist()), embed, c.run_id)).fetchone()["id"]

    for u in units:
        run_id, reason = tagging[u["id"]]
        status = status_of.get(u["id"], "untagged")
        conn.execute("INSERT INTO unit_tagging (unit_id, taxonomy_version_id, status, reason, extraction_run_id)"
                     " VALUES (%s, %s, %s, %s, %s)", (u["id"], version_id, status, reason if status == "untagged" else None,
                                                      run_id))
        for t in tags.get(u["id"], []):
            conn.execute(
                """INSERT INTO unit_concepts (unit_id, concept_id, taxonomy_version_id, weight, role, match_cosine, status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (t.unit_id, concepts[t.concept].db_id, version_id, t.weight, t.role, t.cosine, t.status))

    gen_model = models.model_id("gen")
    gen_family = models.spec("gen").family
    for b in batches:
        verifier_family = conn.execute("SELECT family FROM model_configs WHERE id = %s", (b.verify_model,)).fetchone()["family"]
        b.db_id = conn.execute(
            """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family,
                                          verifier_run_id, verifier_model_id, verifier_family, passed, details)
               VALUES ('prereq_edges', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (b.gen_run, gen_model if b.gen_run else None, gen_family if b.gen_run else None, b.verify_run,
             b.verify_model, verifier_family, b.passed, Jsonb(b.details))).fetchone()["id"]

    edge_threshold = thresholds["edge_confidence"]["id"]
    adj: dict[int, list[int]] = {}
    ordered = sorted(edges, key=lambda e: (e.status != "accepted", -(e.confidence or 0.0), e.src, e.dst))
    for e in ordered:
        src, dst = concepts[e.src], concepts[e.dst]
        vid = batches[e.batch].db_id if e.batch is not None else None
        status, reason = e.status, e.reason
        if status == "accepted":
            try:
                with conn.transaction():                     # savepoint: the trigger's rejection must not abort us
                    _insert_edge(conn, version_id, src, dst, e, vid, edge_threshold, "accepted", reason)
            except errors.CheckViolation as err:
                if "prerequisite cycle" not in str(err):
                    raise
                path = _cycle_path(adj, dst.key, src.key) or [dst.key, src.key]
                status = "rejected_cycle"
                reason = "would close a cycle: " + " -> ".join(concepts[k].name for k in [*path, dst.key])
            else:
                adj.setdefault(src.key, []).append(dst.key)
        if status != "accepted":
            _insert_edge(conn, version_id, src, dst, e, vid, edge_threshold if vid else None, status, reason)


def _insert_edge(conn, version_id: int, src: Concept, dst: Concept, e: EdgeRow, vid: int | None,
                 threshold_id: int | None, status: str, reason: str | None) -> None:
    conn.execute(
        """INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, confidence,
                                      verification_id, threshold_id, reason)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (version_id, src.db_id, dst.db_id, status, e.sources, e.confidence, vid, threshold_id, reason))
    for u in e.evidence:
        conn.execute("INSERT INTO concept_edge_evidence (src, dst, unit_id) VALUES (%s, %s, %s)",
                     (src.db_id, dst.db_id, u))
