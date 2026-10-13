"""Concept migration mapping and atomic activation of a taxonomy version. SPEC §6.3.

compute_mappings() is pure: old concepts -> new concepts from accepted-tag overlap (Jaccard >= 0.3),
falling back to embedding cosine, classified as same / renamed / merged / split / dropped / new.
The `activate_taxonomy` job then runs ONE fenced transaction that: writes `concept_migrations`,
carries student state (one `learner_events` row per new row), carries questions and misconceptions,
switches `courses.active_taxonomy_version_id`, marks the version `activated`, moves the course to `ready` and queues the
`fill_bank` starter fill. Any failure rolls all of it back, so the old version keeps serving. Only `same`/`renamed`/`merged`
carry questions; a question that touches a `split` or `dropped` concept is not carried: quizzes write new ones on demand.
"""

import logging
from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb

from app import courses, jobs, learner, topics
from app.config import Settings
from app.llm import Models
from app.models import MigrationOut
from app.taxonomy import TaxonomyBusy, TaxonomyError, start_build
from app.worker import Handler, JobContext

log = logging.getLogger("taxonomy")

JACCARD_MIN = 0.3
CARRIED = ("same", "renamed", "merged")


@dataclass(frozen=True)
class ConceptInfo:
    id: int
    name: str
    units: frozenset[int]             # units with an accepted tag


@dataclass(frozen=True)
class Mapping:
    from_id: int | None
    to_id: int | None
    kind: str
    weight: float
    evidence: dict


def compute_mappings(old: list[ConceptInfo], new: list[ConceptInfo], cosines: dict[tuple[int, int], float],
                     cluster_distance: float) -> list[Mapping]:
    """Map each old concept to new ones. `cosines[(old_id, new_id)]` is the embedding cosine.

    An old concept maps to every new concept with tag Jaccard >= 0.3; with none, to the new concept of
    best cosine if that cosine >= 1 - cluster_distance; otherwise it is `dropped`. One old -> k new is a
    `split` with weights proportional to the shared unit counts (they sum to 1). A new concept fed by
    several old ones is `merged`. A new concept nothing maps to is `new`.
    """
    links: dict[int, list[tuple[ConceptInfo, dict]]] = {}
    for o in old:
        found = []
        for n in new:
            shared = len(o.units & n.units)
            union = len(o.units | n.units)
            jac = shared / union if union else 0.0
            if jac >= JACCARD_MIN:
                found.append((n, {"tag_jaccard": round(jac, 4), "shared_units": shared,
                                  "cosine": round(cosines.get((o.id, n.id), 0.0), 4), "via": "tags"}))
        if not found and new:
            best = max(new, key=lambda n: (cosines.get((o.id, n.id), -1.0), -n.id))
            cos = cosines.get((o.id, best.id), -1.0)
            if cos >= 1.0 - cluster_distance:
                shared = len(o.units & best.units)
                union = len(o.units | best.units)
                found.append((best, {"tag_jaccard": round(shared / union, 4) if union else 0.0,
                                     "shared_units": shared, "cosine": round(cos, 4), "via": "embedding"}))
        links[o.id] = found

    feeders: dict[int, int] = {}
    for found in links.values():
        for n, _ in found:
            feeders[n.id] = feeders.get(n.id, 0) + 1

    out: list[Mapping] = []
    for o in old:
        found = links[o.id]
        if not found:
            out.append(Mapping(o.id, None, "dropped", 1.0, {"reason": "no tag overlap and no close concept"}))
        elif len(found) > 1:
            total = sum(ev["shared_units"] for _, ev in found)
            for n, ev in found:
                out.append(Mapping(o.id, n.id, "split", ev["shared_units"] / total, ev))
        else:
            n, ev = found[0]
            kind = "merged" if feeders[n.id] > 1 else ("same" if o.name == n.name else "renamed")
            out.append(Mapping(o.id, n.id, kind, 1.0, ev))
    out += [Mapping(None, n.id, "new", 1.0, {"reason": "no old concept maps here"}) for n in new if n.id not in feeders]
    return out


# --- Activation ---------------------------------------------------------------------------------------

def make_activate_taxonomy(settings: Settings, models: Models) -> Handler:
    def activate_taxonomy(ctx: JobContext) -> None:
        with ctx.transaction() as conn:
            _activate(conn, ctx, settings, models)
    return activate_taxonomy


def _concept_infos(conn: psycopg.Connection, version_id: int) -> list[ConceptInfo]:
    names = conn.execute("SELECT id, name FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept' ORDER BY id",
                         (version_id,)).fetchall()
    units: dict[int, set[int]] = {}
    for r in conn.execute("SELECT concept_id, unit_id FROM unit_concepts WHERE taxonomy_version_id = %s"
                          " AND status = 'accepted'", (version_id,)):
        units.setdefault(r["concept_id"], set()).add(r["unit_id"])
    return [ConceptInfo(r["id"], r["name"], frozenset(units.get(r["id"], ()))) for r in names]


def _cosines(conn: psycopg.Connection, old_v: int, new_v: int) -> dict[tuple[int, int], float]:
    rows = conn.execute(
        """SELECT o.id AS o, n.id AS n, 1 - (o.embedding <=> n.embedding) AS cos
           FROM concepts o, concepts n
           WHERE o.taxonomy_version_id = %s AND o.kind = 'concept' AND o.embedding IS NOT NULL
                 AND n.taxonomy_version_id = %s AND n.kind = 'concept' AND n.embedding IS NOT NULL""",
        (old_v, new_v)).fetchall()
    return {(r["o"], r["n"]): float(r["cos"]) for r in rows}


def _activate(conn: psycopg.Connection, ctx: JobContext, settings: Settings, models: Models) -> None:
    job = ctx.job
    version = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s FOR UPDATE",
                           (job["taxonomy_version_id"],)).fetchone()
    if version is None:
        raise TaxonomyError(f"taxonomy version {job['taxonomy_version_id']} does not exist")
    if version["status"] == "activated":                     # the job re-ran after its commit was lost
        ctx.finish(conn)
        return
    if version["status"] != "candidate":
        raise TaxonomyError(f"version {version['version']} is {version['status']}; only candidates are activated")
    course = courses.get_course(conn, version["course_id"], lock=True)
    if course["state"] == "archived":
        conn.execute("UPDATE taxonomy_versions SET status = 'rejected' WHERE id = %s", (version["id"],))
        ctx.finish(conn)
        return
    from_v = course["active_taxonomy_version_id"]
    expected = "updating" if from_v else "building_taxonomy"
    if course["state"] != expected:
        raise TaxonomyError(f"course is {course['state']}; activation of this version needs {expected}")

    mappings: list[tuple[int | None, Mapping]] = []
    stored = conn.execute("SELECT * FROM concept_migrations WHERE to_version_id = %s ORDER BY id", (version["id"],)).fetchall()
    if from_v and stored:
        # A reviewed version: the reviewer's edits wrote the migration table (taxonomy_review.py); nothing is guessed again.
        mappings = [(r["id"], Mapping(r["from_concept_id"], r["to_concept_id"], r["kind"], r["weight"], r["evidence"]))
                    for r in stored]
    if from_v and not stored:
        distance = conn.execute("SELECT value FROM thresholds WHERE id = %s",
                                ((version["config"].get("thresholds") or {}).get("cluster_distance"),)).fetchone()
        maps = compute_mappings(_concept_infos(conn, from_v), _concept_infos(conn, version["id"]),
                                _cosines(conn, from_v, version["id"]),
                                float(distance["value"]) if distance else settings.provisional_thresholds["cluster_distance"])
        for m in maps:
            mid = conn.execute(
                """INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id,
                                                   kind, weight, evidence)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (from_v, version["id"], m.from_id, m.to_id,
                 m.kind, m.weight, Jsonb(m.evidence))).fetchone()["id"]
            mappings.append((mid, m))
    if from_v:
        _carry_students(conn, settings, mappings)
        _carry_questions(conn, from_v, mappings)
        _carry_misconceptions(conn, mappings)

    conn.execute("UPDATE courses SET active_taxonomy_version_id = %s WHERE id = %s", (version["id"], course["id"]))
    conn.execute("UPDATE taxonomy_versions SET status = 'activated', activated_at = now() WHERE id = %s",
                 (version["id"],))
    reason = f"taxonomy_activated:{version['version']}"
    # Practice questions are written on demand per quiz (assessment/ondemand.py), so activation ends preparation: the
    # course is ready. A low-priority starter fill (`fill_bank`) writes one verified medium question per concept so a
    # first quiz can start at once; it never holds the course back and its failure changes no course state.
    courses.transition(conn, course["id"], "ready", reason, from_state="updating" if from_v else "building_taxonomy",
                       job_id=ctx.id)
    jobs.enqueue(conn, "fill_bank", course["id"], f"fill_bank:version:{version['id']}", taxonomy_version_id=version["id"],
                 priority=-10, max_attempts=settings.job_max_attempts)
    topics.enqueue(conn, settings, course["id"], version["id"])    # the Topics page summaries, lowest priority
    catch_up(conn, settings, models, course["id"], version)
    ctx.finish(conn)
    log.info("taxonomy version %s activated for course %s (%d migration rows)", version["version"], course["id"],
             len(mappings))


def catch_up(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int, version: dict) -> None:
    """Sources that became ready while this version was being built are tagged by the next version (SPEC §3.2).
    Runs once the course is `ready`, at activation (and after the warm-up of a course left in legacy `filling_bank`)."""
    if courses.get_course(conn, course_id)["state"] != "ready":
        return
    covered = set((version["config"] or {}).get("source_ids", []))
    late = [r["id"] for r in conn.execute("SELECT id FROM sources WHERE course_id = %s AND state = 'ready'"
                                          " AND retired_at IS NULL", (course_id,)).fetchall() if r["id"] not in covered]
    if not late:
        return
    try:
        start_build(conn, settings, models, course_id, f"new_sources:{late}")
    except TaxonomyBusy:
        return
    courses.transition(conn, course_id, "updating", f"new_sources:{late}", from_state="ready")


def _carry_students(conn: psycopg.Connection, settings: Settings, mappings: list[tuple[int | None, Mapping]]) -> None:
    """One learner_events(kind='migration') per new student_concepts row (SPEC §6.3 step 1)."""
    params = learner.load_params(conn, settings.learner_params_version)
    by_new: dict[int, list[tuple[int, Mapping]]] = {}
    for mid, m in mappings:
        if m.kind in (*CARRIED, "split") and m.to_id is not None:
            by_new.setdefault(m.to_id, []).append((mid, m))
    old_ids = sorted({m.from_id for _, m in mappings if m.from_id is not None})
    if not old_ids:
        return
    states: dict[tuple[int, int], learner.State] = {}
    for r in conn.execute("SELECT * FROM student_concepts WHERE concept_id = ANY(%s)", (old_ids,)):
        states[(r["student_id"], r["concept_id"])] = learner.State(
            r["theta"], r["theta_var"], r["n_obs"], r["half_life_days"], r["last_practiced"], r["exposure"],
            r["self_rating"])
    students = sorted({s for s, _ in states})
    for new_id in sorted(by_new):
        rows = sorted(by_new[new_id], key=lambda x: x[0])
        for student in students:
            parts, sources = [], []
            for mid, m in rows:
                st = states.get((student, m.from_id))
                if st is None:
                    continue
                parts.append(learner.split_state(st, m.weight, params) if m.kind == "split" else st)
                sources.append({"concept_id": m.from_id, "migration_id": mid, "kind": m.kind, "weight": m.weight})
            if not parts:
                continue
            s = learner.merge_states(parts, params)
            after = {"theta": s.theta, "theta_var": s.var, "half_life_days": s.h, "n_obs": s.n,
                     "exposure": s.exposure, "last_practiced": s.last.isoformat() if s.last else None,
                     "self_rating": s.self_rating, "carried_from": sources}
            ev = conn.execute(
                """INSERT INTO learner_events (student_id, concept_id, kind, concept_migration_id, before, after,
                                               params_version)
                   VALUES (%s, %s, 'migration', %s, NULL, %s, %s) RETURNING id""",
                (student, new_id, sources[0]["migration_id"], Jsonb(after), settings.learner_params_version)
            ).fetchone()["id"]
            conn.execute(
                """INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, n_obs, exposure,
                                                 half_life_days, last_practiced, self_rating, last_event_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (student, new_id, s.theta, s.var, s.n, s.exposure, s.h, s.last, s.self_rating, ev))


def _carry_questions(conn: psycopg.Connection, from_v: int, mappings: list[tuple[int | None, Mapping]]) -> None:
    """Add question_concepts rows for the new concepts (SPEC §6.3 step 2). A question is carried only if
    every concept it tests maps by same/renamed/merged; otherwise the bank fill regenerates it."""
    target: dict[int, int | None] = {}                       # old concept -> new concept, None = not carried
    for _, m in mappings:
        if m.from_id is not None:
            target[m.from_id] = m.to_id if m.kind in CARRIED else None
    per_q: dict[int, list[tuple[int, float]]] = {}
    for r in conn.execute(
            """SELECT qc.question_id, qc.concept_id, qc.weight FROM question_concepts qc
               JOIN concepts c ON c.id = qc.concept_id JOIN questions q ON q.id = qc.question_id
               WHERE c.taxonomy_version_id = %s AND q.status IN ('pending', 'verified')""", (from_v,)):
        per_q.setdefault(r["question_id"], []).append((r["concept_id"], r["weight"]))
    for qid, items in per_q.items():
        if any(target.get(c) is None for c, _ in items):
            continue
        weights: dict[int, float] = {}
        for c, w in items:
            weights[target[c]] = weights.get(target[c], 0.0) + w
        for n, w in weights.items():
            conn.execute("INSERT INTO question_concepts (question_id, concept_id, weight) VALUES (%s, %s, %s)"
                         " ON CONFLICT DO NOTHING", (qid, n, min(1.0, w)))


def _carry_misconceptions(conn: psycopg.Connection, mappings: list[tuple[int | None, Mapping]]) -> None:
    for _, m in mappings:
        if m.kind not in CARRIED:
            continue
        conn.execute(
            """INSERT INTO misconceptions (concept_id, description, created_by_run_id, migrated_from_id)
               SELECT %s, description, created_by_run_id, id FROM misconceptions WHERE concept_id = %s
               ON CONFLICT (concept_id, migrated_from_id) DO NOTHING""", (m.to_id, m.from_id))


def migrations_out(conn: psycopg.Connection, to_version_id: int) -> list[MigrationOut]:
    rows = conn.execute(
        """SELECT m.*, f.name AS from_name, t.name AS to_name FROM concept_migrations m
           LEFT JOIN concepts f ON f.id = m.from_concept_id LEFT JOIN concepts t ON t.id = m.to_concept_id
           WHERE m.to_version_id = %s ORDER BY m.id""", (to_version_id,)).fetchall()
    return [MigrationOut(id=r["id"], from_concept_id=r["from_concept_id"], from_name=r["from_name"],
                         to_concept_id=r["to_concept_id"], to_name=r["to_name"], kind=r["kind"], weight=r["weight"],
                         evidence=r["evidence"]) for r in rows]
