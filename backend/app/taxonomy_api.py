"""Read side of the taxonomy: GET /courses/{id}/taxonomy and GET /courses/{id}/graph. SPEC §11.1.

Both default to the course's active version; `version` selects another one (for example a candidate
that is being reviewed, or an older version kept for history).
"""

from datetime import UTC, datetime

import psycopg

from app import courses, learner
from app.models import (
    ConceptOut,
    ConceptUnitOut,
    GraphEdge,
    GraphNode,
    GraphOut,
    TagReviewOut,
    TaxonomyOut,
    TaxonomyStats,
    VersionInfo,
)
from app.taxonomy_migration import migrations_out

REVIEW_LIMIT = 200
EXCERPT = 240


class TaxonomyNotFound(LookupError):
    """The course has no such taxonomy version."""


def _version(conn: psycopg.Connection, course_id: int, version: int | None) -> dict:
    course = courses.get_course(conn, course_id)
    if version is not None:
        row = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s AND version = %s",
                           (course_id, version)).fetchone()
    elif course["active_taxonomy_version_id"]:
        row = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s",
                           (course["active_taxonomy_version_id"],)).fetchone()
    else:
        row = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s ORDER BY version DESC LIMIT 1",
                           (course_id,)).fetchone()
    if row is None:
        raise TaxonomyNotFound(f"course {course_id} has no taxonomy version" + (f" {version}" if version else ""))
    row["active"] = course["active_taxonomy_version_id"] == row["id"]
    return row


def _counts(conn: psycopg.Connection, version_id: int) -> dict[int, tuple[int, int]]:
    """concept id -> (accepted tags, tags waiting for review)."""
    return {r["concept_id"]: (r["accepted"], r["review"]) for r in conn.execute(
        """SELECT concept_id, count(*) FILTER (WHERE status = 'accepted') AS accepted,
                  count(*) FILTER (WHERE status = 'needs_review') AS review
           FROM unit_concepts WHERE taxonomy_version_id = %s GROUP BY concept_id""", (version_id,))}


def taxonomy_out(conn: psycopg.Connection, course_id: int, version: int | None = None) -> TaxonomyOut:
    v = _version(conn, course_id, version)
    counts = _counts(conn, v["id"])
    concepts = [ConceptOut(id=r["id"], kind=r["kind"], name=r["name"], definition=r["definition"],
                           aliases=r["aliases"], parent_id=r["parent_id"], syllabus_order=r["syllabus_order"],
                           tagged_units=counts.get(r["id"], (0, 0))[0], review_units=counts.get(r["id"], (0, 0))[1])
                for r in conn.execute("SELECT * FROM concepts WHERE taxonomy_version_id = %s"
                                      " ORDER BY syllabus_order, id", (v["id"],))]
    review = [TagReviewOut(unit_id=r["unit_id"], concept_id=r["concept_id"], concept=r["concept"],
                           match_cosine=r["match_cosine"], role=r["role"], excerpt=r["text"][:EXCERPT])
              for r in conn.execute(
                  """SELECT uc.unit_id, uc.concept_id, c.name AS concept, uc.match_cosine, uc.role, u.text
                     FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id
                     JOIN content_units u ON u.id = uc.unit_id
                     WHERE uc.taxonomy_version_id = %s AND uc.status = 'needs_review'
                     ORDER BY uc.match_cosine, uc.unit_id LIMIT %s""", (v["id"], REVIEW_LIMIT))]
    tag = {r["status"]: r["n"] for r in conn.execute(
        "SELECT status, count(*) AS n FROM unit_tagging WHERE taxonomy_version_id = %s GROUP BY status", (v["id"],))}
    edge = {r["status"]: r["n"] for r in conn.execute(
        """SELECT e.status, count(*) AS n FROM concept_edges e WHERE e.taxonomy_version_id = %s
           GROUP BY e.status""", (v["id"],))}
    stats = TaxonomyStats(
        units=sum(tag.values()), tagged=tag.get("tagged", 0), needs_review=tag.get("needs_review", 0),
        untagged=tag.get("untagged", 0), concepts=sum(1 for c in concepts if c.kind == "concept"),
        topics=sum(1 for c in concepts if c.kind == "topic"), accepted_edges=edge.get("accepted", 0),
        rejected_edges=edge.get("rejected", 0), rejected_cycle_edges=edge.get("rejected_cycle", 0))
    parent = conn.execute("SELECT version FROM taxonomy_versions WHERE id = %s", (v["parent_version_id"],)).fetchone() \
        if v["parent_version_id"] else None
    all_versions = conn.execute("SELECT id, version, status, config FROM taxonomy_versions WHERE course_id = %s ORDER BY version",
                                (course_id,)).fetchall()
    course = courses.get_course(conn, course_id)
    versions = [VersionInfo(version=x["version"], status=x["status"], active=course["active_taxonomy_version_id"] == x["id"],
                            reviewer=(x["config"].get("review") or {}).get("reviewer")) for x in all_versions]
    pending = next((x["version"] for x in all_versions if x["status"] in ("building", "candidate")), None)
    return TaxonomyOut(version=v["version"], status=v["status"], active=v["active"],
                       parent_version=parent["version"] if parent else None,
                       warnings=[str(w) for w in v["warnings"]], config=v["config"], stats=stats, concepts=concepts,
                       review_tags=review, migrations=migrations_out(conn, v["id"]), versions=versions,
                       pending_version=pending)


def concept_units(conn: psycopg.Connection, course_id: int, concept_id: int, version: int | None = None) -> list[ConceptUnitOut]:
    """Units tagged with one concept (any tag status), best first. Raises TaxonomyNotFound for a concept of another version."""
    v = _version(conn, course_id, version)
    if not conn.execute("SELECT 1 FROM concepts WHERE id = %s AND taxonomy_version_id = %s AND kind = 'concept'",
                        (concept_id, v["id"])).fetchone():
        raise TaxonomyNotFound(f"concept {concept_id} is not in version {v['version']}")
    return [ConceptUnitOut(unit_id=r["unit_id"], role=r["role"], status=r["status"], match_cosine=r["match_cosine"],
                           excerpt=r["text"][:EXCERPT])
            for r in conn.execute(
                """SELECT uc.unit_id, uc.role, uc.status, uc.match_cosine, u.text FROM unit_concepts uc
                   JOIN content_units u ON u.id = uc.unit_id
                   WHERE uc.concept_id = %s AND uc.taxonomy_version_id = %s
                   ORDER BY (uc.status <> 'accepted'), uc.unit_id""", (concept_id, v["id"]))]


def graph_out(conn: psycopg.Connection, course_id: int, student_id: int | None, params_version: int,
              version: int | None = None, now: datetime | None = None) -> GraphOut:
    """Topic/concept nodes and accepted prerequisite edges. With `student_id`, concept nodes carry mastery
    and confidence from the student's current state (concepts never practiced have none yet)."""
    v = _version(conn, course_id, version)
    counts = _counts(conn, v["id"])
    states: dict[int, learner.State] = {}
    params = None
    if student_id is not None:
        params = learner.load_params(conn, params_version)
        for r in conn.execute("SELECT sc.* FROM student_concepts sc JOIN concepts c ON c.id = sc.concept_id"
                              " WHERE sc.student_id = %s AND c.taxonomy_version_id = %s", (student_id, v["id"])):
            states[r["concept_id"]] = learner.State(r["theta"], r["theta_var"], r["n_obs"], r["half_life_days"],
                                                    r["last_practiced"], r["exposure"], r["self_rating"])
    now = now or datetime.now(UTC)
    nodes = []
    for r in conn.execute("SELECT id, kind, name, parent_id FROM concepts WHERE taxonomy_version_id = %s"
                          " ORDER BY syllabus_order, id", (v["id"],)):
        st = states.get(r["id"])
        nodes.append(GraphNode(
            id=r["id"], kind=r["kind"], name=r["name"], parent_id=r["parent_id"],
            mastery=learner.mastery(st, params, now) if st and params else None,
            confidence=learner.confidence(st, params) if st and params else None,
            tagged_units=counts.get(r["id"], (0, 0))[0], review_units=counts.get(r["id"], (0, 0))[1]))
    evidence: dict[tuple[int, int], list[int]] = {}
    for r in conn.execute("SELECT src, dst, unit_id FROM concept_edge_evidence WHERE src IN"
                          " (SELECT id FROM concepts WHERE taxonomy_version_id = %s) ORDER BY unit_id", (v["id"],)):
        evidence.setdefault((r["src"], r["dst"]), []).append(r["unit_id"])
    edges = [GraphEdge(src=r["src"], dst=r["dst"], confidence=r["confidence"],
                       evidence_unit_ids=evidence.get((r["src"], r["dst"]), []))
             for r in conn.execute("SELECT src, dst, confidence FROM prerequisites WHERE taxonomy_version_id = %s"
                                   " ORDER BY src, dst", (v["id"],))]
    return GraphOut(version=v["version"], warnings=[str(w) for w in v["warnings"]], nodes=nodes, edges=edges)
