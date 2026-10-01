"""Taxonomy review. SPEC §6.2 (optional, slice 6): rename, merge, split, delete concepts and resolve `needs_review` tags.

A review never edits a version. `create_review` copies the ACTIVE version into the next one (status `candidate`,
`config.review` names the reviewer and every edit) and writes the migration table itself, because the reviewer's
edits say exactly how old concepts map to new ones, so nothing is guessed from tag overlap. The candidate can be read
(`taxonomy_out(version=...)`), then `activate_candidate` queues the normal `activate_taxonomy` job (the same atomic
activation as an automatic rebuild: learner state, questions and misconceptions are carried by the stored migrations),
or `reject_candidate` discards it. The active version keeps serving the whole time.

Edits are applied to the base version as one set, in this order: tag decisions first, then the structural edits.
A concept may be touched by at most one structural edit. Carried: accepted edges (remapped, cycles stored as
`rejected_cycle`), all tags. Not carried: edges that were never accepted, and `rejected` tags of a split concept.
A later automatic rebuild starts from the units again and does not keep reviewer edits.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg
from psycopg import errors
from psycopg.types.json import Jsonb

from app import courses, jobs
from app.config import Settings
from app.llm import Models, vec_literal
from app.models import (
    DeleteEdit,
    MergeEdit,
    RenameEdit,
    ReviewEdit,
    SplitEdit,
    TagEdit,
)
from app.taxonomy import TaxonomyBusy, norm

log = logging.getLogger("taxonomy")

ROLE_RANK = {"definition": 0, "derivation": 1, "example": 2, "figure": 3, "mention": 4}
STATUS_RANK = {"accepted": 0, "needs_review": 1, "rejected": 2}


class ReviewError(ValueError):
    """The edits are invalid for the active version (422)."""


class ReviewNotAllowed(Exception):
    """The course state or the pending versions do not allow a review (409)."""


@dataclass
class Node:
    """One concept or topic of the new version."""
    kind: str
    name: str
    definition: str
    aliases: list[str]
    parent: int | None                 # old topic id
    order: int
    run_id: int | None
    emb: str | None = None             # pgvector text, copied from the old concept ...
    emb_model: int | None = None
    embed_text: str | None = None      # ... or computed from this text
    old_ids: list[int] = field(default_factory=list)
    new_id: int | None = None


@dataclass
class Tag:
    role: str
    cosine: float
    status: str


def _alias_list(names: list[str], skip: str) -> list[str]:
    seen, out = {norm(skip)}, []
    for n in names:
        if n and norm(n) not in seen:
            seen.add(norm(n))
            out.append(n)
    return out


def _size_warnings(settings: Settings, concepts: int, topics: int) -> list[str]:
    out = []
    lo, hi = settings.concept_count_range
    if not lo <= concepts <= hi:
        out.append(f"concept count {concepts} is outside the advisory range {lo}-{hi}")
    lo, hi = settings.topic_count_range
    if not lo <= topics <= hi:
        out.append(f"topic count {topics} is outside the advisory range {lo}-{hi}")
    return out


def create_review(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int, reviewer: str,
                  edits: list[ReviewEdit], now: datetime | None = None) -> int:
    """Create the candidate version for `edits` against the active version. Returns the new version number."""
    now = now or datetime.now(UTC)
    course = courses.get_course(conn, course_id, lock=True)
    base_id = course["active_taxonomy_version_id"]
    if course["state"] != "ready" or base_id is None:
        raise ReviewNotAllowed(f"course is {course['state']}; a review needs a ready course")
    pending = conn.execute("SELECT version, status FROM taxonomy_versions WHERE course_id = %s"
                           " AND status IN ('building', 'candidate')", (course_id,)).fetchone()
    if pending:
        raise TaxonomyBusy(f"taxonomy version {pending['version']} is {pending['status']}; activate or reject it first")
    base = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s", (base_id,)).fetchone()

    old = {r["id"]: r for r in conn.execute(
        """SELECT id, kind, name, definition, aliases, parent_id, syllabus_order, created_by_run_id,
                  embedding::text AS emb, embedding_model_id FROM concepts WHERE taxonomy_version_id = %s ORDER BY id""",
        (base_id,))}
    tags: dict[tuple[int, int], Tag] = {(r["unit_id"], r["concept_id"]): Tag(r["role"], r["match_cosine"], r["status"])
                                        for r in conn.execute(
        "SELECT unit_id, concept_id, role, match_cosine, status FROM unit_concepts WHERE taxonomy_version_id = %s", (base_id,))}

    # --- 1. tag decisions ------------------------------------------------------------------------------
    seen_tags: set[tuple[int, int]] = set()
    for e in (e for e in edits if isinstance(e, TagEdit)):
        key = (e.unit_id, e.concept_id)
        if key in seen_tags:
            raise ReviewError(f"tag (unit {e.unit_id}, concept {e.concept_id}) is decided twice")
        seen_tags.add(key)
        if key not in tags or tags[key].status != "needs_review":
            raise ReviewError(f"unit {e.unit_id} has no tag for concept {e.concept_id} waiting for review")
        tags[key].status = "accepted" if e.decision == "accept" else "rejected"

    # --- 2. structural edits -> nodes ---------------------------------------------------------------------
    touched: set[int] = set()

    def take(cid: int, *, kinds: tuple[str, ...] = ("concept",)) -> dict:
        row = old.get(cid)
        if row is None:
            raise ReviewError(f"concept {cid} is not in the active taxonomy")
        if row["kind"] not in kinds:
            raise ReviewError(f"{row['name']!r} is a {row['kind']}; this edit needs a {' or '.join(kinds)}")
        if cid in touched:
            raise ReviewError(f"{row['name']!r} is changed by more than one edit")
        touched.add(cid)
        return row

    def node_of(row: dict, **over) -> Node:
        n = Node(row["kind"], row["name"], row["definition"], list(row["aliases"]), row["parent_id"], row["syllabus_order"],
                 row["created_by_run_id"], row["emb"], row["embedding_model_id"], old_ids=[row["id"]])
        for k, v in over.items():
            setattr(n, k, v)
        return n

    nodes: list[Node] = []
    # mapping[old concept id] -> list of (node, kind, weight, op)
    mapping: dict[int, list[tuple[Node, str, float, str]]] = {}
    deleted: set[int] = set()
    accepted_units: dict[int, set[int]] = {}
    for (u, c), t in tags.items():
        if t.status == "accepted":
            accepted_units.setdefault(c, set()).add(u)
    for e in edits:
        if isinstance(e, RenameEdit):
            row = take(e.concept_id, kinds=("topic", "concept"))
            if norm(e.name) == norm(row["name"]):
                raise ReviewError(f"{row['name']!r} already has that name")
            n = node_of(row, name=e.name.strip())
            if row["kind"] == "concept":
                n.aliases = _alias_list([row["name"], *row["aliases"]], e.name)
                n.embed_text = f"{n.name}: {n.definition}"
                mapping[row["id"]] = [(n, "renamed", 1.0, "rename")]
            nodes.append(n)
        elif isinstance(e, MergeEdit):
            if len(set(e.concept_ids)) != len(e.concept_ids):
                raise ReviewError("a concept is listed twice in a merge")
            rows = [take(c) for c in e.concept_ids]
            first = rows[0]
            name = (e.name or first["name"]).strip()
            n = node_of(first, name=name, old_ids=[r["id"] for r in rows],
                        aliases=_alias_list([x for r in rows for x in (r["name"], *r["aliases"])], name),
                        order=min(r["syllabus_order"] for r in rows))
            n.embed_text = f"{n.name}: {n.definition}"
            nodes.append(n)
            for r in rows:
                mapping[r["id"]] = [(n, "merged", 1.0, "merge")]
        elif isinstance(e, SplitEdit):
            row = take(e.concept_id)
            if any(t.status == "needs_review" for (u, c), t in tags.items() if c == row["id"]):
                raise ReviewError(f"resolve the tags of {row['name']!r} that wait for review (a tag edit) before splitting it")
            have = accepted_units.get(row["id"], set())
            given = [u for p in e.parts for u in p.unit_ids]
            if len(set(given)) != len(given) or set(given) != have:
                raise ReviewError(f"the parts of {row['name']!r} must assign each of its {len(have)} accepted units to exactly one part")
            total = len(have)
            parts = []
            for p in e.parts:
                n = node_of(row, name=p.name.strip(), definition=p.definition.strip() or row["definition"], aliases=[])
                n.embed_text = f"{n.name}: {n.definition}"
                nodes.append(n)
                parts.append((n, p))
            mapping[row["id"]] = [(n, "split", len(p.unit_ids) / total, "split") for n, p in parts]
        elif isinstance(e, DeleteEdit):
            row = take(e.concept_id, kinds=("topic", "concept"))
            if row["kind"] == "concept":
                deleted.add(row["id"])

    # topic deletes: the topic must have no surviving concept
    for e in (e for e in edits if isinstance(e, DeleteEdit) and old[e.concept_id]["kind"] == "topic"):
        deleted.add(e.concept_id)

    # untouched concepts and topics are carried as they are
    for cid, row in old.items():
        if cid in touched:
            continue
        n = node_of(row)
        nodes.append(n)
        if row["kind"] == "concept":
            mapping[cid] = [(n, "same", 1.0, "keep")]
    for cid in deleted:
        if old[cid]["kind"] == "concept":
            mapping[cid] = []
    # topics: the new node for an old topic (renamed or kept); deleted topics have none
    topic_node: dict[int, Node] = {}
    for n in nodes:
        if n.kind == "topic":
            topic_node[n.old_ids[0]] = n
    for n in nodes:
        if n.kind == "concept" and n.parent is not None and n.parent in deleted:
            raise ReviewError(f"topic {old[n.parent]['name']!r} is deleted but {n.name!r} still belongs to it")
    nodes = [n for n in nodes if not (n.kind == "topic" and n.old_ids[0] in deleted)]

    # name uniqueness (the version has UNIQUE (taxonomy_version_id, name); compare normalised so it reads the same)
    names: dict[str, str] = {}
    for n in nodes:
        if norm(n.name) in names:
            raise ReviewError(f"two concepts would be named {n.name!r}")
        names[norm(n.name)] = n.name

    # --- 3. tags of the new version ------------------------------------------------------------------------
    new_tags: dict[tuple[int, int], Tag] = {}      # (unit, node index) -> merged tag
    index = {id(n): i for i, n in enumerate(nodes)}
    split_part: dict[tuple[int, int], Node] = {}   # (unit, old concept) -> the part that gets it
    for e in edits:
        if isinstance(e, SplitEdit):
            parts = mapping[e.concept_id]
            for (n, _, _, _), p in zip(parts, e.parts, strict=True):
                for u in p.unit_ids:
                    split_part[(u, e.concept_id)] = n
    lost: set[int] = set()                         # units that lost a tag to a delete or a split
    for (u, c), t in tags.items():
        if c in deleted:
            lost.add(u)
            continue
        targets = mapping.get(c)
        if targets is None:
            continue
        if len(targets) == 1:
            n = targets[0][0]
        elif (u, c) in split_part:
            n = split_part[(u, c)]
        else:
            lost.add(u)                            # a rejected tag of a split concept is not carried
            continue
        key = (u, index[id(n)])
        cur = new_tags.get(key)
        cand = Tag(t.role, t.cosine, t.status)
        if cur is None:
            new_tags[key] = cand
        else:                                      # two tags of one unit merged into one concept: keep the strongest
            best = min(cur, cand, key=lambda x: (STATUS_RANK[x.status], ROLE_RANK[x.role]))
            new_tags[key] = Tag(best.role, max(cur.cosine, cand.cosine), best.status)

    # --- 4. embeddings for new text ----------------------------------------------------------------------------
    todo = [n for n in nodes if n.embed_text]
    if todo:
        vectors = models.embed([n.embed_text for n in todo], conn=conn)
        for n, v in zip(todo, vectors, strict=True):
            n.emb, n.emb_model = vec_literal(v), models.model_id("embed")

    # --- 5. write the version ----------------------------------------------------------------------------------
    number = conn.execute("SELECT max(version) + 1 AS n FROM taxonomy_versions WHERE course_id = %s", (course_id,)).fetchone()["n"]
    n_topics = sum(1 for n in nodes if n.kind == "topic")
    n_concepts = len(nodes) - n_topics
    size_prefix = ("concept count", "topic count")
    warnings = [w for w in base["warnings"] if not str(w).startswith(size_prefix)] + _size_warnings(settings, n_concepts, n_topics)
    config = {k: v for k, v in base["config"].items() if k != "stats"}
    config["reason"] = f"review:{reviewer}"
    config["review"] = {"reviewer": reviewer, "base_version": base["version"], "at": now.isoformat(),
                        "edits": [e.model_dump(mode="json") for e in edits]}
    vid = conn.execute(
        """INSERT INTO taxonomy_versions (course_id, version, status, parent_version_id, config, warnings)
           VALUES (%s, %s, 'candidate', %s, %s, %s) RETURNING id""",
        (course_id, number, base_id, Jsonb(config), Jsonb(warnings))).fetchone()["id"]
    for n in (n for n in nodes if n.kind == "topic"):
        n.new_id = _insert_concept(conn, vid, n, None)
    for n in (n for n in nodes if n.kind == "concept"):
        n.new_id = _insert_concept(conn, vid, n, topic_node[n.parent].new_id if n.parent is not None else None)

    per_unit: dict[int, list[tuple[int, Tag]]] = {}
    for (u, i), t in new_tags.items():
        per_unit.setdefault(u, []).append((i, t))
    for r in conn.execute("SELECT unit_id, status, reason, extraction_run_id FROM unit_tagging WHERE taxonomy_version_id = %s"
                          " ORDER BY unit_id", (base_id,)).fetchall():
        u = r["unit_id"]
        items = sorted(per_unit.get(u, []))
        n_acc = sum(1 for _, t in items if t.status == "accepted")
        if n_acc:
            status, reason = "tagged", None
        elif any(t.status == "needs_review" for _, t in items):
            status, reason = "needs_review", None
        else:
            status = "untagged"
            reason = ("tags removed by review" if u in lost or r["status"] != "untagged" else r["reason"])
        conn.execute("INSERT INTO unit_tagging (unit_id, taxonomy_version_id, status, reason, extraction_run_id)"
                     " VALUES (%s, %s, %s, %s, %s)", (u, vid, status, reason, r["extraction_run_id"]))
        for i, t in items:
            conn.execute(
                """INSERT INTO unit_concepts (unit_id, concept_id, taxonomy_version_id, weight, role, match_cosine, status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (u, nodes[i].new_id, vid, 1.0 / n_acc if t.status == "accepted" else 1.0 / len(items), t.role, t.cosine,
                 t.status))

    _copy_edges(conn, base_id, vid, mapping)
    _write_migrations(conn, base_id, vid, reviewer, mapping, old, nodes)

    stats = conn.execute(
        """SELECT count(*) AS units, count(*) FILTER (WHERE status = 'tagged') AS tagged,
                  count(*) FILTER (WHERE status = 'needs_review') AS needs_review,
                  count(*) FILTER (WHERE status = 'untagged') AS untagged
           FROM unit_tagging WHERE taxonomy_version_id = %s""", (vid,)).fetchone()
    stats.update(concepts=n_concepts, topics=n_topics, accepted_edges=conn.execute(
        "SELECT count(*) AS n FROM prerequisites WHERE taxonomy_version_id = %s", (vid,)).fetchone()["n"])
    conn.execute("UPDATE taxonomy_versions SET config = config || %s WHERE id = %s", (Jsonb({"stats": stats}), vid))
    log.info("review by %s created taxonomy version %s for course %s (%d edits)", reviewer, number, course_id, len(edits))
    return number


def _insert_concept(conn: psycopg.Connection, vid: int, n: Node, parent_id: int | None) -> int:
    return conn.execute(
        """INSERT INTO concepts (taxonomy_version_id, kind, name, definition, aliases, parent_id, syllabus_order,
                                 embedding, embedding_model_id, created_by_run_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s) RETURNING id""",
        (vid, n.kind, n.name, n.definition, n.aliases, parent_id, n.order, n.emb, n.emb_model, n.run_id)).fetchone()["id"]


def _copy_edges(conn: psycopg.Connection, base_id: int, vid: int, mapping: dict[int, list[tuple[Node, str, float, str]]]) -> None:
    """Accepted edges, remapped through the edits, in descending confidence. An edge that now closes a cycle is stored as
    `rejected_cycle` (the DB trigger decides), exactly as a build does."""
    evidence: dict[tuple[int, int], list[int]] = {}
    for r in conn.execute("SELECT src, dst, unit_id FROM concept_edge_evidence WHERE src IN"
                          " (SELECT id FROM concepts WHERE taxonomy_version_id = %s)", (base_id,)):
        evidence.setdefault((r["src"], r["dst"]), []).append(r["unit_id"])
    merged: dict[tuple[int, int], dict] = {}
    changed: set[tuple[int, int]] = set()
    for e in conn.execute("SELECT * FROM concept_edges WHERE taxonomy_version_id = %s AND status = 'accepted'", (base_id,)):
        for s_node, s_kind, _, _ in mapping.get(e["src"], []):
            for d_node, d_kind, _, _ in mapping.get(e["dst"], []):
                if s_node.new_id == d_node.new_id:
                    continue
                key = (s_node.new_id, d_node.new_id)
                cur = merged.get(key)
                if cur is None:
                    merged[key] = {**e, "evidence": set(evidence.get((e["src"], e["dst"]), [])), "sources": set(e["candidate_sources"])}
                else:                              # two old edges became one: keep the more confident verdict, union the evidence
                    cur["evidence"] |= set(evidence.get((e["src"], e["dst"]), []))
                    cur["sources"] |= set(e["candidate_sources"])
                    if e["confidence"] > cur["confidence"]:
                        for k in ("confidence", "verification_id", "threshold_id"):
                            cur[k] = e[k]
                if len(mapping[e["src"]]) > 1 or len(mapping[e["dst"]]) > 1 or s_kind == "merged" or d_kind == "merged":
                    changed.add(key)
    for (src, dst), e in sorted(merged.items(), key=lambda kv: (-kv[1]["confidence"], kv[0])):
        status, reason = "accepted", e["reason"]
        if (src, dst) in changed:
            reason = "remapped by taxonomy review"
        try:
            with conn.transaction():
                _insert_edge(conn, vid, src, dst, e, status, reason)
        except errors.CheckViolation as err:
            if "prerequisite cycle" not in str(err):
                raise
            status, reason = "rejected_cycle", "would close a cycle after taxonomy review"
            _insert_edge(conn, vid, src, dst, e, status, reason)
        for u in sorted(e["evidence"]):
            conn.execute("INSERT INTO concept_edge_evidence (src, dst, unit_id) VALUES (%s, %s, %s)", (src, dst, u))


def _insert_edge(conn: psycopg.Connection, vid: int, src: int, dst: int, e: dict, status: str, reason: str | None) -> None:
    conn.execute(
        """INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, confidence, verification_id,
                                      threshold_id, reason) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (vid, src, dst, status, sorted(e["sources"]), e["confidence"], e["verification_id"], e["threshold_id"], reason))


def _write_migrations(conn: psycopg.Connection, base_id: int, vid: int, reviewer: str,
                      mapping: dict[int, list[tuple[Node, str, float, str]]], old: dict[int, dict], nodes: list[Node]) -> None:
    for from_id, targets in sorted(mapping.items()):
        if not targets:
            conn.execute(
                """INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id, kind, weight,
                                                   evidence) VALUES (%s, %s, %s, NULL, 'dropped', 1, %s)""",
                (base_id, vid, from_id, Jsonb({"via": "review", "reviewer": reviewer, "op": "delete"})))
            continue
        for n, kind, weight, op in targets:
            conn.execute(
                """INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id, kind, weight,
                                                   evidence) VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (base_id, vid, from_id, n.new_id, kind, weight, Jsonb({"via": "review", "reviewer": reviewer, "op": op})))


# --- candidate lifecycle ---------------------------------------------------------------------------------------

def _candidate(conn: psycopg.Connection, course_id: int, version: int) -> tuple[dict, dict]:
    course = courses.get_course(conn, course_id, lock=True)
    v = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s AND version = %s", (course_id, version)).fetchone()
    if v is None:
        raise ReviewError(f"course {course_id} has no taxonomy version {version}")
    if v["status"] != "candidate" or "review" not in v["config"]:
        raise ReviewNotAllowed(f"version {version} is {v['status']}; only a reviewed candidate can be activated or rejected")
    if course["state"] != "ready":
        raise ReviewNotAllowed(f"course is {course['state']}; it must be ready")
    return course, v


def activate_candidate(conn: psycopg.Connection, settings: Settings, course_id: int, version: int) -> dict:
    """ready -> updating and queue `activate_taxonomy` for the reviewed candidate. The active version keeps serving
    until the job's single transaction switches the pointer. Returns the job row."""
    _, v = _candidate(conn, course_id, version)
    job, _ = jobs.enqueue(conn, "activate_taxonomy", course_id, f"activate_taxonomy:course:{course_id}",
                          taxonomy_version_id=v["id"], max_attempts=settings.job_max_attempts)
    courses.transition(conn, course_id, "updating", f"review_activate:{job['id']}", from_state="ready", job_id=job["id"])
    return job


def reject_candidate(conn: psycopg.Connection, course_id: int, version: int) -> None:
    _, v = _candidate(conn, course_id, version)
    conn.execute("UPDATE taxonomy_versions SET status = 'rejected' WHERE id = %s", (v["id"],))
