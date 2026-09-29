"""Evidence-verified, cycle-free prerequisite links between existing course concepts."""

from study.schemas import Verdict


def would_cycle(edges, prerequisite, concept):
    stack, visited = [concept], set()
    while stack:
        current = stack.pop()
        if current == prerequisite:
            return True
        if current in visited:
            continue
        visited.add(current)
        stack.extend(dst for src, dst in edges if src == current)
    return False


def connect_concepts(db, models, course_id):
    with db.transaction() as session:
        concepts = db.find(session, "concept", course_id)
        units = [
            u
            for source in db.find(session, "source", course_id)
            if source.payload["status"] == "ready"
            for u in db.find(session, "unit", source.id)
        ]
    names = {c.payload["name"].strip().casefold(): c for c in concepts}
    proposals = []
    for concept in concepts:
        for name in concept.payload.get("candidate_prerequisites", []):
            prerequisite = names.get(name.strip().casefold())
            if prerequisite is None or prerequisite.id == concept.id:
                continue
            evidence = [u for u in units if concept.id in u.payload["concepts"]][:4]
            verdict = models.structured(
                "verifier",
                Verdict,
                "Does the evidence establish that understanding the prerequisite is needed to understand "
                "the target concept? Mere co-occurrence or ordering is insufficient.",
                {
                    "prerequisite": prerequisite.payload["name"],
                    "target": concept.payload["name"],
                    "evidence": [{"id": u.id, "text": u.payload["text"]} for u in evidence],
                },
            )
            if verdict.supported:
                proposals.append((prerequisite.id, concept.id, [u.id for u in evidence]))
    with db.transaction() as session:
        db.get(session, "course", course_id, lock=True)
        concepts = db.find(session, "concept", course_id)
        by_id = {c.id: c for c in concepts}
        edges = {(p, c.id) for c in concepts for p in c.payload.get("prerequisites", [])}
        for prerequisite, target, evidence in proposals:
            if (prerequisite, target) in edges or would_cycle(edges, prerequisite, target):
                continue
            edges.add((prerequisite, target))
            record = by_id[target]
            record.payload = {
                **record.payload,
                "prerequisites": [*record.payload["prerequisites"], prerequisite],
                "prerequisite_evidence": {
                    **record.payload.get("prerequisite_evidence", {}),
                    prerequisite: evidence,
                },
            }
