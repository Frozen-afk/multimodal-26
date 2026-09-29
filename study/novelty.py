"""Course-scoped semantic question novelty with explicit embedding provenance."""
from difflib import SequenceMatcher

from study.models import ModelError
from study.retrieval import cosine


def text_duplicate(stem, rows):
    return any(SequenceMatcher(None, stem.casefold(), r.payload["question"]["stem"].casefold()).ratio() > 0.88
               for r in rows)


def semantic_duplicate(vector, rows, model, threshold):
    scores = []
    for row in rows:
        if row.payload.get("embedding_model") != model or not row.payload.get("embedding"):
            raise ModelError("Question bank embeddings are missing or stale; retry bank generation to refresh them.")
        scores.append(cosine(vector, row.payload["embedding"]))
    maximum = max(scores) if scores else None
    return maximum is not None and maximum >= threshold, maximum


def refresh_question_embeddings(db, models, course_id):
    model = models.roles["embedding"]
    with db.transaction() as session:
        pending = [(r.id, r.payload["question"]["stem"]) for r in db.find(session, "question", course_id)
                   if r.payload.get("embedding_model") != model or not r.payload.get("embedding")]
    for offset in range(0, len(pending), 16):
        batch = pending[offset:offset+16]
        vectors = models.embed([stem for _, stem in batch])
        with db.transaction() as session:
            db.get(session, "course", course_id, lock=True)
            for (ident, stem), vector in zip(batch, vectors, strict=True):
                row = db.get(session, "question", ident)
                if row.payload["question"]["stem"] != stem:
                    raise ModelError("Question changed during embedding refresh; retry generation.")
                row.payload = {**row.payload, "embedding": vector, "embedding_model": model}
