"""Course-scoped hybrid retrieval, reranking and explicit sufficiency gating."""
import math
import re
from collections import Counter

from study.models import ModelError
from study.schemas import Sufficiency


def terms(text):
    return re.findall(r"\w+", text.casefold())


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("embedding model changed; reindex before comparing")
    denominator = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b, strict=True))/denominator if denominator else 0


def lexical_ranking(units, query):
    words = set(terms(query))
    docs = [Counter(terms(u["text"])) for u in units]
    avg_len = sum(sum(d.values()) for d in docs)/max(1, len(docs)) or 1
    frequencies = {w: sum(w in d for d in docs) for w in words}
    scores = []
    for doc in docs:
        size = sum(doc.values())
        scores.append(sum(math.log(1+(len(docs)-frequencies[w]+0.5)/(frequencies[w]+0.5))*
                          doc[w]*2.2/(doc[w]+1.2*(0.25+0.75*size/avg_len)) for w in words if doc[w]))
    return [(units[i]["id"], scores[i]) for i in sorted(range(len(units)), key=lambda i: scores[i],
                                                     reverse=True) if scores[i] > 0]


def fuse(units, rankings, count):
    by_id = {u["id"]: u for u in units}
    scores = Counter()
    for ranking in rankings:
        for rank, (ident, _) in enumerate(ranking):
            if ident in by_id:  # Hydrate only live SQL units; never trust stale external metadata.
                scores[ident] += 1/(60+rank+1)
    return [{**by_id[ident], "retrieval_score": score} for ident, score in scores.most_common(count)]


def retrieve(units, query, vector, count=8):
    """In-memory reference path for isolated tests and deliberate small-corpus use."""
    dense = sorted([(u["id"], cosine(vector, u["embedding"])) for u in units],
                   key=lambda r: r[1], reverse=True)
    return fuse(units, [lexical_ranking(units, query)[:40], dense[:40]], count)


def retrieve_evidence(units, query, model_client, settings, course_id, vector_index=None):
    if not units:
        return []
    if any(u["embedding_model"] != model_client.roles["embedding"] for u in units):
        raise ModelError("Embedding model changed. Re-embed and reindex the course before querying.")
    vector = model_client.embed([query])[0]
    limit = settings.retrieval_candidates
    if settings.vector_backend == "qdrant":
        from study.vector_store import VectorIndex
        owned = vector_index is None
        index = vector_index or VectorIndex(settings)
        try:
            dense = index.search(course_id, {u["source_id"] for u in units}, vector,
                                 model_client.roles["embedding"], limit)
        finally:
            if owned:
                index.close()
    else:
        dense = sorted([(u["id"], cosine(vector, u["embedding"])) for u in units],
                       key=lambda r: r[1], reverse=True)[:limit]
    candidates = fuse(units, [lexical_ranking(units, query)[:limit], dense], limit)
    if not settings.reranker_enabled:
        return candidates[:settings.retrieval_top_k]
    ranking = model_client.rerank(query, [u["text"] for u in candidates], settings.retrieval_top_k)
    return [{**candidates[r["index"]], "rerank_score": r["relevance_score"]} for r in ranking]


def sufficiency(query, units, model_client, settings):
    if not units:
        return Sufficiency(coverage="none", reason="No course evidence was retrieved.", evidence_ids=[])
    if settings.reranker_enabled and settings.reranker_min_score is not None:
        if max(u["rerank_score"] for u in units) < settings.reranker_min_score:
            return Sufficiency(coverage="none", reason="Evidence is below the configured relevance threshold.",
                               evidence_ids=[])
    verdict = model_client.structured("verifier", Sufficiency,
        "Decide whether the supplied course evidence can answer this question. Mere keyword overlap is "
        "insufficient. Return full, partial or none, with exact supporting evidence IDs. "
        "Use none for off-material queries or when needed assumptions are absent. Do not answer the question.",
        {"question": query, "evidence": [{"id": u["id"], "text": u["text"]} for u in units]})
    allowed = {u["id"] for u in units}
    if verdict.coverage != "none" and (not verdict.evidence_ids or not set(verdict.evidence_ids) <= allowed):
        return Sufficiency(coverage="none", reason="The sufficiency check did not identify valid evidence.",
                           evidence_ids=[])
    return verdict
