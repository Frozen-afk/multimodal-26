"""Qdrant is a rebuildable evidence index; SQL remains the citation authority."""
import hashlib
from uuid import UUID

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from study.models import ModelError


class VectorIndex:
    def __init__(self, settings, client=None):
        self.settings = settings
        self.client = client or QdrantClient(url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() or None, timeout=15,
            check_compatibility=False)

    def close(self):
        self.client.close()

    def collection(self, embedding_model, dimension):
        digest = hashlib.sha256(embedding_model.encode()).hexdigest()[:16]
        return f"{self.settings.qdrant_collection_prefix}_{digest}_{dimension}"

    def ensure(self, name, dimension):
        if not self.client.collection_exists(name):
            try:
                self.client.create_collection(name, vectors_config=models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE))
            except UnexpectedResponse as exc:
                # Another worker may have created it after our existence check.
                if exc.status_code != 409:
                    raise
        for field in ("course_id", "source_id", "embedding_model"):
            self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD, wait=True)

    def upsert(self, course_id, units):
        if not units:
            return
        model = units[0]["embedding_model"]
        dimension = len(units[0]["embedding"])
        if any(u["embedding_model"] != model or len(u["embedding"]) != dimension for u in units):
            raise ValueError("Cannot mix embedding spaces in one indexing batch")
        name = self.collection(model, dimension)
        try:
            self.ensure(name, dimension)
            for offset in range(0, len(units), 64):
                points = [models.PointStruct(id=str(UUID(u["id"])), vector=u["embedding"], payload={
                    "unit_id": u["id"], "course_id": course_id, "source_id": u["source_id"],
                    "embedding_model": model,
                }) for u in units[offset:offset+64]]
                self.client.upsert(name, points=points, wait=True)
        except Exception as exc:
            raise ModelError("Qdrant indexing failed; source is not ready. Check QDRANT_URL and retry.") from exc

    def search(self, course_id, ready_sources, vector, embedding_model, limit):
        if not ready_sources:
            return []
        name = self.collection(embedding_model, len(vector))
        try:
            if not self.client.collection_exists(name):
                raise ModelError("Evidence index missing for this embedding model. Run scripts.reindex.")
            hits = self.client.query_points(collection_name=name, query=vector, limit=limit,
                query_filter=models.Filter(must=[
                    models.FieldCondition(key="course_id", match=models.MatchValue(value=course_id)),
                    models.FieldCondition(key="source_id", match=models.MatchAny(any=list(ready_sources))),
                    models.FieldCondition(key="embedding_model", match=models.MatchValue(value=embedding_model)),
                ]), with_payload=True, with_vectors=False).points
            return [(h.payload["unit_id"], h.score) for h in hits]
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError("Qdrant retrieval failed; check the index service. No fallback was used.") from exc
