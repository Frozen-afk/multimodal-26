"""Rebuild the Qdrant index from SQL evidence, optionally regenerating embeddings."""
import argparse

from study.config import Settings
from study.db import Database, public
from study.models import Models
from study.vector_store import VectorIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--course-id", required=True)
    parser.add_argument("--reembed", action="store_true", help="Required after changing embedding models")
    args = parser.parse_args()
    settings = Settings()
    db, models, index = Database(settings.database_url), Models(settings), VectorIndex(settings)
    try:
        with db.transaction() as session:
            db.get(session, "course", args.course_id)
            sources = [s.id for s in db.find(session, "source", args.course_id) if s.payload["status"] == "ready"]
        total = 0
        for source_id in sources:
            with db.transaction() as session:
                units = [public(u) for u in db.find(session, "unit", source_id)]
            if args.reembed:
                for offset in range(0, len(units), 16):
                    batch = units[offset:offset+16]
                    for unit, vector in zip(batch, models.embed([u["text"] for u in batch]), strict=True):
                        unit.update(embedding=vector, embedding_model=models.roles["embedding"])
            elif any(u["embedding_model"] != models.roles["embedding"] for u in units):
                raise ValueError("Embedding model changed: use --reembed")
            # Rebuildable external index first; DB identity remains authoritative on any failure.
            index.upsert(args.course_id, units)
            if args.reembed:
                with db.transaction() as session:
                    db.get(session, "course", args.course_id, lock=True)
                    for unit in units:
                        row = db.get(session, "unit", unit["id"])
                        if row.payload["text"] != unit["text"]:
                            raise ValueError("Source changed during reindex; retry")
                        row.payload = {**row.payload, "embedding": unit["embedding"],
                                       "embedding_model": unit["embedding_model"]}
            total += len(units)
        print(f"Indexed {total} units from {len(sources)} ready sources")
    finally:
        models.close()
        index.close()
        db.engine.dispose()


if __name__ == "__main__":
    main()
