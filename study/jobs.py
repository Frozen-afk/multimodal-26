from study.config import Settings
from study.db import Database
from study.models import Models


def build_bank(job_id):
    from study.assessment import generate_bank

    settings = Settings()
    db = Database(settings.database_url)
    models = Models(settings)
    try:
        with db.transaction() as session:
            job = db.get(session, "job", job_id)
            job.payload = {**job.payload, "status": "running"}
            args = job.payload["request"]
        ids = generate_bank(
            db, models, args["course_id"], args.get("concept_ids", []), args["types"], args["count"]
        )
        with db.transaction() as session:
            job = db.get(session, "job", job_id)
            job.payload = {
                **job.payload,
                "status": "complete",
                "approved": len(ids),
                "requested": args["count"],
            }
    except Exception as exc:
        with db.transaction() as session:
            job = db.get(session, "job", job_id)
            job.payload = {**job.payload, "status": "failed", "error": str(exc)[:500]}
    finally:
        models.close()
        db.engine.dispose()
