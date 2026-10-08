"""Child process for the kill/restart test: a real worker with slow fake embeddings."""

import threading
import time

from fakes import FakeChat, FakeEmbedder, FakeReranker
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings
from app.ingest.jobs import make_ingest_source
from app.llm import Models
from app.worker import Worker


def run(settings_dict: dict, delay: float) -> None:
    settings = Settings(_env_file=None, **settings_dict)
    pool = ConnectionPool(settings.database_url, min_size=1, max_size=6, kwargs={"row_factory": dict_row}, open=True)
    models = Models(settings, pool, chat=FakeChat(), embedder=FakeEmbedder(delay=lambda: time.sleep(delay)),
                    reranker=FakeReranker())
    Worker(pool, settings, handlers={"ingest_source": make_ingest_source(settings, models)}, name="doomed").run(
        threading.Event())
