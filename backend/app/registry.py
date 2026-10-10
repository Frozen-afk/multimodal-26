"""Model and prompt registry. SPEC §2.1, §2.2.

sync() runs at API and worker startup. It upserts each configured role's model spec
into `model_configs` and each pinned prompt template into `prompts`, and fails if a
stored row contradicts the configuration: same (name, version) with another family
or kind, or an edited template under an unchanged version.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.config import PROMPT_NAMES, Settings

PROMPTS_DIR = Path(__file__).parent / "prompts"
ROLES = ("gen", "verify", "vlm", "judge", "embed", "rerank", "asr", "parser")
# Prompts the running slice needs: a missing template fails startup. Later slices add theirs.
REQUIRED_PROMPTS = ("answer", "verify_claims", "sufficiency", "extract_concepts", "canonicalize", "group_topics",
                    "propose_prereqs", "verify_prereqs", "gen_question", "blind_answer", "mark_keypoints",
                    "pick_misconception", "describe_figure", "judge_relevance", "translate", "classify_query", "tutor_answer",
                    "verify_enrichment", "repair_lesson", "repair_equation", "interactive_visual", "verify_visual")


class RegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Registry:
    model_ids: dict[str, int]                 # role -> model_configs.id
    prompts: dict[str, tuple[int, str]]       # name -> (prompts.id, template)


def prompt_path(name: str, version: int) -> Path:
    return PROMPTS_DIR / f"{name}.v{version}.txt"


def sync(conn: psycopg.Connection, settings: Settings) -> Registry:
    model_ids: dict[str, int] = {}
    for role in ROLES:
        spec = getattr(settings, role)
        if spec is None:   # judge: optional
            continue
        conn.execute(
            "INSERT INTO model_configs (kind, name, family, version) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (name, version) DO NOTHING", (spec.kind, spec.name, spec.family, spec.version))
        row = conn.execute("SELECT id, kind, family FROM model_configs WHERE name = %s AND version = %s",
                           (spec.name, spec.version)).fetchone()
        if row["family"] != spec.family or row["kind"] != spec.kind:
            raise RegistryError(
                f"model {spec.name!r} version {spec.version!r} is registered as {row['kind']}/{row['family']}, "
                f"but {role.upper()} is configured as {spec.kind}/{spec.family}")
        model_ids[role] = row["id"]

    prompts: dict[str, tuple[int, str]] = {}
    for name in PROMPT_NAMES:
        path = prompt_path(name, settings.prompt_versions[name])
        if not path.exists():
            if name in REQUIRED_PROMPTS:
                raise RegistryError(f"prompt template missing: {path.name}")
            continue
        template = path.read_text()
        digest = hashlib.sha256(template.encode()).hexdigest()
        version = settings.prompt_versions[name]
        conn.execute(
            "INSERT INTO prompts (name, version, sha256, template) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (name, version) DO NOTHING", (name, version, digest, template))
        row = conn.execute("SELECT id, sha256 FROM prompts WHERE name = %s AND version = %s",
                           (name, version)).fetchone()
        if row["sha256"] != digest:
            raise RegistryError(f"prompt {name} v{version} was edited without a version bump")
        prompts[name] = (row["id"], template)
    return Registry(model_ids, prompts)
