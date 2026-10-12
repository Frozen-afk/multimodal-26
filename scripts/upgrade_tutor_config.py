"""Upgrade only prompt pins in an existing .env, preserving model settings and secrets."""

import argparse
import ast
import json
import os
import shutil
import stat
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from app.config import DEFAULT_PROMPT_VERSIONS, MIN_PROMPT_VERSIONS


def upgrade(path: Path) -> bool:
    lines = path.read_text().splitlines()
    indexes = [i for i, line in enumerate(lines) if line.startswith("PROMPT_VERSIONS=")]
    if len(indexes) > 1:
        raise ValueError("duplicate PROMPT_VERSIONS settings; resolve them before upgrading")
    pins = {}
    if indexes:
        raw = lines[indexes[0]].split("=", 1)[1].strip()
        if raw.startswith(("'", '"')):
            raw = ast.literal_eval(raw)
        pins = json.loads(raw)
        if not isinstance(pins, dict):
            raise ValueError("PROMPT_VERSIONS must be a JSON object")
    updated = {**DEFAULT_PROMPT_VERSIONS, **pins}
    updated.update({n: max(updated[n], v) for n, v in MIN_PROMPT_VERSIONS.items()})   # oldest the code supports
    line = "PROMPT_VERSIONS=" + json.dumps(updated, separators=(",", ":"))
    if indexes and lines[indexes[0]] == line:
        return False
    backup = path.with_name(path.name + ".before-tutor-v4-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"))
    shutil.copy2(path, backup)
    if indexes:
        lines[indexes[0]] = line
    else:
        lines.append(line)
    mode = stat.S_IMODE(path.stat().st_mode)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write("\n".join(lines) + "\n")
    os.chmod(temporary, mode)
    temporary.replace(path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    print("Prompt pins upgraded; backup retained. Restart API and workers." if upgrade(args.env_file)
          else "Prompt pins already current.")


if __name__ == "__main__":
    main()
