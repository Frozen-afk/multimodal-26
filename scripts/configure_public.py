"""Configure persistent auth and exact public hosts for an HTTPS deployment; never prints secrets."""

import argparse
import re
import secrets
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse


def configure(path, host_values):
    hosts = []
    for value in host_values:
        parsed = urlparse(value if "://" in value else "https://" + value)
        host = parsed.hostname
        if parsed.scheme != "https" or not host or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
            raise ValueError("supply an exact HTTPS hostname or URL, without wildcards")
        if host not in hosts:
            hosts.append(host)
    lines = path.read_text().splitlines()
    keys = ("JWT_SECRET_KEY", "COOKIE_SECURE", "WEB_ALLOWED_HOSTS")
    indices = {k: [i for i, line in enumerate(lines) if line.startswith(k + "=")] for k in keys}
    if any(len(v) > 1 for v in indices.values()):
        raise ValueError("duplicate public/auth settings; resolve them before configuring")
    old_secret = lines[indices["JWT_SECRET_KEY"][0]].split("=", 1)[1].strip().strip("\"'") if indices["JWT_SECRET_KEY"] else ""
    if old_secret and len(old_secret) < 32:
        raise ValueError("existing JWT_SECRET_KEY is too short; replace it with a random value of at least 32 characters")
    values = {"JWT_SECRET_KEY": old_secret or secrets.token_urlsafe(48), "COOKIE_SECURE": "true",
              "WEB_ALLOWED_HOSTS": ",".join(hosts)}
    backup = path.with_name(path.name + ".before-public-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"))
    shutil.copy2(path, backup)
    backup.chmod(0o600)
    for key, value in values.items():
        line = key + "=" + value
        if indices[key]:
            lines[indices[key][0]] = line
        else:
            lines.append(line)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write("\n".join(lines) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", action="append", required=True, help="public HTTPS hostname/URL; repeat for additional hosts")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    configure(args.env_file, args.host)
    print("Exact public hosts and secure cookies configured; JWT secret retained or generated privately. Restart services.")


if __name__ == "__main__":
    main()
