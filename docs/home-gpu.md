# Home-directory GPU deployment

This is the no-sudo deployment used on the shared Ubuntu GPU machine. PostgreSQL/pgserver, Ollama and the optional image
server are separate local services. The app manager builds the React frontend, serves the built files on port 15173 with
`/api` proxied to port 18080, and runs the API plus two workers. One worker handles course ingestion, taxonomy and the
question bank; the other handles voice transcription so a long bank job does not make voice wait for its next job claim.
Both use the same database job leases. The model and verification policy are unchanged.

## Prerequisites

Run these on the GPU machine from `~/Multimodal-2026`. The existing installation already has these paths:

```sh
cd ~/Multimodal-2026
export PATH="$HOME/.local/share/multimodal-runtime/bin:$PATH"
test -f .env
test -x "$HOME/.local/share/multimodal-runtime/bin/python"
test -x "$HOME/.local/share/multimodal-runtime/bin/node"
test -d frontend/node_modules
curl -fsS http://127.0.0.1:11434/api/tags
```

The `.env` must point at the running local pgserver database and the installed Ollama models. Keep `DATA_DIR=./data`.
If image generation is configured, its server on `127.0.0.1:8091` remains independent of an app restart. The manager
does not stop Ollama, PostgreSQL, the image server or another user's GPU job.

## Start, update and check

```sh
cd ~/Multimodal-2026
git pull --ff-only origin main
export PATH="$HOME/.local/share/multimodal-runtime/bin:$PATH"
python scripts/upgrade_tutor_config.py
python scripts/home_gpu.py restart
```

For the learner-aware brief/deep tutor release, run `python scripts/upgrade_tutor_config.py` before restarting. It
updates only prompt pins (including missing visual pins), retains a backup of `.env`, and preserves model settings.

```sh
python scripts/home_gpu.py status
```

`restart` builds the frontend **before** stopping the old app, then starts the API, bulk worker, voice worker and the
built frontend. It checks `/ready` and the frontend's API proxy. If a service fails, inspect `data/api.log`,
`data/bulk-worker.log`, `data/voice-worker.log` or `data/web.log`. Use `stop` or `start` instead of `restart` when needed:

```sh
python scripts/home_gpu.py stop
python scripts/home_gpu.py start
curl -fsS http://127.0.0.1:15173/api/courses
```

The app stays bound to loopback. From a Mac, use an SSH tunnel and open `http://127.0.0.1:15174`:

```sh
ssh -N -L 15174:127.0.0.1:15173 ariyan@10.8.1.109
```

The browser's microphone works on `localhost`. A second device opening the Mac's LAN IP over plain HTTP cannot use
microphone recording because browsers require a secure context; use HTTPS for a multi-device voice demo. This stack has
no authentication, so keep its ports private rather than publishing them on the open internet.

## Measure before tuning the shared GPU

Model runs made after this release record Ollama's load, prompt and generation durations in `model_runs.params.timing`.
The report summarizes real calls already made on this machine:

```sh
python scripts/inference_report.py --limit 2000
curl -fsS http://127.0.0.1:11434/api/ps
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
```

If `load s` dominates, model swapping is the bottleneck. Do not raise `OLLAMA_MAX_LOADED_MODELS` on the shared 48 GB GPU
until the generator, verifier, embedder, image server and other users' processes have enough measured VRAM headroom.
The first tuning change can then be tested against the same questions, comparing load duration, full-GPU placement,
answer validity and verifier results. The pasted inference plan's latency numbers are estimates from another machine,
not benchmark results for this one.

To reset the app's own data and uploads, stop its services first, run `python scripts/reset_gpu_session.py`, then run
`python scripts/home_gpu.py start`. The reset script checks that the database belongs to this checkout and leaves
Ollama models and the PostgreSQL cluster intact.
