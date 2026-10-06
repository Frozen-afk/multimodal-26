# Running the Study Companion on Kaggle

`StudyCompanion.ipynb` runs the whole stack in one Kaggle GPU session without Docker: PostgreSQL 16 + pgvector (from
the locked `pgserver` wheel), Ollama (generator, verifier, vision, `bge-m3`), the BGE reranker and faster-whisper
(in-process), the API, the durable worker and the React frontend, behind one temporary public tunnel.

**Status: not yet run on Kaggle.** The notebook passed a structural check only (valid JSON, headings, cell order,
repository paths and commands, no embedded secrets). Its runtime-settings code (cell 1) is tested by
`backend/tests/test_kaggle_notebook.py`. See `NEEDED.md` → N5.

## Import and run

1. On kaggle.com: *Create* > *New Notebook* > *File* > *Import Notebook*, then upload `kaggle/StudyCompanion.ipynb`.
2. Set up the session (next section), then run the cells in order. Each cell is marked **[REQUIRED]** or
   **[OPTIONAL]**.
3. Cell 16 prints the public URL. Open it in a browser.
4. Every cell can be run again without losing data. After a kernel restart, run cell 1 again. The services keep
   running in the background.

## Session settings

In the right sidebar, under *Session options*:

- **Accelerator:** *GPU T4 x2* is recommended. Both GPUs are used: one Ollama service sees GPU 0 and GPU 1 and keeps
  up to 3 models loaded, each whole on one GPU, so the generator and the verifier sit on different GPUs instead of
  swapping. Ollama leaves `OLLAMA_RESERVE_GIB` (cell 1, default 4) free on each GPU; the reranker and Whisper run on
  GPU 1 in that space. A single 16 GB GPU (P100 or one T4) also works: one Ollama model at a time, the in-process models
  share the GPU. Cell 2 detects the GPU that Kaggle
  assigned. Cell 12 tests whether torch and faster-whisper can use it. If they cannot, they run on the CPU and ASR
  uses the `small` model.
- **Internet:** *On*. This needs a phone-verified Kaggle account. Cell 2 fails if any download host cannot be reached.
- **Persistence** (optional): *Files only* keeps `/kaggle/working` between sessions. Otherwise, use the backup
  archive.

## Kaggle Secrets (*Add-ons* > *Secrets*)

All secrets are optional. The notebook reads them with `kaggle_secrets`. It never prints them or writes them to disk.

| Secret | When it is needed |
|---|---|
| `GITHUB_TOKEN` | The repository is private and you clone it with git. Use a read-only fine-grained token. |
| `HF_TOKEN` | Hugging Face rate-limits anonymous downloads of the reranker, Whisper or Docling models. |

The tunnel is a Cloudflare quick tunnel, which needs no token or account.

## Cell order

| When | Cells |
|---|---|
| First session | 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16; then 20 (optional E2E) and 21 (backup) |
| New session from a backup | 1–7, 8 (restore), 9–16 |
| After a kernel restart | 1, then continue where you stopped (services keep running) |
| After changing the runtime settings | 1, 23 (apply/repair), 24 (restart API and worker), 25 (check) |
| A check failed | 22 (show), 26 (diagnostics), then 23, 24, 25 |

Optional at any time: 17 (logs), 18 (start/stop/restart), 19 (dead jobs), 22 (show runtime settings).

## Runtime settings (`kaggle.env`)

The API and worker read `/kaggle/working/repo/.env`. On Kaggle it is a symlink to the persistent file
`/kaggle/working/study-companion/kaggle.env`. Cell 3 creates that file from `config/kaggle.env.example`. Then cell 1,
cell 3, cell 13, cell 23 and every cell that starts a service synchronise it:

- `DATABASE_URL`, `DATA_DIR`, `LLM_PROVIDER`, `LLM_BASE_URL` and `PROMPT_VERSIONS` are reset from the template.
- Keys missing from the file are added from the template.
- The model keys come from cells 11 and 12.
- `KAGGLE_DEV_OVERRIDES` in cell 1 is applied last. The default is `ALLOW_PROVISIONAL_THRESHOLDS=true`, so chat works
  before thresholds are calibrated. `/ready` then lists the provisional warning.
- Every other line you edited is kept. Keys that the current code does not accept are commented out, not deleted.
- A changed file is backed up first as `kaggle.env.bak-<time>`.

The result is exported into the kernel's environment. Its checksum is put into the environment of each service the
notebook starts. Cell 14 restarts an API or worker that was started with an older checksum. Then it checks that the
file, the kernel, the API and worker process environments, the worker's start-up log and `/ready` agree. If they do
not, the cell fails and lists each disagreement.

**Changing `.env.example` or `config/kaggle.env.example` alone does not change an existing `kaggle.env`, and it does
not change running services.** Run cell 23 (or 13), then cell 24. To change a value yourself, edit `kaggle.env` and
run cells 23 and 24. Local and production defaults are unchanged: `ALLOW_PROVISIONAL_THRESHOLDS=false` in
`.env.example` and in the code. To require calibrated thresholds on Kaggle, remove the entry from
`KAGGLE_DEV_OVERRIDES` (cell 1), then run cells 1, 23 and 24. Cell 20 then calibrates before it asks its question.

## The repository and sample files

- **Git** (default): cell 1 sets `GIT_URL` and `GIT_REF`. The checkout is at `/kaggle/working/repo`. Cell 1 moves a
  checkout made by an earlier version of the notebook (`/kaggle/working/study-companion/repo`) there.
- **Kaggle Dataset**: upload the repository as a **zip**, so that dotfiles such as `.env.example` are kept. Do not
  include `node_modules`, `.venv` or `.env`. Attach the dataset with *Add Input*. With `REPO_SOURCE = "auto"`, cell 3
  uses the dataset when it finds one.
- **Course files**: a private dataset with at least one `.pdf`, one `.pptx` and one `.mp4`/`.webm`/`.mkv`. Set
  `SAMPLE_DIR = "/kaggle/input/<dataset>"` in cell 1. Without it, the end-to-end test (cell 20) uses the repository's
  `eval/gold/corpus/intro_ml.pdf`. It also generates a 3-slide `.pptx` with LibreOffice and a short narrated video with
  `espeak-ng` and FFmpeg.

## Expected resources

| Resource | Use |
|---|---|
| GPU | about 3–8 GB for the active Ollama model (one at a time, `OLLAMA_MAX_LOADED_MODELS=1`), plus about 5 GB for Whisper `large-v3` and the reranker. The model tier is chosen from VRAM (cell 11): `default` (the repository's models) at 14 GB or more, `small` (vision model `qwen2.5vl:3b`) at 8 GB or more |
| Disk | about 35 GB in `/kaggle/tmp` or `/tmp` for the venv, Node, Ollama models and caches. These are outside `/kaggle/working`, which has a 20 GB limit. `/kaggle/working` holds the repository, database, uploads, logs and backup |
| RAM | about 24 GB or more (Kaggle gives about 30 GB) |
| Time | first setup takes about 30–60 minutes (packages and about 12 GB of models). The E2E test takes about 30–120 minutes. A Kaggle GPU session ends after 12 hours, and the weekly GPU quota applies |

## Recovering from an interruption

- **Chat fails with `no calibrated 'sufficiency' threshold`:** the running services have
  `ALLOW_PROVISIONAL_THRESHOLDS=false`. Run cells 1, 23, 24 and 25.
- **Kernel restart, same session:** run cell 1, then cell 18 (`ACTION = "status"`). Restart any stopped service with
  cell 18, or run cells 14 and 16 again. A restarted tunnel has a new URL.
- **A service or job failed:** check cell 17 (logs), cell 18 (restart) and cell 19 (list dead jobs, then retry them
  with `RETRY_DEAD = True`). An interrupted worker job is not lost: its lease expires and the job runs again under
  fencing.
- **New session:** first make sure the previous session ran cell 21. Add that session's output (or a dataset that
  contains `study-companion-output.tar.gz`) as input. Run cells 1–7, then cell 8 (restore), then cells 9–16.
  Thresholds are tied to each model's digest. If Ollama serves a different digest now, calibrate again (cell 20 does
  this).

## Downloading the backup

Run cell 21. It writes `/kaggle/working/study-companion-output.tar.gz`, which contains:

- a `pg_dump` of the database
- the uploaded files
- all logs
- `eval/results`
- `kaggle.env` (the runtime settings; it holds no secrets)
- a manifest

Download the archive from the notebook's *Output* panel, or save a notebook version to keep it as output.

## Security

The API has no authentication. The tunnel URL is hard to guess, but anyone who has it can use the app and its data.
Share the URL only with people who may use it. When you finish, stop the tunnel: cell 18, `ACTION = "stop"`,
`TARGETS = ["tunnel"]`.
