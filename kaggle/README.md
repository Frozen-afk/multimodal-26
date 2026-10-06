# Running the Study Companion on Kaggle

`StudyCompanion.ipynb` runs the whole stack in one Kaggle GPU session without Docker: PostgreSQL 16 + pgvector (from
the locked `pgserver` wheel), Ollama (generator, verifier, vision, `bge-m3`), the BGE reranker and faster-whisper
(in-process), the API, the durable worker and the React frontend, behind one temporary public tunnel.

**Status: not yet run on Kaggle.** The notebook passed a structural check only (valid JSON, headings, cell order,
repository paths and commands, no embedded secrets). See `NEEDED.md` → N5.

## Import and run

1. On kaggle.com: *Create* > *New Notebook* > *File* > *Import Notebook*, then upload `kaggle/StudyCompanion.ipynb`.
2. Set up the session (next section), then run the cells in order. Each cell is marked **[REQUIRED]** or
   **[OPTIONAL]**.
3. Cell 16 prints the public URL. Open it in a browser.
4. Every cell can be run again without losing data. After a kernel restart, run cell 1 again. The services keep
   running in the background.

## Session settings

In the right sidebar, under *Session options*:

- **Accelerator:** *GPU T4 x2* is recommended. Ollama then runs on GPU 0, and the reranker and Whisper run on GPU 1.
  A single 16 GB GPU (P100 or one T4) also works: the in-process models share it. Cell 2 detects the GPU that Kaggle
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

## The repository and sample files

- **Git** (default): cell 1 sets `GIT_URL` and `GIT_REF`.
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
- the generated `.env`
- a manifest

Download the archive from the notebook's *Output* panel, or save a notebook version to keep it as output.

## Security

The API has no authentication. The tunnel URL is hard to guess, but anyone who has it can use the app and its data.
Share the URL only with people who may use it. When you finish, stop the tunnel: cell 18, `ACTION = "stop"`,
`TARGETS = ["tunnel"]`.

## Without the notebook

`scripts/run_kaggle.sh` starts the same stack from a terminal (or one `!` cell) on *GPU T4 x2*, with the generator and
vision model on GPU 0 and the verifier on GPU 1, each in its own Ollama service. `scripts/status_kaggle.sh` and
`scripts/stop_kaggle.sh` check and stop it. See README section 7. It does not open a tunnel.
