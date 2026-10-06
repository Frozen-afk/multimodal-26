# Running the Study Companion on Kaggle

`StudyCompanion.ipynb` runs the whole stack in one Kaggle GPU session without Docker: PostgreSQL 16 + pgvector (from
the locked `pgserver` wheel), two Ollama services (generator and vision on GPU 0, verifier on GPU 1), the BGE-M3
embedder, the BGE reranker and faster-whisper (in-process, on the CPU), the API, the durable worker and the React
frontend, behind one temporary public tunnel.

**Status: this version has not run on Kaggle.** An earlier version ran there and failed with a CUDA out-of-memory
error; the device policy below is the fix. The notebook passed a structural check only (valid JSON, headings, cell
order, repository paths and commands, no embedded secrets). Its runtime-settings and device code (cell 1) is tested by
`backend/tests/test_kaggle_notebook.py`, the placement checks by `backend/tests/test_devices.py`, both without a GPU.
See `NEEDED.md` → N5.

## Import and run

1. On kaggle.com: *Create* > *New Notebook* > *File* > *Import Notebook*, then upload `kaggle/StudyCompanion.ipynb`.
2. Set up the session (next section), then run the cells in order. Each cell is marked **[REQUIRED]** or
   **[OPTIONAL]**.
3. Cell 16 prints the public URL. Open it in a browser.
4. Every cell can be run again without losing data. After a kernel restart, run cell 1 again. The services keep
   running in the background.

## Session settings

In the right sidebar, under *Session options*:

- **Accelerator:** *GPU T4 x2* is required. Cell 2 fails with one GPU: the device policy below needs GPU 0 and GPU 1.
- **Internet:** *On*. This needs a phone-verified Kaggle account. Cell 2 fails if any download host cannot be reached.
- **Persistence** (optional): *Files only* keeps `/kaggle/working` between sessions. Otherwise, use the backup
  archive.

## Device policy

GPU numbers are physical: the nvidia-smi index. Every process gets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA uses the
same numbers.

| Device | Models | Process | `CUDA_VISIBLE_DEVICES` |
|---|---|---|---|
| physical GPU 0 | generator and vision model, one in memory at a time | `ollama`, port 11434 | `0` |
| physical GPU 1 | verifier only | `ollama-verify`, port 11435 | `1` |
| CPU | BGE-M3 embedder, BGE reranker, Whisper, Docling | API, worker, smoke test, eval scripts | empty |

- CUDA renumbers the GPUs that a process may see, from 0. Inside `ollama-verify`, physical GPU 1 is `cuda:0`. The
  notebook prints both names when it starts a service.
- A service cannot use a GPU that it cannot see. The API and the worker see none, so no supporting model can take
  VRAM from an Ollama model. This is the fix for the CTranslate2 `CUDA out of memory` failure: Whisper `large-v3` and
  the reranker were on GPU 1 together with an Ollama model.
- `kaggle.env` states the same policy to the app: `GEN__DEVICE=cuda:0`, `VLM__DEVICE=cuda:0`, `VERIFY__DEVICE=cuda:1`,
  `VERIFY__BASE_URL=http://127.0.0.1:11435/v1`, `EMBED_BACKEND=local`, and `cpu` for `EMBED__DEVICE`, `RERANK__DEVICE`,
  `ASR__DEVICE` and `PARSER__DEVICE`. The notebook resets these keys on every sync. The app loads each in-process
  model with exactly that device, and the API and the worker log the assignment at start.
- Proof, not configuration: `python -m app.smoke` checks one role at a time and reads nvidia-smi memory before and
  after each check (cells 11, 12 and 15). A generator, vision model or verifier check fails unless Ollama reports the
  model fully in VRAM, the role's physical GPU holds it and the other GPU did not grow. An embedder, reranker or ASR
  check fails if any GPU grew. The vision check empties GPU 0 first; it does not need the generator in memory.
- Cell 14 and cell 25 fail if a running service has another `CUDA_VISIBLE_DEVICES` than the table says.
- Run the smoke test while no job is being processed. It unloads the Ollama models, and a model that the worker loads
  during a check counts as an unexpected allocation.

**ASR model.** Whisper runs on the CPU; start-up never needs it on a GPU. `ASR_MODEL` in cell 1 is `large-v3` by
default: use it for quality validation. It is slower than real time on Kaggle's CPUs. For faster development runs set
`ASR_MODEL = "small"` (or `"base"`), then run cells 1, 12, 23 and 24. `ASR_COMPUTE_TYPE` is `int8` by default;
`float32` is the unquantized reference and about twice as slow.

**Embeddings.** The embedder is now `BAAI/bge-m3` in-process, not Ollama's `bge-m3`. The registry treats it as another
model. Thresholds calibrated for the Ollama embedder do not apply to it. Do not mix its vectors with vectors that the
Ollama embedder wrote into a restored database: ingest those sources again.

## Kaggle Secrets (*Add-ons* > *Secrets*)

All secrets are optional. The notebook reads them with `kaggle_secrets`. It never prints them or writes them to disk.

| Secret | When it is needed |
|---|---|
| `GITHUB_TOKEN` | The repository is private and you clone it with git. Use a read-only fine-grained token. |
| `HF_TOKEN` | Hugging Face rate-limits anonymous downloads of the embedder, reranker, Whisper or Docling models. |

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
- The device policy keys are reset from the template (see *Device policy*).
- The model keys come from cell 11, and the ASR keys from `ASR_MODEL` and `ASR_COMPUTE_TYPE` in cell 1.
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
| GPU | GPU 0: about 3–8 GB for the generator or the vision model (one at a time, `OLLAMA_MAX_LOADED_MODELS=1`). GPU 1: about 3–5 GB for the verifier. Nothing else uses a GPU. The model tier is chosen from the smaller GPU (cell 11): `default` (the repository's models) at 14 GB or more, `small` (vision model `qwen2.5vl:3b`) at 8 GB or more |
| Disk | about 35 GB in `/kaggle/tmp` or `/tmp` for the venv, Node, Ollama models and caches. These are outside `/kaggle/working`, which has a 20 GB limit. `/kaggle/working` holds the repository, database, uploads, logs and backup |
| RAM | about 24 GB or more (Kaggle gives about 30 GB). The API and the worker each hold their own copy of the CPU models they use: embedder and reranker about 2.3 GB each, Whisper `large-v3` about 2–3 GB, Docling |
| CPU | embedding, reranking, ASR and PDF layout run on Kaggle's 4 CPU cores. Ingestion and chat are slower than with those models on a GPU |
| Time | first setup takes about 30–60 minutes (packages and about 12 GB of models). The E2E test takes about 30–120 minutes. A Kaggle GPU session ends after 12 hours, and the weekly GPU quota applies |

## Recovering from an interruption

- **Chat fails with `no calibrated 'sufficiency' threshold`:** the running services have
  `ALLOW_PROVISIONAL_THRESHOLDS=false`. Run cells 1, 23, 24 and 25.
- **Kernel restart, same session:** run cell 1, then cell 18 (`ACTION = "status"`). Restart any stopped service with
  cell 18, or run cells 14 and 16 again. A restarted tunnel has a new URL.
- **`CUDA out of memory`, or a device-policy failure in a smoke check:** run cell 25. It lists each service's
  `CUDA_VISIBLE_DEVICES` and the memory used on each GPU. Restart a service that has the wrong value with cell 18. If
  the worker was busy, stop it (cell 18), run the smoke cell again and start it.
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
