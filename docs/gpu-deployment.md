# One-machine NVIDIA GPU deployment

This profile runs the whole app on the Ubuntu GPU machine: API, ingestion worker,
Postgres, Redis, Qdrant, Ollama, and a vLLM reranker. The API remains bound to
`127.0.0.1:8000` on that machine. It is sized initially for the shared 48 GB RTX
PRO 5000 Blackwell shown in the 2026-10-08 `nvidia-smi` snapshot, where another
Python job uses about 17.5 GB. Model weight download sizes are not peak VRAM
usage; check `nvidia-smi` while testing.

## 1. Check the host

Run these on the GPU machine:

```sh
lsb_release -ds
nvidia-smi
docker --version
docker compose version
docker run --rm --gpus all nvidia/cuda:12.9.2-base-ubuntu24.04 nvidia-smi
```

If Docker is missing, install Docker Engine and its Compose plugin using the
[Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/). If the
last command cannot see the GPU, install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html),
then run `sudo nvidia-ctk runtime configure --runtime=docker` and
`sudo systemctl restart docker`. The host driver already reports CUDA 13.0;
the CUDA 12 runtime used by faster-whisper is compatible only if the container
test succeeds. Do not change the other Python job or its environment.

## 2. Start the stack

In the repository on the GPU machine:

```sh
cp .env.gpu.example .env
docker compose -f compose.yaml -f compose.gpu.yaml config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
docker compose -f compose.yaml -f compose.gpu.yaml ps
```

The first build and reranker download can take time. The reranker container uses
vLLM's `/rerank` API, with a small GPU allocation. Ollama is limited to two
resident models to leave room for the existing GPU job and CUDA transcription.
The initial generator is `qwen2.5:14b`, the independent verifier is
`gemma3:12b`, vision uses `qwen2.5vl:7b`, and embeddings use `bge-m3`.

Pull the exact Ollama tags named in `.env`:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull qwen2.5:14b
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull gemma3:12b
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull qwen2.5vl:7b
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull bge-m3
```

Check that the worker can use CUDA and that every model role, including the
reranker, is ready:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml exec worker python -c 'import ctranslate2; print("CUDA devices:", ctranslate2.get_cuda_device_count()); print("compute types:", ctranslate2.get_supported_compute_types("cuda"))'
curl -fsS http://127.0.0.1:8000/api/health | python3 -m json.tool
docker compose -f compose.yaml -f compose.gpu.yaml logs --tail=80 reranker worker api
nvidia-smi
```

The health response must show `models.ready: true`; HTTP 200 by itself is not
enough. If the worker reports zero CUDA devices, inspect the Toolkit setup and
its logs before uploading a video.

## 3. Run a real project smoke check

Choose a small real course PDF and a question it explicitly answers. Run:

```sh
python3 scripts/gpu_smoke.py --pdf /path/to/notes.pdf --question 'What does this PDF say about ...?'
```

The script checks role availability, Pip's independently verified script,
queued PDF ingestion, a cited tutor answer, and citation links. To exercise
GPU ASR as well, add `--video /path/to/lecture.mp4`. It creates a new smoke-test
course in the local database. A refusal on an answerable question is a model
quality failure to investigate, not a successful deployment.

Open `http://127.0.0.1:8000` on the GPU machine. If you connect from another
computer, use an SSH local port forward to its loopback port instead of
publishing the API to the network:

```sh
ssh -L 8000:127.0.0.1:8000 USER@GPU_HOST
```

Then open `http://127.0.0.1:8000` on your computer. Use Library, Tutor,
Practice, and the separate Pip explainer for manual UI checks.

## If memory or latency is tight

The concurrent Python job already uses roughly 17.5 GB of VRAM and 87% GPU
utilization in the supplied snapshot. During smoke testing, watch `nvidia-smi`
and `docker compose ... logs`. If CUDA allocation fails, reduce
`OLLAMA_MAX_LOADED_MODELS` in `compose.gpu.yaml` from `2` to `1` and restart
Ollama. This trades loading latency for headroom. If video transcription alone
fails due to contention, set `WHISPER_DEVICE=cpu` in `compose.gpu.yaml` to test
the rest of the product while preserving the GPU-hosted model stack, then retry
GPU ASR when capacity is available.

Once the complete flow is stable, compare the 14B generator with
`qwen3:30b-a3b-instruct-2507-q4_K_M` on the same human-checked questions.
That Qwen3 tag downloads about 19 GB, so use `OLLAMA_MAX_LOADED_MODELS=1` and
measure actual peak VRAM and latency before keeping it. Do not change the
embedding model after indexing a course without re-embedding/reindexing it.

## Gemma 4 option

The separate `.env.gpu-gemma4.example` profile uses `qwen3.6:27b` for
generation and `gemma4:26b-a4b-it-qat` for independent verification and
vision. The Qwen and Gemma tags download about 18–19 GB and 16 GB,
respectively; actual VRAM also includes context and runtime memory. Because the
other Python job stays active, this profile allows one Ollama model resident
at a time. To try it on a fresh GPU-host checkout, use
`cp .env.gpu-gemma4.example .env` in step 2 above, then pull these tags:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull gemma4:26b-a4b-it-qat
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull qwen3.6:27b
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama pull bge-m3
```

Restart the stack after changing `.env`, then run the same smoke test. Keep a
separate record of latency, peak VRAM, refusals and citation accuracy for the
Qwen and Gemma profiles before choosing the final configuration.
