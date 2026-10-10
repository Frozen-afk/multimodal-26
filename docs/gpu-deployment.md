# One shared NVIDIA GPU: fastest validation path

For the existing home-directory installation **without sudo or Docker**, use
[home-gpu.md](home-gpu.md). The instructions below are the optional container installation.

This is the active `backend/` + `frontend/` application. It runs entirely on the
Ubuntu GPU machine. Docker runs PostgreSQL/pgvector and Ollama; Python runs the
API and worker; Vite runs the React UI. The model profile is sized for the
48 GB RTX PRO 5000 Blackwell snapshot supplied on 2026-10-08, with another
Python job occupying about 17.5 GB of VRAM. Actual free memory and utilization
must be checked again at runtime.

## 1. Check the GPU and container runtime

```sh
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
docker --version
docker compose version
docker run --rm --gpus all nvidia/cuda:12.9.2-base-ubuntu24.04 nvidia-smi
python3.11 --version
node --version
```

The Docker GPU command must show the RTX PRO 5000. If it fails, use the
[NVIDIA Container Toolkit instructions](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
and run `sudo nvidia-ctk runtime configure --runtime=docker` followed by
`sudo systemctl restart docker`. Install Docker Engine/Compose from the
[Ubuntu instructions](https://docs.docker.com/engine/install/ubuntu/) if needed.
The locked backend dependencies target Python 3.11 on Linux x86-64. Use Node
22.22+ or 24 for the frontend.

## 2. Configure and download the model stack

On the GPU machine, clone this repository if needed, or update an existing
checkout with `git pull --ff-only origin main`. Run the following commands from
the repository root. If an old `.env` exists, save it before replacing it with
this profile because the previous app used different settings.

```sh
cp .env.gpu.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull qwen3.6:27b
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull gemma4:26b-a4b-it-qat
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull bge-m3
```

Qwen3.6 27B generates; Gemma 4 26B A4B independently verifies and reads
course figures; BGE-M3 embeds. Ollama keeps only one model loaded at a time.
The reranker, Docling parser and Whisper ASR run on CPU for this first live
validation. This leaves GPU headroom for the other Python job and avoids a
CUDA 12/13 library conflict during the first install. We can move ASR to the
GPU after the main learning flow passes. The `.env` profile requires
cross-family verification and enables provisional thresholds for the initial
smoke run; those thresholds still need calibration before final evaluation.

## 3. Install and test the backend

```sh
sudo apt-get update
sudo apt-get install -y ffmpeg libreoffice-impress fonts-noto
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r backend/requirements.lock
python -m pip install --no-deps -e backend
cd frontend && npm ci && cd ..
python -m app.devices
python -m app.smoke --only ollama,models,generator,verifier,vision,embedding,reranker
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama ps
nvidia-smi
```

The smoke command tests the actual model outputs and, for configured GPU
roles, checks whether Ollama loaded the model fully in VRAM. It must exit 0.
`ollama ps` should show `100% GPU` for the currently loaded model. This is a
plumbing check, not a claim that answers are correct. The install is large;
keep the terminal session open or use `tmux`.

Once smoke passes, run `PYTHONPATH=backend pytest -q backend/tests` to check the
backend against the live pgvector database. The test database user needs
`CREATEDB`; the supplied `tutor` role has it in the Compose database.

## 4. Run the app and student journey

Use three terminals in the repository root with the same `.env`:

```sh
. .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```sh
. .venv/bin/activate
python -m app.worker
```

```sh
cd frontend
npm run dev -- --host 127.0.0.1
```

Check `curl -fsS http://127.0.0.1:8000/ready`. Then open
`http://127.0.0.1:5173` on that machine. Upload a short PDF with an explicit
answerable question, wait for the course to reach ready, ask that question,
open its citation, generate a quiz, answer it, and read the report. Repeat
with a PPTX and a short lecture video. Record any false refusal, unsupported
claim, failed citation, job error, and the `nvidia-smi` peak.

If viewing from another machine, tunnel the localhost ports over SSH:

```sh
ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 USER@GPU_HOST
```

The API, database and Ollama remain loopback-bound. Do not expose this
unauthenticated development stack directly to the internet.

## Generated learning visuals

Interactive visuals (SPEC §8.3) are the normal visual explanation in chat and need no image model. The static illustration
described here is their fallback: the “Generate visual” button appears only when the tutor decides that a picture would help
but no interactive component can show it, or when `INTERACTIVE_VISUALS=false`.

The tutor can generate an illustration from **shown, verified course claims** when the learner presses “Generate visual.”
The illustration is cached per answer, labelled AI-generated, and linked to the original cited passages. It is never
used as retrieval evidence or treated as a verified source. Figures cropped from uploaded PDFs remain available too.

The three Ollama models in this deployment do not generate images. The optional local image server uses the official
[Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) Diffusers pipeline. Its image generator has 7B parameters
and a separate text encoder, so install it in its own home-directory environment and use CPU offload on this shared GPU.
Review the model's [Qwen Research License](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/LICENSE) before use.

On the GPU machine, from the repository root (replace the `micromamba` path if yours differs):

```sh
"$HOME/.local/bin/micromamba" create -y -p "$HOME/.local/share/multimodal-image" -c conda-forge python=3.11 pip
image_python="$HOME/.local/share/multimodal-image/bin/python"
"$image_python" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$image_python" -m pip install -U 'transformers>=5.17' accelerate fastapi uvicorn pillow huggingface_hub
"$image_python" -m pip install 'git+https://github.com/huggingface/diffusers.git'
mkdir -p data/huggingface
nohup env HF_HOME="$PWD/data/huggingface" CUDA_VISIBLE_DEVICES=0 \
  "$image_python" -m uvicorn scripts.image_server:app --host 127.0.0.1 --port 8091 \
  > data/image-server.log 2>&1 &
echo $! > data/image-server.pid
```

The first start downloads and loads model weights; watch `tail -f data/image-server.log`. The server is ready when
`curl -fsS http://127.0.0.1:8091/health` returns `{"status":"ready",...}`. Verify one actual generation:

```sh
curl -fsS http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1","prompt":"Two groups of colored dots separated by a clear gap, clean educational schematic, no text","size":"1024x1024","num_inference_steps":40,"seed":42}' \
  | "$image_python" -c 'import base64,json,sys; open("data/image-smoke.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
file data/image-smoke.png
```

Keep the server bound to loopback. Then add to
the app's `.env`:

```dotenv
IMAGE_BASE_URL=http://127.0.0.1:8091/v1
IMAGE_MODEL=Qwen/Qwen-Image-2.1
IMAGE_TIMEOUT_SECONDS=900
IMAGE_SIZE=1024x1024
```

Restart the **API** so it reads these settings. The button then appears on new tutor answers with supported course
claims. Image generation may take minutes and shares the GPU with Ollama; watch `nvidia-smi` and the image-server log.
If the model cannot fit even with CPU offload, keep `IMAGE_BASE_URL` and `IMAGE_MODEL` unset until there is enough free
memory. The rest of the tutor continues to work.
