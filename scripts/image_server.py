"""Loopback-only Qwen-Image-2.1 server for the study companion.

Install image dependencies in a separate home-directory environment. This
process keeps the model in CPU RAM with Diffusers model offload, uses the GPU
only while generating, and accepts one request at a time. It never needs sudo.
Run: uvicorn scripts.image_server:app --host 127.0.0.1 --port 8091
"""

from __future__ import annotations

import base64
import io
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL = os.environ.get("IMAGE_SERVER_MODEL", "Qwen/Qwen-Image-2.1")
_lock = threading.Lock()


class ImageRequest(BaseModel):
    model: str = MODEL
    prompt: str = Field(min_length=1, max_length=3000)
    n: int = Field(default=1, ge=1, le=1)
    size: str = "1024x1024"
    num_inference_steps: int = Field(default=40, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    response_format: str = "b64_json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch
    from diffusers import QwenImage21Pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("The image server needs a visible NVIDIA GPU")
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    app.state.pipe = pipe
    yield
    del app.state.pipe
    torch.cuda.empty_cache()


app = FastAPI(title="Local study image server", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready", "model": MODEL}


@app.post("/v1/images/generations")
def generate(body: ImageRequest):
    if body.model != MODEL or body.response_format != "b64_json":
        raise HTTPException(422, "unsupported image model or response format")
    if body.size not in ("1024x1024", "1024x768", "768x1024"):
        raise HTTPException(422, "unsupported image size")

    import torch

    width, height = map(int, body.size.split("x"))
    with _lock, torch.inference_mode():
        generator = torch.Generator("cuda").manual_seed(body.seed)
        image = app.state.pipe(prompt=body.prompt, width=width, height=height,
                               num_inference_steps=body.num_inference_steps, generator=generator).images[0]
        output = io.BytesIO()
        image.convert("RGB").save(output, format="PNG")
        torch.cuda.empty_cache()
    return {"data": [{"b64_json": base64.b64encode(output.getvalue()).decode()}]}
