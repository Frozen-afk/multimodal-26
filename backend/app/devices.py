"""Device placement for the in-process models (reranker, ASR, embedder with EMBED_BACKEND=local). README section 7.

A role's DEVICE is `auto`, `cpu`, `cuda` (the first GPU this process sees) or `cuda:N` (physical GPU N, translated through
CUDA_VISIBLE_DEVICES). `auto` uses a GPU when one is visible, else the CPU with a logged warning. An explicit GPU that
this process cannot see raises DeviceError, unless ALLOW_CPU_FALLBACK=true: then the CPU is used and a warning logged.
A CPU fallback is never silent.
"""

import logging
import os
import re

log = logging.getLogger("devices")
DEVICE_PATTERN = re.compile(r"auto|cpu|cuda(:\d+)?")


class DeviceError(RuntimeError):
    """The configured GPU is not usable by this process and CPU fallback is not allowed."""


def cuda_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def resolve(device: str, role: str, *, allow_cpu_fallback: bool, count: int | None = None,
            visible: str | None = None) -> str:
    """`cpu` or `cuda:<index in this process>`. `count` and `visible` default to torch and CUDA_VISIBLE_DEVICES."""
    if device == "cpu":
        return "cpu"
    count = cuda_count() if count is None else count
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    if device == "auto":
        if count:
            return "cuda:0"
        log.warning("%s: no CUDA GPU visible, running on the CPU (DEVICE=auto)", role)
        return "cpu"
    want = device.partition(":")[2]
    if not want:
        idx = 0
    elif visible is None:   # no CUDA_VISIBLE_DEVICES: this process sees every GPU in physical order
        idx = int(want)
    else:
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        idx = ids.index(want) if want in ids else None
    if idx is not None and idx < count:
        return f"cuda:{idx}"
    why = f"{role}: DEVICE={device} but this process sees {count} CUDA GPU(s) (CUDA_VISIBLE_DEVICES={visible!r})"
    if not allow_cpu_fallback:
        raise DeviceError(f"{why}; fix the GPU or set ALLOW_CPU_FALLBACK=true to run this role on the CPU")
    log.warning("%s; ALLOW_CPU_FALLBACK=true: running on the CPU", why)
    return "cpu"
