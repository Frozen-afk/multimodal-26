"""Device policy: where each role's model must run, and the proof that it ran there.

A role's `DEVICE` (`GEN__DEVICE`, `RERANK__DEVICE`, ...) is `cpu` or `cuda:N`, where N is the PHYSICAL GPU: the
nvidia-smi index, which is CUDA's own numbering only under CUDA_DEVICE_ORDER=PCI_BUS_ID. A process started with
CUDA_VISIBLE_DEVICES sees a renumbered subset: with CUDA_VISIBLE_DEVICES=1, physical GPU 1 is `cuda:0` inside that
process. `visible_device` does that translation and fails when the GPU is hidden from the process; nothing falls back.

No DEVICE = the library's own choice, as before (the local profile). In-process models (reranker, Whisper, Docling,
the embedder with EMBED_BACKEND=local) are loaded on their DEVICE. Endpoint models (generator, verifier, vision) run
where the endpoint's process puts them: DEVICE states the GPU that process is pinned to, and `python -m app.smoke`
checks it against nvidia-smi.

    python -m app.devices      print the assignment of every role for the current settings and process
"""

import logging
import os
import re
import shutil
import subprocess

log = logging.getLogger("devices")

DEVICE = re.compile(r"cpu|cuda:\d+")
ENDPOINT_ROLES = ("gen", "verify", "vlm", "judge")
ROLES = (*ENDPOINT_ROLES, "embed", "rerank", "asr", "parser")
# nvidia-smi memory.used moves by tens of MiB on its own; the smallest model here (Whisper tiny) takes more than this.
TOLERANCE_MIB = 300


class DeviceError(RuntimeError):
    pass


def visible_device(device: str, env=None) -> str:
    """Physical `cpu` / `cuda:N` -> the name this process must use."""
    if device == "cpu":
        return device
    n = device.removeprefix("cuda:")
    visible = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return device
    ids = [x.strip() for x in visible.split(",") if x.strip()]
    if n not in ids:
        raise DeviceError(f"physical GPU {n} is not visible to this process (CUDA_VISIBLE_DEVICES={visible!r})")
    return f"cuda:{ids.index(n)}"


def resolve(role: str, device: str) -> str:
    """`visible_device`, logged: called when an in-process model loads."""
    dev = visible_device(device)
    log.info("%s: loading on physical %s, visible to pid %s as %s", role, device, os.getpid(), dev)
    return dev


def gpu_used() -> dict[int, int]:
    """{physical GPU index: MiB used} from nvidia-smi; {} when there is none."""
    if not shutil.which("nvidia-smi"):
        return {}
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return {}
    return {int(i): int(u) for i, u in (line.split(",") for line in r.stdout.strip().splitlines())}


def is_endpoint(settings, role: str) -> bool:
    return role in ENDPOINT_ROLES or (role == "embed" and settings.embed_backend == "endpoint")


def describe(settings) -> list[str]:
    """One line for this process and one per role: physical device and what this process calls it. Raises DeviceError
    when an in-process role is assigned a GPU this process cannot see."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    seen = ("every GPU visible" if visible is None else "no GPU visible" if not visible.strip() else
            ", ".join(f"physical GPU {p.strip()} = cuda:{i}" for i, p in enumerate(visible.split(","))))
    lines = [f"devices: pid {os.getpid()}, CUDA_VISIBLE_DEVICES={'unset' if visible is None else repr(visible)} ({seen})"]
    for role in ROLES:
        spec = getattr(settings, role)
        if spec is None:
            continue
        if is_endpoint(settings, role):
            where = f"endpoint {spec.base_url or settings.llm_base_url}"
            dev = f"physical {spec.device} (pinned by the endpoint's process)" if spec.device else "not assigned"
        else:
            where = "in-process"
            dev = (f"physical {spec.device}, visible here as {visible_device(spec.device)}" if spec.device
                   else "not assigned (library default)")
        lines.append(f"devices: {role:6} {spec.name}: {where}, {dev}")
    return lines


def violations(device: str, before: dict[int, int], after: dict[int, int], loaded: dict | None = None) -> list[str]:
    """Why one model call broke its policy `device`; empty = it held. `before`/`after` are gpu_used() around the call.
    `loaded` is the endpoint's own report of the model ({size, size_vram} in bytes, Ollama /api/ps) for an endpoint
    role, measured with nothing else loaded on that endpoint; None for an in-process model loaded by this call."""
    want = None if device == "cpu" else int(device.removeprefix("cuda:"))
    if not after:
        return [] if want is None else ["nvidia-smi is not available: the placement cannot be proven"]
    out = []
    grew = {i: after[i] - before.get(i, 0) for i in after}
    if want is not None and want not in after:
        return [f"physical GPU {want} does not exist (nvidia-smi lists {sorted(after)})"]
    if loaded is not None:
        size, vram = loaded.get("size", 0), loaded.get("size_vram", 0)
        if want is None and vram:
            out.append(f"the endpoint holds {vram >> 20} MiB of it in VRAM")
        if want is not None and vram < size:
            out.append(f"only {vram >> 20} of {size >> 20} MiB are in VRAM: the endpoint fell back to the CPU")
        if want is not None and after[want] < (vram >> 20) // 2:
            out.append(f"physical GPU {want} holds {after[want]} MiB, less than the model: it is not there")
    elif want is not None and grew[want] <= 0:
        out.append(f"nothing was allocated on physical GPU {want}: the model fell back to another device")
    out += [f"unexpected allocation on physical GPU {i}: +{d} MiB" for i, d in grew.items()
            if i != want and d > TOLERANCE_MIB]
    return out


if __name__ == "__main__":
    from app.config import Settings

    print("\n".join(describe(Settings())))
    print("devices: nvidia-smi MiB used per physical GPU:", gpu_used() or "nvidia-smi not available")
