#!/bin/sh
set -eu

# CTranslate2 loads CUDA libraries from the system Python packages at runtime.
gpu_lib_paths="$(/usr/local/bin/python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(":".join((os.path.dirname(nvidia.cublas.lib.__file__), os.path.dirname(nvidia.cudnn.lib.__file__))))')"
export LD_LIBRARY_PATH="${gpu_lib_paths}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "$@"
