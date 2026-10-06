#!/usr/bin/env bash
# Kaggle profile (two GPUs): see scripts/kaggle_stack.py and README section 7. Extra arguments are passed through.
exec python3 "$(dirname "$0")/kaggle_stack.py" status "$@"
