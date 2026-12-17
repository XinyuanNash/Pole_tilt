#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
  echo 'First run Setup.bat or bash setup.sh. Requires Python 3.10/3.11 with venv and an NVIDIA CUDA GPU.'
  exit 1
fi
exec .venv/bin/python -u app.py "$@"
