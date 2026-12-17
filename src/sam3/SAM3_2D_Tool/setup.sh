#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
echo 'This creates a local .venv and downloads Python dependencies. Read vendor/SAM_LICENSE before use.'
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11 for this tested package"'
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import torch; print("CUDA:", torch.cuda.is_available()); assert torch.cuda.is_available(), "Check NVIDIA driver and WSL GPU support"'
echo 'Setup complete. Put images into input, edit prompts.txt, then run Start.bat / bash start.sh.'
