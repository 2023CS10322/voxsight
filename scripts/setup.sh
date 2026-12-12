#!/usr/bin/env bash
# One-shot setup: venv, dependencies, model download, benchmark assets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt pytest
if [[ "$(uname)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  .venv/bin/pip install -q -r requirements-mlx.txt
  .venv/bin/pip install -q --no-deps mlx-vlm==0.3.3
fi
# Silero VAD ships inside the PyPI wheel; take the ONNX file and skip torch.
mkdir -p models
.venv/bin/pip install -q --no-deps silero-vad
cp "$(.venv/bin/python -c 'import silero_vad,os;print(os.path.join(os.path.dirname(silero_vad.__file__),"data","silero_vad.onnx"))')" models/
.venv/bin/python - <<'PYEOF'
from huggingface_hub import snapshot_download
import sys
sys.path.insert(0, ".")
from voxsight.config import Config
c = Config()
repos = [c.asr_model, c.tts_model] + ([c.mlx_model] if c.llm_backend == "mlx" else [])
for r in repos:
    print("fetching", r)
    snapshot_download(r, ignore_patterns=["test_wavs/*", "*.gguf"])
PYEOF
.venv/bin/python bench/make_assets.py
echo "Setup done. Run: scripts/run.sh"
