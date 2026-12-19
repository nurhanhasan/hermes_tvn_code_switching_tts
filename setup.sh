#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
HF_REPO="oddadmix/tiny-voca-neural-egyptian-code-switching"

# 1. Download model + front-end
hf download "$HF_REPO" \
    --include "tiny-voca-neural-egyptian-fp32.onnx" \
    --include "code/*" \
    --include "phonemizer/*" \
    --include "espeak-ng-arz.tar.gz" \
    --local-dir .

# 2. Build espeak-ng (Arabic fork)
tar -xzf espeak-ng-arz.tar.gz
mkdir -p espeak-arz/build
cd espeak-arz/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
make -j"$(nproc)"
cd ../..

# 3. Venv
uv venv .venv
uv pip install --python .venv/bin/python numpy onnxruntime

echo "Done. Test:"
echo "  .venv/bin/python tvn_synth.py --text \"الـ meeting بتاع الـ team\" --voice female --output /tmp/t.wav"
