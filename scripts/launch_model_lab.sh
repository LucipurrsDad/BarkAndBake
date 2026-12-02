#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
models="${BARK_MODELS:-$PWD/models}"
python="${BARK_FRONTEND_PYTHON:-python3}"
if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' \
        'Use BARK_MODELS to override the local models folder (default: ./models).' \
        'Supply --backend-root, --backend-python, --real-esrgan and --native-cli.' \
        'Optionally supply --trellis-detail-cli for the TRELLIS.2 Surface Detail preset.' \
        'See docs/model-lab.md for the weights and launch example.'
    exit 0
fi
if [[ ! -d "$models" ]]; then
    printf 'Put your models in %s. Create the layout with: %s -m scripts.setup_model_library --init "%s"\n' \
        "$models" "$python" "$models" >&2
    exit 1
fi
exec "$python" -m bark_and_bake --model-library "$models" --port 7872 \
    --save-dir "$HOME/.local/share/bark-and-bake-model-lab/assets" \
    --state-dir "$HOME/.local/state/bark-and-bake-model-lab" "$@"
