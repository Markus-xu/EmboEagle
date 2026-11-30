#!/usr/bin/env bash
# Source this file from a launcher; all writes remain in the selected environment.
EMBOEAGLE_RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(python3 "$EMBOEAGLE_RELEASE_ROOT/tools/release_config.py" --shell)"
# Optional host-specific graphics/CUDA setup. No installation-specific script is required.
if [[ -n "${EMBOEAGLE_ENV_SCRIPT:-}" ]]; then
  source "$EMBOEAGLE_ENV_SCRIPT"
fi
export PYTHONPATH="$EMBOEAGLE_RELEASE_ROOT:$EMBOEAGLE_RELEASE_ROOT/tools:$EMBOEAGLE_RELEASE_ROOT/adapters:$EMBOEAGLE_LONGWAM_SOURCE/src:$EMBOEAGLE_EXTRA_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="localhost,127.0.0.1,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset LONGWAM_VIDEO_LORA_PATH
