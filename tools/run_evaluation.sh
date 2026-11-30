#!/usr/bin/env bash
set -euo pipefail
EMBOEAGLE_RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$EMBOEAGLE_RELEASE_ROOT/scripts/env.sh"
exec "$EMBOEAGLE_PYTHON" -u "$EMBOEAGLE_RELEASE_ROOT/tools/evaluate.py" "$@"
