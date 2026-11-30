#!/usr/bin/env bash
set -euo pipefail
EMBOEAGLE_RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$EMBOEAGLE_RELEASE_ROOT/scripts/env.sh"
export PYTHONPATH="$EMBOEAGLE_RELEASE_ROOT:$EMBOEAGLE_GRASPGEN_SOURCE:$EMBOEAGLE_SAM3_SOURCE:$EMBOEAGLE_PERCEPTION_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
exec "$EMBOEAGLE_PERCEPTION_PYTHON" -u -m emboeagle.grasp.server \
  --port 18003 --gripper-config "$EMBOEAGLE_RELEASE_ROOT/configs/graspgen.local.yml" \
  --enable-sam3 --sam3-checkpoint "$SAM3_CHECKPOINT_PATH"
