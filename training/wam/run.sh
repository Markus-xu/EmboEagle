#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
    echo "Usage: bash run.sh {rmbench|libero_mem} {prepare|check|dry-run|train} [video|action|both]" >&2
    exit 2
}
[[ $# -ge 2 && $# -le 3 ]] || usage
benchmark=$1
operation=$2
stage=${3:-both}
case "$operation" in prepare|check) [[ $# -eq 2 ]] || usage ;; dry-run|train) ;; *) usage ;; esac
case "$stage" in video|action|both) ;; *) usage ;; esac
: "${LONGWAM_ROOT:?Set LONGWAM_ROOT to the patched Long-WAM checkout}"
: "${LONGWAM_CHECKPOINT_ROOT:?Set LONGWAM_CHECKPOINT_ROOT to the parent of the IDM checkpoint directories}"
python_bin=${PYTHON:-python}
recipe="$root/$benchmark"
case "$benchmark" in
    rmbench)
        : "${RMBENCH_DATA_ROOT:?Set the RMBench LeRobot data directory}"
        : "${RMBENCH_ARTIFACTS:?Set an external directory for the training split, stats and text cache}"
        ;;
    libero_mem)
        : "${LIBEROMEM_DATA_ROOT:?Set the LIBERO-Mem HDF5 data directory}"
        export LIBEROMEM_ARTIFACTS="${LIBEROMEM_ARTIFACTS:-$LIBEROMEM_DATA_ROOT/longwam_full_instruction_subtask_v1}"
        ;;
    *) usage ;;
esac
export PYTHONPATH="$recipe:$LONGWAM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$operation" == prepare || "$operation" == check ]]; then
    if [[ "$benchmark" == rmbench ]]; then
        args=()
        if [[ "$operation" == check ]]; then args+=(--check-only); fi
        "$python_bin" "$recipe/prepare.py" "${args[@]}"
    elif [[ "$operation" == prepare ]]; then
        : "${LIBEROMEM_TASK_SOURCE:?Set the pinned LIBERO-Mem source checkout}"
        "$python_bin" "$recipe/prepare_split.py"
        "$python_bin" "$recipe/prepare.py" --out "$LIBEROMEM_ARTIFACTS"
        "$python_bin" "$recipe/cache_text.py" --root "$LIBEROMEM_ARTIFACTS"
        "$python_bin" "$recipe/test_annotations.py"
        "$python_bin" "$recipe/check_data.py" --seal
    else
        "$python_bin" "$recipe/check_data.py"
    fi
    exit 0
fi
: "${WAM_OUTPUT:?Set a separate run output directory}"
export RMBENCH_STAGED_OUTPUT="$WAM_OUTPUT" LIBEROMEM_OUTPUT="$WAM_OUTPUT"
stages=("$stage")
if [[ "$stage" == both ]]; then stages=(video action); fi
for current in "${stages[@]}"; do
    if [[ "$operation" == dry-run ]]; then
        WORLD_SIZE=4 "$python_bin" "$recipe/train.py" --stage "$current" --dry-run
    else
        "$python_bin" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
            "$recipe/train.py" --stage "$current"
    fi
done
