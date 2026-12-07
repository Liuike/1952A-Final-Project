#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/metra_state_normalized_12runs_l40s.sbatch}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "$LOG_DIR"
    for emb in quad_nominal quad_target_long_light cheetah; do
        if [[ ! -f "${PRESET_DIR}/${emb}.json" || ! -f "${PRESET_DIR}/${emb}.sha256" ]]; then
            echo "Missing preset or .sha256 for ${emb} under ${PRESET_DIR}" >&2
            exit 1
        fi
    done
fi

SUBMIT_COMMAND=(
    sbatch
    --output="${LOG_DIR}/%x_%A_%a.out"
    --error="${LOG_DIR}/%x_%A_%a.err"
    --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},LOG_DIR=${LOG_DIR},PRESET_DIR=${PRESET_DIR}"
    "$SBATCH_SCRIPT"
)
printf -v FINAL_SUBMIT_COMMAND "%q " "${SUBMIT_COMMAND[@]}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Log dir: ${LOG_DIR}"
    echo "Preset dir: ${PRESET_DIR}"
    echo "Final submit command: ${FINAL_SUBMIT_COMMAND}"
    exit 0
fi

echo "Submitting: ${FINAL_SUBMIT_COMMAND}"
"${SUBMIT_COMMAND[@]}"
