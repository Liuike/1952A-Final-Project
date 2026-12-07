#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/dino_v2_ratio025_norm2m_6runs_l40s.sbatch}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "$LOG_DIR"
    for f in \
        "${PRESET_DIR}/quad_target_long_light.json" \
        "${PRESET_DIR}/quad_target_long_light.sha256" \
        "${PRESET_DIR}/cheetah.json" \
        "${PRESET_DIR}/cheetah.sha256" \
        "${PKG_DIR}/artifacts/oscar_dino_locked/bundle_3e39beec75c3/dino_head.pt" \
        "${PKG_DIR}/artifacts/pretrained_dino/dinov2_vits14_pretrain.pth"
    do
        if [[ ! -f "$f" ]]; then
            echo "Missing required artifact: ${f}" >&2
            exit 1
        fi
    done
fi

EXPORT_SPEC="ALL,PROJECT_ROOT=${PROJECT_ROOT},LOG_DIR=${LOG_DIR},PRESET_DIR=${PRESET_DIR}"
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},ATTEMPT_TAG=${ATTEMPT_TAG}"
fi
if [[ -n "${LOG_GROUP:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},LOG_GROUP=${LOG_GROUP}"
fi

SUBMIT_COMMAND=(
    sbatch
    --output="${LOG_DIR}/%x_%A_%a.out"
    --error="${LOG_DIR}/%x_%A_%a.err"
    --export="$EXPORT_SPEC"
    "$SBATCH_SCRIPT"
)
printf -v FINAL_SUBMIT_COMMAND "%q " "${SUBMIT_COMMAND[@]}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Log dir: ${LOG_DIR}"
    echo "Sbatch script: ${SBATCH_SCRIPT}"
    echo "Final submit command: ${FINAL_SUBMIT_COMMAND}"
    exit 0
fi

echo "Submitting: ${FINAL_SUBMIT_COMMAND}"
"${SUBMIT_COMMAND[@]}"
