#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"
VJEPA_VENV="${VJEPA_VENV:-${PROJECT_ROOT}/.venv_vjepa}"
VJEPA_PYTHON="${VJEPA_PYTHON:-${VJEPA_VENV}/bin/python}"
HF_HOME="${HF_HOME:-${PROJECT_ROOT}/.cache/huggingface}"
VJEPA_HEAD="${VJEPA_HEAD:-${PKG_DIR}/artifacts/scorers/vjepa_v2_head.pt}"
VJEPA_MODEL_REVISION="${VJEPA_MODEL_REVISION:-b3c1679b7c34d3255ef3547f27c7b226aefab26f}"
VJEPA_SNAPSHOT_DIR="${VJEPA_SNAPSHOT_DIR:-${HF_HOME}/hub/models--facebook--vjepa2-vitl-fpc64-256/snapshots/${VJEPA_MODEL_REVISION}}"

PILOT="${PILOT:-0}"
SHARED_LAUNCHER="${SHARED_LAUNCHER:-${PKG_DIR}/scripts/vjepa_v2_ratio025_norm2m_12runs_l40s.sbatch}"
if [[ "$PILOT" == "1" ]]; then
    DEFAULT_SBATCH="${SCRIPT_DIR}/vjepa_v2_ratio025_pilot_l40s.sbatch"
else
    DEFAULT_SBATCH="${SHARED_LAUNCHER}"
fi
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${DEFAULT_SBATCH}}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "$LOG_DIR"
    for f in \
        "${PRESET_DIR}/quad_target_long_light.json" \
        "${PRESET_DIR}/quad_target_long_light.sha256" \
        "${PRESET_DIR}/cheetah.json" \
        "${PRESET_DIR}/cheetah.sha256" \
        "$VJEPA_HEAD" \
        "${VJEPA_HEAD%.pt}.sha256" \
        "${PKG_DIR}/vjepa_scorer.py" \
        "${PKG_DIR}/vjepa_sidecar.py" \
        "${PKG_DIR}/online/guided_metra.py" \
        "${PKG_DIR}/online/train.py" \
        "$SBATCH_SCRIPT" \
        "$SHARED_LAUNCHER" \
        "${VJEPA_SNAPSHOT_DIR}/model.safetensors" \
        "${VJEPA_SNAPSHOT_DIR}/config.json"
    do
        if [[ ! -f "$f" ]]; then
            echo "Missing required artifact: ${f}" >&2
            exit 1
        fi
    done
    if [[ ! -x "$VJEPA_PYTHON" ]]; then
        echo "Missing executable V-JEPA Python: ${VJEPA_PYTHON}" >&2
        exit 1
    fi
fi

EXPORT_SPEC="ALL,PROJECT_ROOT=${PROJECT_ROOT},PKG_DIR=${PKG_DIR},LOG_DIR=${LOG_DIR},PRESET_DIR=${PRESET_DIR},VJEPA_VENV=${VJEPA_VENV},VJEPA_PYTHON=${VJEPA_PYTHON},HF_HOME=${HF_HOME},VJEPA_HEAD=${VJEPA_HEAD},VJEPA_SNAPSHOT_DIR=${VJEPA_SNAPSHOT_DIR},SHARED_LAUNCHER=${SHARED_LAUNCHER},PILOT=${PILOT}"
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},ATTEMPT_TAG=${ATTEMPT_TAG}"
fi
if [[ -n "${LOG_GROUP:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},LOG_GROUP=${LOG_GROUP}"
fi
if [[ -n "${VJEPA_BATCH_SIZE:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},VJEPA_BATCH_SIZE=${VJEPA_BATCH_SIZE}"
fi
if [[ -n "${VJEPA_INTERNAL_BATCH_SIZE:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},VJEPA_INTERNAL_BATCH_SIZE=${VJEPA_INTERNAL_BATCH_SIZE}"
fi

SUBMIT_COMMAND=(
    sbatch
    --output="${LOG_DIR}/%x_%A_%a.out"
    --error="${LOG_DIR}/%x_%A_%a.err"
    --export="$EXPORT_SPEC"
)
if [[ -n "${ARRAY_SPEC:-}" ]]; then
    SUBMIT_COMMAND+=(--array="$ARRAY_SPEC")
fi
if [[ -n "${TIME_LIMIT:-}" ]]; then
    SUBMIT_COMMAND+=(--time="$TIME_LIMIT")
fi
if [[ -n "${DEPENDENCY_SPEC:-}" ]]; then
    SUBMIT_COMMAND+=(--dependency="$DEPENDENCY_SPEC")
fi
SUBMIT_COMMAND+=("$SBATCH_SCRIPT")

printf -v FINAL_SUBMIT_COMMAND "%q " "${SUBMIT_COMMAND[@]}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Pilot mode: ${PILOT}"
    echo "Log dir: ${LOG_DIR}"
    echo "V-JEPA head: ${VJEPA_HEAD}"
    echo "V-JEPA snapshot: ${VJEPA_SNAPSHOT_DIR}"
    echo "Sbatch script: ${SBATCH_SCRIPT}"
    echo "Shared launcher: ${SHARED_LAUNCHER}"
    echo "Final submit command: ${FINAL_SUBMIT_COMMAND}"
    exit 0
fi

echo "Submitting: ${FINAL_SUBMIT_COMMAND}"
"${SUBMIT_COMMAND[@]}"
