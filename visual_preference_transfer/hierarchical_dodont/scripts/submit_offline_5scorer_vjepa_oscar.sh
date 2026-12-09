#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
CACHE_ROOT="${CACHE_DIR:-${PKG_DIR}/artifacts/comparison_cache_oscar}"
VJEPA_HEAD="${VJEPA_HEAD:-${PKG_DIR}/artifacts/scorers/vjepa_v2_head.pt}"
CLIP_CKPT="${CLIP_CKPT:-${PKG_DIR}/artifacts/pretrained_clip/ViT-B-32.pt}"
CLIP_PROTOS="${CLIP_PROTOS:-${PKG_DIR}/artifacts/scorers/clip_8clip_prototypes.npz}"
SBATCH_SCRIPT="${SBATCH_SCRIPT:-${SCRIPT_DIR}/offline_5scorer_vjepa_audit_l40s.sbatch}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "$LOG_DIR"
    for required_file in \
        "$VJEPA_HEAD" \
        "${VJEPA_HEAD%.pt}.sha256" \
        "${PKG_DIR}/vjepa_scorer.py" \
        "${PKG_DIR}/vjepa_sidecar.py" \
        "${PKG_DIR}/offline_scorer_benchmark.py" \
        "$CLIP_CKPT" \
        "$CLIP_PROTOS"
    do
        if [[ ! -f "$required_file" ]]; then
            echo "Missing required artifact: ${required_file}" >&2
            exit 1
        fi
    done
fi

EXPORT_SPEC="ALL,PROJECT_ROOT=${PROJECT_ROOT},PKG_DIR=${PKG_DIR},LOG_DIR=${LOG_DIR},VJEPA_HEAD=${VJEPA_HEAD},CLIP_CKPT=${CLIP_CKPT},CLIP_PROTOS=${CLIP_PROTOS}"
if [[ -n "${CACHE_DIR:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},CACHE_DIR=${CACHE_DIR}"
fi
if [[ -n "${OUT_DIR:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},OUT_DIR=${OUT_DIR}"
fi
if [[ -n "${LOG_GROUP:-}" ]]; then
    EXPORT_SPEC="${EXPORT_SPEC},LOG_GROUP=${LOG_GROUP}"
fi

SUBMIT_COMMAND=(
    sbatch
    --output="${LOG_DIR}/%x_%j.out"
    --error="${LOG_DIR}/%x_%j.err"
    --export="$EXPORT_SPEC"
    "$SBATCH_SCRIPT"
)
printf -v FINAL_SUBMIT_COMMAND '%q ' "${SUBMIT_COMMAND[@]}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Log dir: ${LOG_DIR}"
    echo "Condition: 5scorer_offline_vjepa_audit"
    echo "Seed: none (single audit run)"
    echo "Task id: none (not an array job)"
    echo "Log group: ${LOG_GROUP:-offline-5scorer-vjepa-audit}"
    echo "Run name: ${RUN_NAME:-5scorer_offline_vjepa_audit__l40s__vjepa-batch-${VJEPA_BATCH_SIZE:-4}}"
    echo "Cache root: ${CACHE_ROOT}"
    echo "Per-job private staging pattern: ${CACHE_ROOT}/job_<SLURM_JOB_ID>_XXXXXX"
    echo "Output dir: ${OUT_DIR:-${PKG_DIR}/artifacts/offline_5scorer_vjepa_audit_l40s/job_<SLURM_JOB_ID> (job-specific default)}"
    echo "Sbatch script: ${SBATCH_SCRIPT}"
    echo "Final submit command: ${FINAL_SUBMIT_COMMAND}"
    exit 0
fi

echo "Submitting: ${FINAL_SUBMIT_COMMAND}"
"${SUBMIT_COMMAND[@]}"
