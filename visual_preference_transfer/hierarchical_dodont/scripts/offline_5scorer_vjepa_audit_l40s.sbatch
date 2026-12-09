#!/usr/bin/env bash
#SBATCH --job-name=offline-5scorer-vjepa-audit-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%j.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
VJEPA_VENV="${VJEPA_VENV:-${PROJECT_ROOT}/.venv_vjepa}"
VJEPA_PYTHON="${VJEPA_PYTHON:-${VJEPA_VENV}/bin/python}"
HF_HOME="${HF_HOME:-${PROJECT_ROOT}/.cache/huggingface}"

CACHE_ROOT="${CACHE_DIR:-${PKG_DIR}/artifacts/comparison_cache_oscar}"
CACHE_STAGE_PATTERN="${CACHE_ROOT}/job_${SLURM_JOB_ID:-local}_XXXXXX"
JOB_CACHE_DIR="$CACHE_STAGE_PATTERN"
OUT_DIR="${OUT_DIR:-${PKG_DIR}/artifacts/offline_5scorer_vjepa_audit_l40s/job_${SLURM_JOB_ID:-local}}"
VJEPA_HEAD="${VJEPA_HEAD:-${PKG_DIR}/artifacts/scorers/vjepa_v2_head.pt}"
CLIP_CKPT="${CLIP_CKPT:-${PKG_DIR}/artifacts/pretrained_clip/ViT-B-32.pt}"
CLIP_PROTOS="${CLIP_PROTOS:-${PKG_DIR}/artifacts/scorers/clip_8clip_prototypes.npz}"

N_PER_REGIME="${N_PER_REGIME:-16}"
VJEPA_BATCH_SIZE="${VJEPA_BATCH_SIZE:-4}"
CONDITION="5scorer_offline_vjepa_audit"
LOG_GROUP="${LOG_GROUP:-offline-5scorer-vjepa-audit}"
RUN_NAME="${RUN_NAME:-${CONDITION}__l40s__vjepa-batch-${VJEPA_BATCH_SIZE}}"

QUAD_DINO_RUN="${PKG_DIR}/exp/DinoV2Ratio025-Norm2M/quad_long_light_dino_v2_ratio025__seed0__rho0.25__m0.005__ep1250__to100__dn3e39beec__norm-3d22faf7"
QUAD_BASELINE_RUN="${PKG_DIR}/exp/MetraStateNorm-2M/quad_target_long_light_cont_d4__seed0__ep1250__to100__norm-3d22faf7"
CHEETAH_DINO_RUN="${PKG_DIR}/exp/DinoV2Ratio025-Norm2M/cheetah_cont_d4_dino_v2_ratio025__seed0__rho0.25__m0.005__ep1250__to100__dn3e39beec__norm-9fe95fe0"
FULL_CROP_REPORT="${PKG_DIR}/artifacts/oscar_results/offline_4scorer_benchmark.json"
FRAMEDIFF_CKPT="${PKG_DIR}/artifacts/oscar_framediff_locked/bundle_66352eb52b3c/framediff_scorer.pt"
DINO_V1_HEAD="${PKG_DIR}/artifacts/oscar_dino_locked/bundle_569553fa8d7a/dino_head.pt"
DINO_BACKBONE="${PKG_DIR}/artifacts/pretrained_dino/dinov2_vits14_pretrain.pth"
DINO_V2_HEAD="${PKG_DIR}/artifacts/oscar_dino_locked/bundle_3e39beec75c3/dino_head.pt"

build_command() {
    COMMAND=(
        "$VENV_PYTHON" -B -u "${PKG_DIR}/offline_scorer_benchmark.py"
        --cache_dir "$JOB_CACHE_DIR"
        --out_dir "$OUT_DIR"
        --n_per_regime "$N_PER_REGIME"
        --include_vjepa
        --vjepa_head "$VJEPA_HEAD"
        --vjepa_python "$VJEPA_PYTHON"
        --vjepa_batch_size "$VJEPA_BATCH_SIZE"
    )
    if [[ "${INCLUDE_FULL_CROP:-0}" == "1" ]]; then
        COMMAND+=(--include_full_crop)
    fi
    printf -v FINAL_COMMAND '%q ' "${COMMAND[@]}"
}

build_command

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Seed: none (single audit run)"
    echo "Task id: none (not an array job)"
    echo "Log dir: ${LOG_DIR}"
    echo "Cache root: ${CACHE_ROOT}"
    echo "Per-job private staging pattern: ${CACHE_STAGE_PATTERN}"
    echo "Cache dir: ${CACHE_STAGE_PATTERN}"
    echo "HF_HOME: ${HF_HOME}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Output dir: ${OUT_DIR}"
    echo "Final command: ${FINAL_COMMAND}"
    exit 0
fi

unset LD_LIBRARY_PATH VIRTUAL_ENV SLURM_STEP_GPUS WANDB_API_KEY || true

export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
export MPLBACKEND="Agg"
export WANDB_MODE="disabled"
export START_METHOD="spawn"
export TF_CPP_MIN_LOG_LEVEL="3"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONUNBUFFERED="1"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${PROJECT_ROOT}/.cache"
export MPLCONFIGDIR="${PROJECT_ROOT}/.mpl"
export TMPDIR="${PROJECT_ROOT}/.tmp"
export HF_HOME
export HF_HUB_OFFLINE=0
export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src:${PKG_DIR}"

mkdir -p "$LOG_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$HF_HOME"
cd "$PROJECT_ROOT"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "Main project Python is missing or not executable: ${VENV_PYTHON}" >&2
    exit 1
fi
if [[ ! -x "$VJEPA_PYTHON" ]]; then
    echo "V-JEPA Python is missing or not executable: ${VJEPA_PYTHON}" >&2
    echo "Create the V-JEPA environment at ${VJEPA_VENV} and install its model dependencies before submitting." >&2
    exit 1
fi

for required_path in \
    "$VJEPA_HEAD" \
    "$QUAD_DINO_RUN" \
    "$QUAD_BASELINE_RUN" \
    "$CHEETAH_DINO_RUN" \
    "$FRAMEDIFF_CKPT" \
    "$DINO_V1_HEAD" \
    "$DINO_BACKBONE" \
    "$DINO_V2_HEAD" \
    "$CLIP_CKPT" \
    "$CLIP_PROTOS"
do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing required audit artifact: ${required_path}" >&2
        exit 1
    fi
done

if [[ "${INCLUDE_FULL_CROP:-0}" != "1" && ! -f "$FULL_CROP_REPORT" ]]; then
    echo "Missing required full-crop benchmark report: ${FULL_CROP_REPORT}" >&2
    echo "Set INCLUDE_FULL_CROP=1 to run without comparing against the full-crop report." >&2
    exit 1
fi

stage_cache_link() {
    local link_path="$1"
    local target_path="$2"
    mkdir -p "$(dirname "$link_path")"
    ln -s "$target_path" "$link_path"
}

JOB_CACHE_DIR=""
cleanup_job_cache() {
    if [[ -n "$JOB_CACHE_DIR" && -d "$JOB_CACHE_DIR" ]]; then
        rm -rf -- "$JOB_CACHE_DIR" || true
    fi
}
trap cleanup_job_cache EXIT

stage_cache() {
    if [[ -z "$CACHE_ROOT" || "$CACHE_ROOT" == "/" ]]; then
        echo "Refusing unsafe CACHE_ROOT: ${CACHE_ROOT}" >&2
        return 1
    fi

    mkdir -p "$CACHE_ROOT"
    JOB_CACHE_DIR="$(mktemp -d "${CACHE_ROOT}/job_${SLURM_JOB_ID:-local}_XXXXXX")"
    stage_cache_link "${JOB_CACHE_DIR}/dino_v2_ratio025_quad_target" "$QUAD_DINO_RUN"
    stage_cache_link "${JOB_CACHE_DIR}/new_quad_target" "$QUAD_BASELINE_RUN"
    stage_cache_link "${JOB_CACHE_DIR}/dino_v2_ratio025_cheetah" "$CHEETAH_DINO_RUN"
    stage_cache_link "${JOB_CACHE_DIR}/framediff/framediff_scorer.pt" "$FRAMEDIFF_CKPT"
    stage_cache_link "${JOB_CACHE_DIR}/dino/dino_head.pt" "$DINO_V1_HEAD"
    stage_cache_link "${JOB_CACHE_DIR}/dino/dinov2_vits14_pretrain.pth" "$DINO_BACKBONE"
    stage_cache_link "${JOB_CACHE_DIR}/dino_v2/dino_head.pt" "$DINO_V2_HEAD"
    stage_cache_link "${JOB_CACHE_DIR}/clip/ViT-B-32.pt" "$CLIP_CKPT"
    stage_cache_link "${JOB_CACHE_DIR}/clip/clip_8clip_prototypes.npz" "$CLIP_PROTOS"

    echo "Staged private scorer cache: ${JOB_CACHE_DIR}"
}

stage_cache
build_command

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Run: ${RUN_NAME}"
echo "Condition: ${CONDITION} | V-JEPA batch size: ${VJEPA_BATCH_SIZE} | Cache: ${JOB_CACHE_DIR}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in main environment"; print("Main environment GPU:", torch.cuda.get_device_name(0))'
"$VJEPA_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in V-JEPA environment"; print("V-JEPA environment GPU:", torch.cuda.get_device_name(0))'

echo "Final command: ${FINAL_COMMAND}"
"${COMMAND[@]}"
