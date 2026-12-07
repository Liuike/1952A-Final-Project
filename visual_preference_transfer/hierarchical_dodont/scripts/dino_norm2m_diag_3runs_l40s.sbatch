#!/usr/bin/env bash
#SBATCH --job-name=dino-norm2m-diag-3runs-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%2
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.err

set -euo pipefail

# 3. Project-root discovery and path setup
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
if [[ "$PROJECT_ROOT" != /* ]]; then
    PROJECT_ROOT="$(pwd)/${PROJECT_ROOT}"
fi
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp}"
if [[ "$EXP_DIR" != /* ]]; then
    EXP_DIR="$(pwd)/${EXP_DIR}"
fi
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"
DINO_BUNDLE_ROOT="${DINO_BUNDLE_ROOT:-${PKG_DIR}/artifacts/oscar_dino_locked}"
DINO_BACKBONE_PATH="${DINO_BACKBONE_PATH:-${PKG_DIR}/artifacts/pretrained_dino/dinov2_vits14_pretrain.pth}"
DINO_BACKBONE_SHA256="${DINO_BACKBONE_SHA256:-b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9}"

# Pinned DINOv2 v1 and v2 head digests (strictly trained on 8 quad_nominal clips)
DINO_V1_SHA256="${DINO_V1_SHA256:-569553fa8d7afad534cb65c6363ac57c2628e2b797470c23d838b3f628159519}"
DINO_V2_SHA256="${DINO_V2_SHA256:-3e39beec75c3e962728f40676c504879129667f076e48ea3f62ec95a6736a0df}"

# 4. Explicit array-task to (condition, head_version, lambda, seed) mapping
# 0: quad_target_long_light x DINOv2 v1 x lambda=0.088 x seed 0
# 1: quad_target_long_light x DINOv2 v1 x lambda=0.200 x seed 0
# 2: quad_target_long_light x DINOv2 v2 x lambda=0.200 x seed 0
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
EMBODIMENT="${EMBODIMENT:-quad_target_long_light}"
SEED="${SEED:-0}"

if (( TASK_ID == 0 )); then
    CONDITION="quad_long_light_dino_v1_lam0.088"
    HEAD_VERSION="v1"
    DINO_SHA256="$DINO_V1_SHA256"
    DINO_CKPT="${DINO_BUNDLE_ROOT}/bundle_${DINO_V1_SHA256:0:12}/dino_head.pt"
    BEHAVIOR_LAMBDA="0.088"
elif (( TASK_ID == 1 )); then
    CONDITION="quad_long_light_dino_v1_lam0.20"
    HEAD_VERSION="v1"
    DINO_SHA256="$DINO_V1_SHA256"
    DINO_CKPT="${DINO_BUNDLE_ROOT}/bundle_${DINO_V1_SHA256:0:12}/dino_head.pt"
    BEHAVIOR_LAMBDA="0.20"
elif (( TASK_ID == 2 )); then
    CONDITION="quad_long_light_dino_v2_lam0.20"
    HEAD_VERSION="v2"
    DINO_SHA256="$DINO_V2_SHA256"
    DINO_CKPT="${DINO_BUNDLE_ROOT}/bundle_${DINO_V2_SHA256:0:12}/dino_head.pt"
    BEHAVIOR_LAMBDA="0.20"
else
    echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..2)" >&2
    exit 1
fi

# 5. Shared normalized 2M METRA + SAC hyperparameters (exact parity with MetraStateNorm-2M)
GUIDANCE_MODE="dino_additive"
ENCODER="0"
NORMALIZER_TYPE="${NORMALIZER_TYPE:-preset}"
DIM_OPTION="4"
DISCRETE="0"
UNIT_LENGTH="1"
MAX_PATH_LENGTH="${MAX_PATH_LENGTH:-200}"
TRAJ_BATCH_SIZE="${TRAJ_BATCH_SIZE:-8}"
N_EPOCHS="${N_EPOCHS:-1250}"
TRANS_MINIBATCH_SIZE="${TRANS_MINIBATCH_SIZE:-256}"
TRANS_OPTIMIZATION_EPOCHS="${TRANS_OPTIMIZATION_EPOCHS:-100}"
SAC_MIN_BUFFER_SIZE="${SAC_MIN_BUFFER_SIZE:-10000}"
SAC_MAX_BUFFER_SIZE="${SAC_MAX_BUFFER_SIZE:-1000000}"
MODEL_MASTER_DIM="${MODEL_MASTER_DIM:-1024}"
MODEL_MASTER_NUM_LAYERS="${MODEL_MASTER_NUM_LAYERS:-2}"
COMMON_LR="${COMMON_LR:-1e-4}"
ALPHA="${ALPHA:-0.01}"
SAC_TAU="${SAC_TAU:-5e-3}"
SAC_DISCOUNT="${SAC_DISCOUNT:-0.99}"
DUAL_LAM="${DUAL_LAM:-30.0}"
DUAL_SLACK="${DUAL_SLACK:-1e-3}"
DUAL_DIST="${DUAL_DIST:-one}"
N_EPOCHS_PER_EVAL="${N_EPOCHS_PER_EVAL:-125}"
N_EPOCHS_PER_LOG="${N_EPOCHS_PER_LOG:-10}"
N_EPOCHS_PER_SAVE="${N_EPOCHS_PER_SAVE:-250}"
N_EPOCHS_PER_PT_SAVE="${N_EPOCHS_PER_PT_SAVE:-250}"
NUM_RANDOM_TRAJECTORIES="${NUM_RANDOM_TRAJECTORIES:-48}"
USE_GPU="${USE_GPU:-1}"
N_PARALLEL="${N_PARALLEL:-4}"
N_THREAD="${N_THREAD:-1}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-256}"
EVAL_NUM_SKILLS="32"

# 6. Pinned observation normalizer preset
OBS_PRESET_PATH="${OBS_PRESET_PATH:-${PRESET_DIR}/${EMBODIMENT}.json}"
OBS_PRESET_SHA_FILE="${OBS_PRESET_PATH%.json}.sha256"
OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-}"
if [[ -z "$OBS_PRESET_SHA256" && -f "$OBS_PRESET_SHA_FILE" ]]; then
    OBS_PRESET_SHA256="$(tr -d '[:space:]' < "$OBS_PRESET_SHA_FILE")"
fi
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    for req_file in "$OBS_PRESET_PATH" "$DINO_CKPT" "$DINO_BACKBONE_PATH"; do
        if [[ ! -f "$req_file" ]]; then
            echo "Missing required artifact: ${req_file}" >&2
            exit 1
        fi
    done
    if [[ -z "$OBS_PRESET_SHA256" ]]; then
        echo "Missing pinned OBS_PRESET_SHA256 (checked ${OBS_PRESET_SHA_FILE})." >&2
        exit 1
    fi
else
    OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-<pending-preset-sha256>}"
fi

# 7. Semantic logging metadata
LOG_GROUP="${LOG_GROUP:-DinoNorm2M-Diag}"
ATTEMPT_SUFFIX=""
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    ATTEMPT_SUFFIX="__${ATTEMPT_TAG}"
fi
HEAD_TAG="${DINO_SHA256:0:8}"
NORM_TAG="norm-${OBS_PRESET_SHA256:0:8}"
if [[ "$OBS_PRESET_SHA256" == "<"* ]]; then
    NORM_TAG="norm-preset"
fi
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__ep${N_EPOCHS}__to${TRANS_OPTIMIZATION_EPOCHS}__dn${HEAD_TAG}__${NORM_TAG}${ATTEMPT_SUFFIX}}"
RUN_DIR="${EXP_DIR}/${LOG_GROUP}/${RUN_NAME}"
CLAIM_ROOT="${EXP_DIR}/${LOG_GROUP}/.claims"
CLAIM_DIR="${CLAIM_ROOT}/${RUN_NAME}.claim"

# 8. Command construction
COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/online/train.py"
    --run_group "$LOG_GROUP"
    --run_name "$RUN_NAME"
    --exp_dir "$EXP_DIR"
    --embodiment "$EMBODIMENT"
    --guidance_mode "$GUIDANCE_MODE"
    --encoder "$ENCODER"
    --normalizer_type "$NORMALIZER_TYPE"
    --obs_normalizer_preset "$OBS_PRESET_PATH"
    --expected_obs_normalizer_sha256 "$OBS_PRESET_SHA256"
    --dim_option "$DIM_OPTION"
    --discrete "$DISCRETE"
    --unit_length "$UNIT_LENGTH"
    --max_path_length "$MAX_PATH_LENGTH"
    --n_epochs "$N_EPOCHS"
    --traj_batch_size "$TRAJ_BATCH_SIZE"
    --trans_minibatch_size "$TRANS_MINIBATCH_SIZE"
    --trans_optimization_epochs "$TRANS_OPTIMIZATION_EPOCHS"
    --sac_min_buffer_size "$SAC_MIN_BUFFER_SIZE"
    --sac_max_buffer_size "$SAC_MAX_BUFFER_SIZE"
    --model_master_dim "$MODEL_MASTER_DIM"
    --model_master_num_layers "$MODEL_MASTER_NUM_LAYERS"
    --common_lr "$COMMON_LR"
    --alpha "$ALPHA"
    --sac_tau "$SAC_TAU"
    --sac_discount "$SAC_DISCOUNT"
    --dual_lam "$DUAL_LAM"
    --dual_slack "$DUAL_SLACK"
    --dual_dist "$DUAL_DIST"
    --n_epochs_per_eval "$N_EPOCHS_PER_EVAL"
    --n_epochs_per_log "$N_EPOCHS_PER_LOG"
    --n_epochs_per_save "$N_EPOCHS_PER_SAVE"
    --n_epochs_per_pt_save "$N_EPOCHS_PER_PT_SAVE"
    --num_random_trajectories "$NUM_RANDOM_TRAJECTORIES"
    --use_gpu "$USE_GPU"
    --n_parallel "$N_PARALLEL"
    --n_thread "$N_THREAD"
    --seed "$SEED"
    --dino_checkpoint "$DINO_CKPT"
    --expected_dino_sha256 "$DINO_SHA256"
    --dino_backbone_weights "$DINO_BACKBONE_PATH"
    --expected_dino_backbone_sha256 "$DINO_BACKBONE_SHA256"
    --dino_batch_size "$DINO_BATCH_SIZE"
    --behavior_lambda "$BEHAVIOR_LAMBDA"
)

EVAL_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py"
    --run_dir "$RUN_DIR"
    --require_final
    --steps "$MAX_PATH_LENGTH"
    --num_skills "$EVAL_NUM_SKILLS"
    --threads 4
)

printf -v FINAL_COMMAND "%q " "${COMMAND[@]}"
printf -v FINAL_EVAL_COMMAND "%q " "${EVAL_COMMAND[@]}"

# 9. DRY_RUN output
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Embodiment: ${EMBODIMENT}"
    echo "Head version: ${HEAD_VERSION} | ckpt=${DINO_CKPT} | sha256=${DINO_SHA256}"
    echo "Behavior lambda: ${BEHAVIOR_LAMBDA}"
    echo "Obs normalizer: preset=${OBS_PRESET_PATH} | sha256=${OBS_PRESET_SHA256}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Run dir: ${RUN_DIR}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVAL_COMMAND}"
    exit 0
fi

# 10. Final execution (CUDA preflight BEFORE atomic claim + empty-claim cleanup trap)
mkdir -p "$LOG_DIR" "$CLAIM_ROOT"

unset LD_LIBRARY_PATH || true
unset VIRTUAL_ENV || true
unset SLURM_STEP_GPUS || true
unset WANDB_API_KEY || true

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
export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | ArrayTask: ${TASK_ID} | Run: ${RUN_NAME}"
echo "Embodiment: ${EMBODIMENT} | Head: ${HEAD_VERSION} (${DINO_SHA256:0:12}) | Lambda: ${BEHAVIOR_LAMBDA} | Seed: ${SEED}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

cd "$PROJECT_ROOT"
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Allocated GPU:", torch.cuda.get_device_name(0))'

if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing to overwrite existing run_dir: ${RUN_DIR}" >&2
    exit 1
fi
if ! mkdir "$CLAIM_DIR" 2>/dev/null; then
    echo "Run already claimed by another job: ${CLAIM_DIR}" >&2
    exit 1
fi
cleanup_empty_claim() {
    if [[ ! -e "$RUN_DIR" && -d "$CLAIM_DIR" ]]; then
        rmdir "$CLAIM_DIR" 2>/dev/null || true
    fi
}
trap cleanup_empty_claim EXIT

echo "Final command: ${FINAL_COMMAND}"
echo "Evaluation command: ${FINAL_EVAL_COMMAND}"

"${COMMAND[@]}"

# Verify manifest before final evaluation
"$VENV_PYTHON" -B - "$RUN_DIR" "$DINO_SHA256" "$OBS_PRESET_SHA256" "$BEHAVIOR_LAMBDA" <<'PY'
import json, math, sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import validate_dino_execution_env

rdir = Path(sys.argv[1]).resolve()
exp_dino = sys.argv[2].strip().lower()
exp_norm = sys.argv[3].strip().lower()
exp_lam = float(sys.argv[4])

mpath = rdir / "run_manifest.json"
if not mpath.is_file():
    raise SystemExit(f"Expected run_manifest.json missing in {rdir}")
m = json.loads(mpath.read_text(encoding="utf-8"))
if Path(str(m.get("log_dir", ""))).resolve() != rdir:
    raise SystemExit(f"Manifest log_dir mismatch: {m.get('log_dir')} != {rdir}")
if str(m.get("dino_scorer_sha256", "")).lower() != exp_dino:
    raise SystemExit("Manifest dino_scorer_sha256 mismatch.")
if m.get("normalize_obs") is not True or str(m.get("obs_normalizer_sha256", "")).lower() != exp_norm:
    raise SystemExit("Manifest obs_normalizer mismatch.")
if not math.isclose(float(m.get("behavior_lambda", 0.0)), exp_lam, rel_tol=1e-6, abs_tol=1e-9):
    raise SystemExit("Manifest behavior_lambda mismatch.")
validate_dino_execution_env(m.get("execution_env"), expected_dino_batch_size=256, label="DinoNorm2M")
print("Manifest & execution contract verification PASSED.")
PY

"${EVAL_COMMAND[@]}"
