#!/usr/bin/env bash
#SBATCH --job-name=metra-norm-2m-12runs-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-11%2
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.err

set -euo pipefail

# 3. Project-root discovery and log-directory setup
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

# 4. Explicit array-task to (condition, embodiment, skill parameterization, seed) mapping
# 0..2:  quad_nominal           x continuous dim_option=4  x seeds 0..2
# 3..5:  quad_target_long_light x continuous dim_option=4  x seeds 0..2
# 6..8:  cheetah                x continuous dim_option=4  x seeds 0..2
# 9..11: cheetah                x discrete   dim_option=16 x seeds 0..2
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if (( TASK_ID >= 0 && TASK_ID < 3 )); then
    CONDITION="quad_nominal_cont_d4"
    EMBODIMENT="quad_nominal"
    DIM_OPTION="4"
    DISCRETE="0"
    UNIT_LENGTH="1"
    EVAL_NUM_SKILLS="32"
    SEED="$((TASK_ID - 0))"
elif (( TASK_ID >= 3 && TASK_ID < 6 )); then
    CONDITION="quad_target_long_light_cont_d4"
    EMBODIMENT="quad_target_long_light"
    DIM_OPTION="4"
    DISCRETE="0"
    UNIT_LENGTH="1"
    EVAL_NUM_SKILLS="32"
    SEED="$((TASK_ID - 3))"
elif (( TASK_ID >= 6 && TASK_ID < 9 )); then
    CONDITION="cheetah_cont_d4"
    EMBODIMENT="cheetah"
    DIM_OPTION="4"
    DISCRETE="0"
    UNIT_LENGTH="1"
    EVAL_NUM_SKILLS="32"
    SEED="$((TASK_ID - 6))"
elif (( TASK_ID >= 9 && TASK_ID < 12 )); then
    CONDITION="cheetah_disc_d16"
    EMBODIMENT="cheetah"
    DIM_OPTION="16"
    DISCRETE="1"
    UNIT_LENGTH="0"
    EVAL_NUM_SKILLS="16"
    SEED="$((TASK_ID - 9))"
else
    echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..11)" >&2
    exit 1
fi

# 5. Shared state-based normalized METRA + SAC hyperparameters (2,000,000 decisions: 1250 * 8 * 200)
GUIDANCE_MODE="metra"
ENCODER="0"
NORMALIZER_TYPE="${NORMALIZER_TYPE:-preset}"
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

# 6. Condition-specific pinned per-environment observation normalizer preset
OBS_PRESET_PATH="${OBS_PRESET_PATH:-${PRESET_DIR}/${EMBODIMENT}.json}"
OBS_PRESET_SHA_FILE="${OBS_PRESET_PATH%.json}.sha256"
OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-}"

if [[ "$NORMALIZER_TYPE" == "preset" ]]; then
    if [[ -z "$OBS_PRESET_SHA256" && -f "$OBS_PRESET_SHA_FILE" ]]; then
        OBS_PRESET_SHA256="$(tr -d '[:space:]' < "$OBS_PRESET_SHA_FILE")"
    fi
    if [[ "${DRY_RUN:-0}" != "1" ]]; then
        if [[ ! -f "$OBS_PRESET_PATH" ]]; then
            echo "Missing observation normalizer preset: ${OBS_PRESET_PATH}" >&2
            echo "Generate presets first with: ${VENV_PYTHON} -B ${PKG_DIR}/obs_normalizer.py --workers 8" >&2
            exit 1
        fi
        if [[ -z "$OBS_PRESET_SHA256" ]]; then
            echo "Missing pinned OBS_PRESET_SHA256 (checked ${OBS_PRESET_SHA_FILE})." >&2
            exit 1
        fi
    else
        OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-<pending-preset-sha256>}"
    fi
fi

# 7. Semantic logging metadata
LOG_GROUP="${LOG_GROUP:-MetraStateNorm-2M}"
ATTEMPT_SUFFIX=""
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    ATTEMPT_SUFFIX="__${ATTEMPT_TAG}"
fi
NORM_TAG="norm-${NORMALIZER_TYPE}"
if [[ "$NORMALIZER_TYPE" == "preset" && "${#OBS_PRESET_SHA256}" -ge 8 && "$OBS_PRESET_SHA256" != "<"* ]]; then
    NORM_TAG="norm-${OBS_PRESET_SHA256:0:8}"
fi
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__ep${N_EPOCHS}__to${TRANS_OPTIMIZATION_EPOCHS}__${NORM_TAG}${ATTEMPT_SUFFIX}}"
if [[ -z "$LOG_GROUP" || "$LOG_GROUP" == */* || "$LOG_GROUP" == "." || "$LOG_GROUP" == ".." ]]; then
    echo "Invalid LOG_GROUP: ${LOG_GROUP}" >&2
    exit 1
fi
if [[ -z "$RUN_NAME" || "$RUN_NAME" == */* || "$RUN_NAME" == "." || "$RUN_NAME" == ".." ]]; then
    echo "Invalid RUN_NAME: ${RUN_NAME}" >&2
    exit 1
fi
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
)

if [[ "$NORMALIZER_TYPE" == "preset" ]]; then
    COMMAND+=(
        --obs_normalizer_preset "$OBS_PRESET_PATH"
        --expected_obs_normalizer_sha256 "$OBS_PRESET_SHA256"
    )
fi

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
    echo "Skill config: dim_option=${DIM_OPTION} discrete=${DISCRETE} unit_length=${UNIT_LENGTH}"
    echo "Normalizer: type=${NORMALIZER_TYPE} preset=${OBS_PRESET_PATH} sha256=${OBS_PRESET_SHA256}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Run dir: ${RUN_DIR}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVAL_COMMAND}"
    exit 0
fi

# 10. Final execution (preflight environment checks BEFORE atomic claim, then training + fail-closed eval)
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
echo "Embodiment: ${EMBODIMENT} | Mode: ${GUIDANCE_MODE} | dim_option=${DIM_OPTION} | discrete=${DISCRETE} | Seed: ${SEED}"
echo "Obs preset: ${OBS_PRESET_PATH} (sha256=${OBS_PRESET_SHA256})"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    echo "Allocated GPU: ${GPU_NAME}"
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

# Verify manifest landed in claimed RUN_DIR before evaluation
"$VENV_PYTHON" -B - "$RUN_DIR" "$NORMALIZER_TYPE" "$OBS_PRESET_SHA256" "$DISCRETE" "$DIM_OPTION" <<'PY'
import json, sys
from pathlib import Path

rdir = Path(sys.argv[1]).resolve()
norm_type = sys.argv[2]
exp_sha = sys.argv[3].strip().lower()
exp_disc = int(sys.argv[4])
exp_dim = int(sys.argv[5])

mpath = rdir / "run_manifest.json"
if not mpath.is_file():
    raise SystemExit(f"Expected run_manifest.json missing in {rdir}")
m = json.loads(mpath.read_text(encoding="utf-8"))
if Path(str(m.get("log_dir", ""))).resolve() != rdir:
    raise SystemExit(f"Manifest log_dir mismatch: {m.get('log_dir')} != {rdir}")
if int(m.get("discrete", -1)) != exp_disc or int(m.get("dim_option", -1)) != exp_dim:
    raise SystemExit("Manifest discrete/dim_option mismatch.")
if norm_type == "preset":
    if m.get("normalize_obs") is not True:
        raise SystemExit("Manifest normalize_obs is not True.")
    if str(m.get("obs_normalizer_sha256", "")).lower() != exp_sha:
        raise SystemExit("Manifest obs_normalizer_sha256 mismatch.")
print("Manifest verification PASSED.")
PY

"${EVAL_COMMAND[@]}"
