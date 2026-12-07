#!/usr/bin/env bash
#SBATCH --job-name=beh-calibrate-lambda-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%j.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%j.err

set -euo pipefail

# 3. Project-root discovery and log-directory setup
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${PKG_DIR}/artifacts/oscar_behavior_locked}"

# 4. Condition & seed mapping
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONDITION="nominal_lambda_calibration_smoke"
EMBODIMENT="quad_nominal"
GUIDANCE_MODE="metra"
SEED="${SEED:-0}"

# 5. Shared METRA + SAC hyperparameters (matched to 1M sweep; 32 * 8 * 200 = 51,200 steps)
ENCODER="${ENCODER:-0}"
DIM_OPTION="${DIM_OPTION:-4}"
MAX_PATH_LENGTH="${MAX_PATH_LENGTH:-200}"
TRAJ_BATCH_SIZE="${TRAJ_BATCH_SIZE:-8}"
N_EPOCHS="${N_EPOCHS:-32}"
TRANS_MINIBATCH_SIZE="${TRANS_MINIBATCH_SIZE:-256}"
TRANS_OPTIMIZATION_EPOCHS="${TRANS_OPTIMIZATION_EPOCHS:-50}"
SAC_MIN_BUFFER_SIZE="${SAC_MIN_BUFFER_SIZE:-10000}"
SAC_MAX_BUFFER_SIZE="${SAC_MAX_BUFFER_SIZE:-200000}"
MODEL_MASTER_DIM="${MODEL_MASTER_DIM:-1024}"
MODEL_MASTER_NUM_LAYERS="${MODEL_MASTER_NUM_LAYERS:-2}"
COMMON_LR="${COMMON_LR:-1e-4}"
ALPHA="${ALPHA:-0.01}"
SAC_TAU="${SAC_TAU:-5e-3}"
SAC_DISCOUNT="${SAC_DISCOUNT:-0.99}"
DUAL_LAM="${DUAL_LAM:-30.0}"
DUAL_SLACK="${DUAL_SLACK:-1e-3}"
DUAL_DIST="${DUAL_DIST:-one}"
USE_GPU="${USE_GPU:-1}"
N_PARALLEL="${N_PARALLEL:-4}"
N_THREAD="${N_THREAD:-1}"

# 6. Artifact paths
LAMBDA_FILE="${LAMBDA_FILE:-${ARTIFACT_DIR}/behavior_lambda.txt}"

# 7. Semantic logging metadata
LOG_GROUP="${LOG_GROUP:-BehaviorTransferCalibration}"
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__dim${MODEL_MASTER_DIM}__ep${N_EPOCHS}}"
RUN_DIR="${EXP_DIR}/${LOG_GROUP}/${RUN_NAME}"
CHEETAH_SMOKE_DIR="${EXP_DIR}/${LOG_GROUP}/preflight_cheetah_spawn_smoke"

# 8. Command construction
COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/online/train.py"
    --run_group "$LOG_GROUP"
    --run_name "$RUN_NAME"
    --exp_dir "$EXP_DIR"
    --embodiment "$EMBODIMENT"
    --guidance_mode "$GUIDANCE_MODE"
    --encoder "$ENCODER"
    --dim_option "$DIM_OPTION"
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
    --n_epochs_per_eval "$N_EPOCHS"
    --n_epochs_per_log 8
    --n_epochs_per_save "$N_EPOCHS"
    --n_epochs_per_pt_save "$N_EPOCHS"
    --num_random_trajectories 8
    --use_gpu "$USE_GPU"
    --n_parallel "$N_PARALLEL"
    --n_thread "$N_THREAD"
    --seed "$SEED"
)

printf -v FINAL_COMMAND "%q " "${COMMAND[@]}"

# 9. DRY_RUN output
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Lambda file: ${LAMBDA_FILE}"
    echo "Final command: ${FINAL_COMMAND}"
    exit 0
fi

# 10. Final execution
mkdir -p "$LOG_DIR" "$ARTIFACT_DIR" "${EXP_DIR}/${LOG_GROUP}" "${PROJECT_ROOT}/.tmp" "${PROJECT_ROOT}/.mpl"
cd "$PROJECT_ROOT"
unset LD_LIBRARY_PATH || true
unset VIRTUAL_ENV || true

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
export TMPDIR="${PROJECT_ROOT}/.tmp"
export MPLBACKEND="Agg"
export MPLCONFIGDIR="${PROJECT_ROOT}/.mpl"
export MUJOCO_GL="egl"
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
unset SLURM_STEP_GPUS || true
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONUNBUFFERED="1"
export TF_CPP_MIN_LOG_LEVEL="3"
export START_METHOD="spawn"
export OPENBLAS_NUM_THREADS="1"
export OMP_NUM_THREADS="1"
export MKL_NUM_THREADS="1"
export WANDB_MODE="${WANDB_MODE:-disabled}"
unset WANDB_API_KEY || true

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-none} | Run: ${RUN_NAME}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Allocated GPU:", torch.cuda.get_device_name(0))'

echo "Running 51.2k-step quad_nominal vanilla METRA lambda calibration..."
rm -rf "$RUN_DIR"
echo "Final command: ${FINAL_COMMAND}"
"${COMMAND[@]}"

CALIBRATED_LAMBDA="$("$VENV_PYTHON" -B - "$RUN_DIR/run_manifest.json" <<'PY'
import json, math, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
lam = m.get("recommended_behavior_lambda_25pct")
if lam is None or not math.isfinite(float(lam)) or float(lam) <= 0.0:
    raise SystemExit(f"Invalid calibrated lambda: {lam!r}")
print(f"{float(lam):.8f}")
PY
)"
echo "Calibrated behavior_lambda (25% of post-warmup mean |r_M|): ${CALIBRATED_LAMBDA}"

printf "%s\n" "$CALIBRATED_LAMBDA" > "${LAMBDA_FILE}.tmp"
mv -f "${LAMBDA_FILE}.tmp" "$LAMBDA_FILE"
echo "Calibration succeeded. Saved ${LAMBDA_FILE}=${CALIBRATED_LAMBDA}"
