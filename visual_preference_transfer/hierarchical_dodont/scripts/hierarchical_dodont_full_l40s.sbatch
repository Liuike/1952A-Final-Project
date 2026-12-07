#!/usr/bin/env bash
#SBATCH --job-name=hdodont-quad-full-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-23%8
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.err

set -euo pipefail

# 3. Project-root discovery and log-directory setup
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${PKG_DIR}/artifacts/oscar_locked}"

# 4. Explicit array-task to (condition, embodiment, guidance_mode, seed) mapping
# 8 conditions x 3 seeds (0, 1, 2) = 24 array tasks (0..23)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if (( TASK_ID >= 0 && TASK_ID < 3 )); then
    CONDITION="gate1_nominal_metra"
    EMBODIMENT="quad_nominal"
    GUIDANCE_MODE="metra"
    SEED="$((TASK_ID - 0))"
elif (( TASK_ID >= 3 && TASK_ID < 6 )); then
    CONDITION="gate1_nominal_dodont"
    EMBODIMENT="quad_nominal"
    GUIDANCE_MODE="dodont"
    SEED="$((TASK_ID - 3))"
elif (( TASK_ID >= 6 && TASK_ID < 9 )); then
    CONDITION="gate3_target_long_light_metra"
    EMBODIMENT="quad_target_long_light"
    GUIDANCE_MODE="metra"
    SEED="$((TASK_ID - 6))"
elif (( TASK_ID >= 9 && TASK_ID < 12 )); then
    CONDITION="gate3_target_long_light_hdodont"
    EMBODIMENT="quad_target_long_light"
    GUIDANCE_MODE="hierarchical_dodont"
    SEED="$((TASK_ID - 9))"
elif (( TASK_ID >= 12 && TASK_ID < 15 )); then
    CONDITION="gate3_target_short_heavy_metra"
    EMBODIMENT="quad_target_short_heavy"
    GUIDANCE_MODE="metra"
    SEED="$((TASK_ID - 12))"
elif (( TASK_ID >= 15 && TASK_ID < 18 )); then
    CONDITION="gate3_target_short_heavy_hdodont"
    EMBODIMENT="quad_target_short_heavy"
    GUIDANCE_MODE="hierarchical_dodont"
    SEED="$((TASK_ID - 15))"
elif (( TASK_ID >= 18 && TASK_ID < 21 )); then
    CONDITION="gate3_target_weak_actuator_metra"
    EMBODIMENT="quad_target_weak_actuator"
    GUIDANCE_MODE="metra"
    SEED="$((TASK_ID - 18))"
elif (( TASK_ID >= 21 && TASK_ID < 24 )); then
    CONDITION="gate3_target_weak_actuator_hdodont"
    EMBODIMENT="quad_target_weak_actuator"
    GUIDANCE_MODE="hierarchical_dodont"
    SEED="$((TASK_ID - 21))"
else
    echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..23)" >&2
    exit 1
fi

# 5. Shared METRA + SAC hyperparameters (proposal section 4.5 state-based config, 1M steps)
ENCODER="${ENCODER:-0}"
DIM_OPTION="${DIM_OPTION:-4}"
MAX_PATH_LENGTH="${MAX_PATH_LENGTH:-200}"
TRAJ_BATCH_SIZE="${TRAJ_BATCH_SIZE:-8}"
N_EPOCHS="${N_EPOCHS:-625}"  # 625 * 8 * 200 = 1,000,000 env steps
TRANS_MINIBATCH_SIZE="${TRANS_MINIBATCH_SIZE:-256}"
TRANS_OPTIMIZATION_EPOCHS="${TRANS_OPTIMIZATION_EPOCHS:-50}"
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
N_EPOCHS_PER_EVAL="${N_EPOCHS_PER_EVAL:-50}"
N_EPOCHS_PER_LOG="${N_EPOCHS_PER_LOG:-10}"
N_EPOCHS_PER_SAVE="${N_EPOCHS_PER_SAVE:-125}"
N_EPOCHS_PER_PT_SAVE="${N_EPOCHS_PER_PT_SAVE:-25}"
NUM_RANDOM_TRAJECTORIES="${NUM_RANDOM_TRAJECTORIES:-24}"
USE_GPU="${USE_GPU:-1}"
N_PARALLEL="${N_PARALLEL:-4}"
N_THREAD="${N_THREAD:-1}"

# 6. Condition-specific guidance artifacts & pinned SHA-256 digests
GUIDANCE_ETA="${GUIDANCE_ETA:-1.0}"
GUIDANCE_BETA_GLOBAL="${GUIDANCE_BETA_GLOBAL:-0.0}"
PACKAGE_PATH="${PACKAGE_PATH:-${ARTIFACT_DIR}/knowledge_package.pt}"
PACKAGE_SHA_FILE="${PACKAGE_SHA_FILE:-${ARTIFACT_DIR}/knowledge_package.sha256}"
PACKAGE_SHA256="${PACKAGE_SHA256:-}"
DODONT_CKPT="${DODONT_CKPT:-${PROJECT_ROOT}/dodont-quadruped/checkpoints/dodont_scorer.pt}"
DODONT_SHA256="${DODONT_SHA256:-}"

if [[ "$GUIDANCE_MODE" == "hierarchical_dodont" ]]; then
    if [[ -z "$PACKAGE_SHA256" && -f "$PACKAGE_SHA_FILE" ]]; then
        PACKAGE_SHA256="$(tr -d '[:space:]' < "$PACKAGE_SHA_FILE")"
    fi
    if [[ -z "$PACKAGE_SHA256" && "${DRY_RUN:-0}" != "1" ]]; then
        echo "Missing pinned PACKAGE_SHA256 (checked ${PACKAGE_SHA_FILE}). Run build_offline_package_oscar.sbatch first." >&2
        exit 1
    fi
elif [[ "$GUIDANCE_MODE" == "dodont" ]]; then
    if [[ -z "$DODONT_SHA256" && -f "$DODONT_CKPT" ]]; then
        DODONT_SHA256="$(sha256sum "$DODONT_CKPT" | awk '{print $1}')"
    fi
fi

# 7. Semantic logging metadata & deterministic run directory
LOG_GROUP="${LOG_GROUP:-HierarchicalDoDontFull-1M}"
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__dim${MODEL_MASTER_DIM}__ep${N_EPOCHS}__eta${GUIDANCE_ETA}}"
RUN_DIR="${EXP_DIR}/${LOG_GROUP}/${RUN_NAME}"

# 8. Command construction (training + locked 100-step evaluation)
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
if [[ "$GUIDANCE_MODE" == "hierarchical_dodont" ]]; then
    COMMAND+=(
        --knowledge_package "$PACKAGE_PATH"
        --expected_package_sha256 "${PACKAGE_SHA256:-PENDING_BUILD}"
        --guidance_eta "$GUIDANCE_ETA"
        --guidance_beta_global "$GUIDANCE_BETA_GLOBAL"
    )
elif [[ "$GUIDANCE_MODE" == "dodont" ]]; then
    COMMAND+=(--dodont_checkpoint "$DODONT_CKPT")
    if [[ -n "$DODONT_SHA256" ]]; then
        COMMAND+=(--expected_dodont_sha256 "$DODONT_SHA256")
    fi
fi

EVALUATION_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_run.py"
    --run_dir "$RUN_DIR"
    --steps 100
    --threads 4
)

printf -v FINAL_COMMAND "%q " "${COMMAND[@]}"
printf -v FINAL_EVALUATION "%q " "${EVALUATION_COMMAND[@]}"

# 9. DRY_RUN output
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Embodiment: ${EMBODIMENT}"
    echo "Guidance mode: ${GUIDANCE_MODE}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Run dir: ${RUN_DIR}"
    echo "Pinned package SHA-256: ${PACKAGE_SHA256:-none}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVALUATION}"
    exit 0
fi

# 10. Final execution
mkdir -p "$LOG_DIR" "${EXP_DIR}/${LOG_GROUP}" "${PROJECT_ROOT}/.tmp" "${PROJECT_ROOT}/.mpl"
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

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-none} | ArrayTask: ${TASK_ID} | Run: ${RUN_NAME}"
echo "Embodiment: ${EMBODIMENT} | Mode: ${GUIDANCE_MODE} | Seed: ${SEED}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Allocated GPU:", torch.cuda.get_device_name(0))'
echo "Final command: ${FINAL_COMMAND}"
echo "Evaluation command: ${FINAL_EVALUATION}"

"${COMMAND[@]}"
"${EVALUATION_COMMAND[@]}"
