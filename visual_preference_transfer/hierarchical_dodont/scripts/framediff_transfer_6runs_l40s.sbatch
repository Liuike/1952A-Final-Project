#!/usr/bin/env bash
#SBATCH --job-name=fd-transfer-6runs-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%6
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.err

set -euo pipefail

# 3. Project-root discovery and absolute path resolution (before any claim or cd)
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

# 4. Explicit array-task to (condition, embodiment, guidance_mode, seed) mapping
# 1 new visual guidance mode (framediff_additive) x 2 unseen targets x 3 paired seeds = 6 tasks
# Vanilla METRA baselines (seeds 0, 1, 2 for both targets) are reused from exp/BehaviorTransfer-1M.
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if (( TASK_ID >= 0 && TASK_ID < 3 )); then
    CONDITION="target_quad_long_light_framediff_additive"
    EMBODIMENT="quad_target_long_light"
    GUIDANCE_MODE="framediff_additive"
    SEED="$((TASK_ID - 0))"
elif (( TASK_ID >= 3 && TASK_ID < 6 )); then
    CONDITION="target_cheetah_framediff_additive"
    EMBODIMENT="cheetah"
    GUIDANCE_MODE="framediff_additive"
    SEED="$((TASK_ID - 3))"
else
    echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..5)" >&2
    exit 1
fi

# 5. Locked METRA + SAC hyperparameters (exact parity with BehaviorTransfer-1M: 1,000,000 decisions)
ENCODER="0"
DIM_OPTION="4"
MAX_PATH_LENGTH="200"
TRAJ_BATCH_SIZE="8"
N_EPOCHS="625"
TRANS_MINIBATCH_SIZE="256"
TRANS_OPTIMIZATION_EPOCHS="50"
SAC_MIN_BUFFER_SIZE="10000"
SAC_MAX_BUFFER_SIZE="1000000"
MODEL_MASTER_DIM="1024"
MODEL_MASTER_NUM_LAYERS="2"
COMMON_LR="1e-4"
ALPHA="0.01"
SAC_TAU="5e-3"
SAC_DISCOUNT="0.99"
DUAL_LAM="30.0"
DUAL_SLACK="1e-3"
DUAL_DIST="one"
N_EPOCHS_PER_EVAL="125"
N_EPOCHS_PER_LOG="10"
N_EPOCHS_PER_SAVE="125"
N_EPOCHS_PER_PT_SAVE="125"
NUM_RANDOM_TRAJECTORIES="16"
USE_GPU="1"
N_PARALLEL="4"
N_THREAD="1"

# 6. Immutable preflight-verified bundle handoff (READY_BUNDLE strictly required; never uses direct overrides)
READY_BUNDLE="${READY_BUNDLE:-}"
FRAMEDIFF_CKPT=""
FRAMEDIFF_SHA256=""
BEHAVIOR_LAMBDA=""

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    if [[ -z "$READY_BUNDLE" || ! -f "$READY_BUNDLE" ]]; then
        echo "READY_BUNDLE is required and must point to an existing preflight-verified descriptor (e.g. bundle_<sha12>/ready_bundle_<id>.json)." >&2
        exit 1
    fi
fi

if [[ -n "$READY_BUNDLE" && -f "$READY_BUNDLE" ]]; then
    BUNDLE_PARSED="$(PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src" "$VENV_PYTHON" -B - "$READY_BUNDLE" <<'PY'
import sys
from pathlib import Path
from hierarchical_dodont.framediff_scorer import validate_ready_bundle_descriptor

d = validate_ready_bundle_descriptor(Path(sys.argv[1]))
print(str(Path(d["checkpoint_path"]).resolve()))
print(d["checkpoint_sha256"])
print(f"{float(d['behavior_lambda']):.8f}")
PY
    )"
    mapfile -t BUNDLE_LINES <<< "$BUNDLE_PARSED"
    if (( ${#BUNDLE_LINES[@]} != 3 )); then
        echo "Failed to parse validated READY_BUNDLE fields from ${READY_BUNDLE}" >&2
        exit 1
    fi
    FRAMEDIFF_CKPT="${BUNDLE_LINES[0]}"
    FRAMEDIFF_SHA256="${BUNDLE_LINES[1]}"
    BEHAVIOR_LAMBDA="${BUNDLE_LINES[2]}"
fi

# 7. Semantic logging metadata & safe single-component path validation
LOG_GROUP="${LOG_GROUP:-FrameDiffTransfer-1M}"
ATTEMPT_SUFFIX=""
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    ATTEMPT_SUFFIX="__${ATTEMPT_TAG}"
fi
SHA_TAG="${FRAMEDIFF_SHA256:0:8}"
SHA_TAG="${SHA_TAG:-PENDING}"
LAMBDA_TAG="${BEHAVIOR_LAMBDA:-PENDING}"
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__dim${MODEL_MASTER_DIM}__ep${N_EPOCHS}__lam${LAMBDA_TAG}__fd${SHA_TAG}${ATTEMPT_SUFFIX}}"
if [[ -z "$LOG_GROUP" || "$LOG_GROUP" == */* || "$LOG_GROUP" == "." || "$LOG_GROUP" == ".." ]]; then
    echo "Invalid LOG_GROUP (must be a single safe path component): ${LOG_GROUP}" >&2
    exit 1
fi
if [[ -z "$RUN_NAME" || "$RUN_NAME" == */* || "$RUN_NAME" == "." || "$RUN_NAME" == ".." ]]; then
    echo "Invalid RUN_NAME (must be a single safe path component): ${RUN_NAME}" >&2
    exit 1
fi
RUN_DIR="${EXP_DIR}/${LOG_GROUP}/${RUN_NAME}"

# 8. Command construction (training + fail-closed 32x3 substep evaluation on option_policy_final.pt)
COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/online/train.py"
    --run_group "$LOG_GROUP"
    --run_name "$RUN_NAME"
    --exp_dir "$EXP_DIR"
    --embodiment "$EMBODIMENT"
    --guidance_mode "$GUIDANCE_MODE"
    --framediff_checkpoint "${FRAMEDIFF_CKPT:-PENDING_BUNDLE}"
    --expected_framediff_sha256 "${FRAMEDIFF_SHA256:-PENDING_BUNDLE}"
    --behavior_lambda "${BEHAVIOR_LAMBDA:-PENDING_BUNDLE}"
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

EVALUATION_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py"
    --run_dir "$RUN_DIR"
    --require_final
    --steps "$MAX_PATH_LENGTH"
    --num_skills 32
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
    echo "Immutable ready bundle: ${READY_BUNDLE:-none}"
    echo "Pinned FrameDiff SHA-256: ${FRAMEDIFF_SHA256:-none}"
    echo "Fixed behavior lambda: ${BEHAVIOR_LAMBDA:-none}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVALUATION}"
    exit 0
fi

# 10. Final execution (strict atomic claim — never overwrites an existing run in place)
mkdir -p "$LOG_DIR" "${EXP_DIR}/${LOG_GROUP}/.claims" "${PROJECT_ROOT}/.tmp" "${PROJECT_ROOT}/.mpl"
CLAIM_DIR="${EXP_DIR}/${LOG_GROUP}/.claims/${RUN_NAME}.claim"
if ! mkdir "$CLAIM_DIR" 2>/dev/null || [[ -e "$RUN_DIR" ]]; then
    echo "Refusing to reuse claimed/existing RUN_DIR=${RUN_DIR}. Clean up manually after confirming no active owner, or pass ATTEMPT_TAG=retry1." >&2
    exit 1
fi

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
echo "Embodiment: ${EMBODIMENT} | Mode: ${GUIDANCE_MODE} | Seed: ${SEED} | Lambda: ${BEHAVIOR_LAMBDA}"
echo "Pinned FrameDiff checkpoint: ${FRAMEDIFF_CKPT} (sha256=${FRAMEDIFF_SHA256})"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Allocated GPU:", torch.cuda.get_device_name(0))'

# Verify locked 1M comparison config before starting training
"$VENV_PYTHON" -B - "$ENCODER" "$DIM_OPTION" "$MAX_PATH_LENGTH" "$N_EPOCHS" "$TRAJ_BATCH_SIZE" "$TRANS_MINIBATCH_SIZE" "$TRANS_OPTIMIZATION_EPOCHS" "$SAC_MIN_BUFFER_SIZE" "$SAC_MAX_BUFFER_SIZE" "$MODEL_MASTER_DIM" "$MODEL_MASTER_NUM_LAYERS" "$COMMON_LR" "$ALPHA" "$SAC_TAU" "$SAC_DISCOUNT" "$DUAL_LAM" "$DUAL_SLACK" "$DUAL_DIST" "$N_EPOCHS_PER_EVAL" "$NUM_RANDOM_TRAJECTORIES" "$USE_GPU" "$N_PARALLEL" "$N_THREAD" <<'PY'
import math, sys
from hierarchical_dodont.evaluate_behavior_transfer import LOCKED_1M_COMPARISON_CONFIG as CFG

actual = {
    "encoder": int(sys.argv[1]),
    "dim_option": int(sys.argv[2]),
    "max_path_length": int(sys.argv[3]),
    "n_epochs": int(sys.argv[4]),
    "traj_batch_size": int(sys.argv[5]),
    "trans_minibatch_size": int(sys.argv[6]),
    "trans_optimization_epochs": int(sys.argv[7]),
    "sac_min_buffer_size": int(sys.argv[8]),
    "sac_max_buffer_size": int(sys.argv[9]),
    "model_master_dim": int(sys.argv[10]),
    "model_master_num_layers": int(sys.argv[11]),
    "common_lr": float(sys.argv[12]),
    "alpha": float(sys.argv[13]),
    "sac_tau": float(sys.argv[14]),
    "sac_discount": float(sys.argv[15]),
    "dual_lam": float(sys.argv[16]),
    "dual_slack": float(sys.argv[17]),
    "dual_dist": str(sys.argv[18]),
    "n_epochs_per_eval": int(sys.argv[19]),
    "num_random_trajectories": int(sys.argv[20]),
    "use_gpu": int(sys.argv[21]),
    "n_parallel": int(sys.argv[22]),
    "n_thread": int(sys.argv[23]),
    "local_sampler": False,
    "action_repeat": 2,
}
for k, exp in CFG.items():
    if k == "measured_train_transitions":
        continue
    v = actual[k]
    if isinstance(exp, float):
        if not math.isclose(float(v), exp, rel_tol=1e-6, abs_tol=1e-12):
            raise SystemExit(f"Locked config mismatch for {k}: {v} != {exp}")
    else:
        if v != exp:
            raise SystemExit(f"Locked config mismatch for {k}: {v!r} != {exp!r}")
print("Locked 1M comparison config check PASSED.")
PY

echo "Final command: ${FINAL_COMMAND}"
echo "Evaluation command: ${FINAL_EVALUATION}"

"${COMMAND[@]}"

# Verify training wrote its fresh manifest directly into the claimed RUN_DIR before evaluating
"$VENV_PYTHON" -B - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
rdir = Path(sys.argv[1]).resolve()
mpath = rdir / "run_manifest.json"
if not mpath.is_file():
    raise SystemExit(f"Expected run_manifest.json missing in claimed RUN_DIR={rdir}")
m = json.loads(mpath.read_text(encoding="utf-8"))
if Path(str(m.get("log_dir", ""))).resolve() != rdir:
    raise SystemExit(f"Manifest log_dir {m.get('log_dir')!r} != claimed RUN_DIR {str(rdir)!r}")
PY

"${EVALUATION_COMMAND[@]}"
