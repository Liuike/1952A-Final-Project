#!/usr/bin/env bash
#SBATCH --job-name=dino-transfer-12runs-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-11%6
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
# 0..2:  quad_target_long_light x dino_additive x seeds 0..2 (reuses BehaviorTransfer-1M metra baselines)
# 3..5:  cheetah                x dino_additive x seeds 0..2 (reuses BehaviorTransfer-1M metra baselines)
# 6..8:  walker                 x metra         x seeds 0..2 (new vanilla METRA baselines for Walker2D)
# 9..11: walker                 x dino_additive x seeds 0..2
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if (( TASK_ID >= 0 && TASK_ID < 3 )); then
    CONDITION="target_quad_long_light_dino_additive"
    EMBODIMENT="quad_target_long_light"
    GUIDANCE_MODE="dino_additive"
    SEED="$((TASK_ID - 0))"
elif (( TASK_ID >= 3 && TASK_ID < 6 )); then
    CONDITION="target_cheetah_dino_additive"
    EMBODIMENT="cheetah"
    GUIDANCE_MODE="dino_additive"
    SEED="$((TASK_ID - 3))"
elif (( TASK_ID >= 6 && TASK_ID < 9 )); then
    CONDITION="target_walker_metra"
    EMBODIMENT="walker"
    GUIDANCE_MODE="metra"
    SEED="$((TASK_ID - 6))"
elif (( TASK_ID >= 9 && TASK_ID < 12 )); then
    CONDITION="target_walker_dino_additive"
    EMBODIMENT="walker"
    GUIDANCE_MODE="dino_additive"
    SEED="$((TASK_ID - 9))"
else
    echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..11)" >&2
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
DINO_BATCH_SIZE="256"

# 6. Immutable preflight-verified bundle handoff (READY_BUNDLE strictly required for dino_additive)
READY_BUNDLE="${READY_BUNDLE:-}"
DINO_CKPT=""
DINO_SHA256=""
DINO_BACKBONE_PATH=""
DINO_BACKBONE_SHA256=""
READY_BUNDLE_SHA256=""
BEHAVIOR_LAMBDA="0"
LOG_GROUP="${LOG_GROUP:-DINOv2Transfer-1M}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    DINO_CKPT="${PKG_DIR}/artifacts/oscar_dino_locked/bundle_<sha12>/dino_head.pt"
    DINO_SHA256="<64-hex-head-sha256>"
    DINO_BACKBONE_PATH="${PKG_DIR}/artifacts/pretrained_dino/dinov2_vits14_pretrain.pth"
    DINO_BACKBONE_SHA256="<64-hex-backbone-sha256>"
    READY_BUNDLE_SHA256="<64-hex-descriptor-sha256>"
    if [[ "$GUIDANCE_MODE" == "dino_additive" ]]; then
        BEHAVIOR_LAMBDA="<validated-nominal-lambda>"
    fi
else
    if [[ "$GUIDANCE_MODE" == "dino_additive" || -n "$READY_BUNDLE" ]]; then
        if [[ -z "$READY_BUNDLE" ]]; then
            echo "READY_BUNDLE is required for non-DRY_RUN dino_additive launches (pass READY_BUNDLE=/path/to/ready_bundle_<id>.json)." >&2
            exit 1
        fi
        if [[ ! -f "$READY_BUNDLE" ]]; then
            echo "READY_BUNDLE does not exist: ${READY_BUNDLE}" >&2
            exit 1
        fi
        if [[ "$READY_BUNDLE" != /* ]]; then
            READY_BUNDLE="$(pwd)/${READY_BUNDLE}"
        fi
        BUNDLE_PARSED="$(PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src" "$VENV_PYTHON" -B - "$READY_BUNDLE" "$EMBODIMENT" "$USE_GPU" "$N_PARALLEL" "$DINO_BATCH_SIZE" <<'PY'
import sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import validate_dino_ready_bundle_descriptor

d = validate_dino_ready_bundle_descriptor(Path(sys.argv[1]))
emb = sys.argv[2]
use_gpu = int(sys.argv[3])
n_par = int(sys.argv[4])
dino_bs = int(sys.argv[5])
pf = d["preflight_report"][emb]
if use_gpu != 1 or pf["device"] != "cuda":
    raise SystemExit("Stage 3 CUDA setting does not match Stage 2 preflight")
if n_par != int(pf["n_parallel"]):
    raise SystemExit(f"Stage 3 n_parallel={n_par} != Stage 2 preflight {pf['n_parallel']}")
if dino_bs != int(pf["dino_batch_size"]):
    raise SystemExit(f"Stage 3 dino_batch_size={dino_bs} != Stage 2 preflight {pf['dino_batch_size']}")
print(d["head_path"])
print(d["head_sha256"])
print(d["backbone_path"])
print(d["backbone_sha256"])
print(d["behavior_lambda_str"])
print(d["descriptor_sha256"])
PY
        )"
        mapfile -t BUNDLE_LINES <<< "$BUNDLE_PARSED"
        if (( ${#BUNDLE_LINES[@]} != 6 )); then
            echo "Failed to parse validated READY_BUNDLE fields from ${READY_BUNDLE}" >&2
            exit 1
        fi
        DINO_CKPT="${BUNDLE_LINES[0]}"
        DINO_SHA256="${BUNDLE_LINES[1]}"
        DINO_BACKBONE_PATH="${BUNDLE_LINES[2]}"
        DINO_BACKBONE_SHA256="${BUNDLE_LINES[3]}"
        if [[ "$GUIDANCE_MODE" == "dino_additive" ]]; then
            BEHAVIOR_LAMBDA="${BUNDLE_LINES[4]}"
        fi
        READY_BUNDLE_SHA256="${BUNDLE_LINES[5]}"
    fi
fi

# 7. Semantic logging metadata
if [[ "$GUIDANCE_MODE" == "dino_additive" ]]; then
    HEAD_TAG="${DINO_SHA256:0:8}"
    RUN_NAME="${CONDITION}__seed${SEED}__dim${MODEL_MASTER_DIM}__ep${N_EPOCHS}__lam${BEHAVIOR_LAMBDA}__dn${HEAD_TAG}"
else
    RUN_NAME="${CONDITION}__seed${SEED}__dim${MODEL_MASTER_DIM}__ep${N_EPOCHS}__lam0"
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

if [[ "$GUIDANCE_MODE" == "dino_additive" ]]; then
    COMMAND+=(
        --ready_bundle "$READY_BUNDLE"
        --expected_ready_bundle_sha256 "$READY_BUNDLE_SHA256"
        --dino_checkpoint "$DINO_CKPT"
        --expected_dino_sha256 "$DINO_SHA256"
        --dino_backbone_weights "$DINO_BACKBONE_PATH"
        --expected_dino_backbone_sha256 "$DINO_BACKBONE_SHA256"
        --dino_batch_size "$DINO_BATCH_SIZE"
        --behavior_lambda "$BEHAVIOR_LAMBDA"
    )
fi

EVAL_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py"
    --run_dir "$RUN_DIR"
    --require_final
    --steps 200
    --num_skills 32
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
    echo "Guidance mode: ${GUIDANCE_MODE}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Run dir: ${RUN_DIR}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVAL_COMMAND}"
    exit 0
fi

# 10. Atomic claim (after READY_BUNDLE validation, before training)
mkdir -p "$LOG_DIR" "$CLAIM_ROOT"
if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing to overwrite existing run_dir: ${RUN_DIR}" >&2
    exit 1
fi
if ! mkdir "$CLAIM_DIR" 2>/dev/null; then
    echo "Run already claimed by another job: ${CLAIM_DIR}" >&2
    exit 1
fi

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
echo "Embodiment: ${EMBODIMENT} | Mode: ${GUIDANCE_MODE} | Seed: ${SEED} | Lambda: ${BEHAVIOR_LAMBDA}"
if [[ "$GUIDANCE_MODE" == "dino_additive" ]]; then
    echo "Pinned DINO head: ${DINO_CKPT} (sha256=${DINO_SHA256})"
    echo "Pinned DINO backbone: ${DINO_BACKBONE_PATH} (sha256=${DINO_BACKBONE_SHA256})"
    echo "Pinned READY_BUNDLE sha256: ${READY_BUNDLE_SHA256}"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    echo "Allocated GPU: ${GPU_NAME}"
fi

cd "$PROJECT_ROOT"

# Verify locked 1M config parity
"$VENV_PYTHON" -B - "$ENCODER" "$DIM_OPTION" "$MAX_PATH_LENGTH" "$N_EPOCHS" "$TRAJ_BATCH_SIZE" "$TRANS_MINIBATCH_SIZE" "$TRANS_OPTIMIZATION_EPOCHS" "$SAC_MIN_BUFFER_SIZE" "$SAC_MAX_BUFFER_SIZE" "$MODEL_MASTER_DIM" "$MODEL_MASTER_NUM_LAYERS" "$COMMON_LR" "$ALPHA" "$SAC_TAU" "$SAC_DISCOUNT" "$DUAL_LAM" "$DUAL_SLACK" "$DUAL_DIST" "$USE_GPU" "$N_PARALLEL" "$N_THREAD" <<'PY'
import math, sys
from hierarchical_dodont.evaluate_behavior_transfer import LOCKED_1M_COMPARISON_CONFIG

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
    "use_gpu": int(sys.argv[19]),
    "n_parallel": int(sys.argv[20]),
    "n_thread": int(sys.argv[21]),
}
for k, v in actual.items():
    exp = LOCKED_1M_COMPARISON_CONFIG[k]
    if isinstance(exp, float):
        if not math.isclose(float(v), exp, rel_tol=1e-6, abs_tol=1e-12):
            raise SystemExit(f"Locked 1M config mismatch on {k}: {v} != {exp}")
    elif v != exp:
        raise SystemExit(f"Locked 1M config mismatch on {k}: {v!r} != {exp!r}")
print("Locked 1M comparison config check PASSED.")
PY

echo "Final command: ${FINAL_COMMAND}"
echo "Evaluation command: ${FINAL_EVAL_COMMAND}"

"${COMMAND[@]}"

# Verify fresh manifest landed in RUN_DIR and matches execution contract before final eval
"$VENV_PYTHON" -B - "$RUN_DIR" "$GUIDANCE_MODE" "$READY_BUNDLE_SHA256" "$DINO_BATCH_SIZE" <<'PY'
import json, sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import validate_dino_execution_env

run_dir = Path(sys.argv[1])
mode = sys.argv[2]
exp_rb = sys.argv[3].strip().lower()
exp_bs = int(sys.argv[4])
mp = run_dir / "run_manifest.json"
if not mp.is_file():
    raise SystemExit(f"Expected run_manifest.json missing in {run_dir}")
m = json.loads(mp.read_text(encoding="utf-8"))
if Path(m["log_dir"]).resolve() != run_dir.resolve():
    raise SystemExit(f"Manifest log_dir mismatch (Garage suffix?): {m['log_dir']} != {run_dir}")
validate_dino_execution_env(
    m.get("execution_env"),
    expected_dino_batch_size=(exp_bs if mode == "dino_additive" else None),
    label=f"Stage3[{mode}]",
)
if mode == "dino_additive" and exp_rb and str(m.get("ready_bundle_sha256", "")).lower() != exp_rb:
    raise SystemExit("Stage 3 ready_bundle_sha256 mismatch in manifest!")
print("Stage 3 manifest & execution contract verification PASSED.")
PY

"${EVAL_COMMAND[@]}"
