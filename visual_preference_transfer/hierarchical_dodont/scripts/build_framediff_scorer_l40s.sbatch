#!/usr/bin/env bash
#SBATCH --job-name=fd-build-preflight-l40s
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
BASELINE_LOG_GROUP="${BASELINE_LOG_GROUP:-BehaviorTransfer-1M}"
BASELINE_EXP_DIR="${BASELINE_EXP_DIR:-${EXP_DIR}/${BASELINE_LOG_GROUP}}"
BUNDLE_ROOT="${BUNDLE_ROOT:-${PKG_DIR}/artifacts/oscar_framediff_locked}"
LAMBDA_FILE="${LAMBDA_FILE:-${PKG_DIR}/artifacts/oscar_behavior_locked/behavior_lambda.txt}"
SOURCE_DIR="${SOURCE_DIR:-${PROJECT_ROOT}/dodont-quadruped/.work/source}"

# 4. Condition & seed mapping
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONDITION="framediff_build_and_4worker_egl_preflight"
SEED="${SEED:-17}"

# 5. FrameDiff scorer training & preflight hyperparameters
TRAIN_STEPS="${TRAIN_STEPS:-240}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
DEVICE="${DEVICE:-cuda}"
USE_GPU="${USE_GPU:-1}"
PREFLIGHT_N_PARALLEL="${PREFLIGHT_N_PARALLEL:-4}"
PREFLIGHT_N_THREAD="${PREFLIGHT_N_THREAD:-1}"
PREFLIGHT_EPOCHS="${PREFLIGHT_EPOCHS:-2}"
PREFLIGHT_TRAJ_BATCH="${PREFLIGHT_TRAJ_BATCH:-4}"
PREFLIGHT_PATH_LEN="${PREFLIGHT_PATH_LEN:-50}"
PREFLIGHT_MIN_BUFFER="${PREFLIGHT_MIN_BUFFER:-100}"
SKIP_BASELINE_AUDIT="${SKIP_BASELINE_AUDIT:-0}"

# 6. Logging metadata
LOG_GROUP="${LOG_GROUP:-FrameDiffPreflight}"
RUN_TAG="${RUN_TAG:-j${SLURM_JOB_ID:-local}_s${SEED}}"
QUAD_SMOKE_NAME="preflight_quad_long_light__${RUN_TAG}"
CHEETAH_SMOKE_NAME="preflight_cheetah__${RUN_TAG}"
QUAD_SMOKE_DIR="${EXP_DIR}/${LOG_GROUP}/${QUAD_SMOKE_NAME}"
CHEETAH_SMOKE_DIR="${EXP_DIR}/${LOG_GROUP}/${CHEETAH_SMOKE_NAME}"

# 7. Command construction
AUDIT_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py"
    --audit_baseline_dir "$BASELINE_EXP_DIR"
)

FIT_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/framediff_scorer.py"
    --source_dir "$SOURCE_DIR"
    --bundle_root "$BUNDLE_ROOT"
    --steps "$TRAIN_STEPS"
    --batch_size "$BATCH_SIZE"
    --lr "$LEARNING_RATE"
    --seed "$SEED"
    --device "$DEVICE"
    --threads 4
)

printf -v FINAL_AUDIT_COMMAND "%q " "${AUDIT_COMMAND[@]}"
printf -v FINAL_FIT_COMMAND "%q " "${FIT_COMMAND[@]}"

# 8. DRY_RUN output
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_TAG}"
    echo "Baseline exp dir: ${BASELINE_EXP_DIR}"
    echo "Lambda file: ${LAMBDA_FILE}"
    echo "Bundle root: ${BUNDLE_ROOT}"
    echo "Audit command: ${FINAL_AUDIT_COMMAND}"
    echo "Final command: ${FINAL_FIT_COMMAND}"
    exit 0
fi

# 9. Final execution
mkdir -p "$LOG_DIR" "$BUNDLE_ROOT" "${EXP_DIR}/${LOG_GROUP}" "${PROJECT_ROOT}/.tmp" "${PROJECT_ROOT}/.mpl"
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

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-none} | Condition: ${CONDITION}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Allocated GPU:", torch.cuda.get_device_name(0))'

if [[ "$SKIP_BASELINE_AUDIT" != "1" ]]; then
    echo "Step 1: Auditing historical BehaviorTransfer-1M vanilla METRA baselines..."
    echo "Audit command: ${FINAL_AUDIT_COMMAND}"
    "${AUDIT_COMMAND[@]}"
fi

if [[ ! -f "$LAMBDA_FILE" ]]; then
    echo "Missing calibrated lambda file: ${LAMBDA_FILE}" >&2
    exit 1
fi
BEHAVIOR_LAMBDA="$("$VENV_PYTHON" -B - "$LAMBDA_FILE" <<'PY'
import math, sys
raw = open(sys.argv[1], encoding="utf-8").read().strip()
val = float(raw)
if not math.isfinite(val) or val <= 0.0:
    raise SystemExit(f"Invalid behavior_lambda in {sys.argv[1]}: {raw!r}")
print(f"{val:.8f}")
PY
)"
echo "Step 2: Validated fixed behavior_lambda=${BEHAVIOR_LAMBDA} from ${LAMBDA_FILE}"

echo "Step 3: Training 4-fold CV + 8-clip FrameDiff CNN and publishing immutable bundle..."
echo "Fit command: ${FINAL_FIT_COMMAND}"
BUILD_JSON="$("${FIT_COMMAND[@]}")"
echo "$BUILD_JSON"

read -r BUNDLE_DIR CKPT_PATH CKPT_SHA <<<"$("$VENV_PYTHON" -B - "$BUILD_JSON" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(d["bundle_dir"], d["checkpoint_path"], d["checkpoint_sha256"])
PY
)"
echo "Immutable candidate bundle: ${BUNDLE_DIR} (sha256=${CKPT_SHA})"

run_preflight() {
    local emb="$1"
    local rname="$2"
    local rdir="$3"
    local claim_dir="${EXP_DIR}/${LOG_GROUP}/.claims/${rname}.claim"
    mkdir -p "${EXP_DIR}/${LOG_GROUP}/.claims"
    if ! mkdir "$claim_dir" 2>/dev/null || [[ -e "$rdir" ]]; then
        echo "Preflight run dir already claimed or exists: ${rdir}" >&2
        exit 1
    fi
    local t0
    t0="$("$VENV_PYTHON" -B -c 'import time; print(time.perf_counter())')"
    "$VENV_PYTHON" -B -u "${PKG_DIR}/online/train.py" \
        --run_group "$LOG_GROUP" \
        --run_name "$rname" \
        --exp_dir "$EXP_DIR" \
        --embodiment "$emb" \
        --guidance_mode framediff_additive \
        --framediff_checkpoint "$CKPT_PATH" \
        --expected_framediff_sha256 "$CKPT_SHA" \
        --behavior_lambda "$BEHAVIOR_LAMBDA" \
        --encoder 0 \
        --dim_option 4 \
        --max_path_length "$PREFLIGHT_PATH_LEN" \
        --n_epochs "$PREFLIGHT_EPOCHS" \
        --traj_batch_size "$PREFLIGHT_TRAJ_BATCH" \
        --trans_minibatch_size 32 \
        --trans_optimization_epochs 4 \
        --sac_min_buffer_size "$PREFLIGHT_MIN_BUFFER" \
        --model_master_dim 128 \
        --n_epochs_per_eval 10 \
        --n_epochs_per_log 1 \
        --n_epochs_per_save 10 \
        --n_epochs_per_pt_save 10 \
        --use_gpu "$USE_GPU" \
        --n_parallel "$PREFLIGHT_N_PARALLEL" \
        --n_thread "$PREFLIGHT_N_THREAD" \
        --seed 0
    local t1
    t1="$("$VENV_PYTHON" -B -c 'import time; print(time.perf_counter())')"
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py" \
        --run_dir "$rdir" \
        --require_final \
        --steps 20 \
        --num_skills 4 \
        --threads 4
    "$VENV_PYTHON" -B - "$rdir/run_manifest.json" "$t0" "$t1" "$emb" "$CKPT_SHA" <<'PY'
import json, math, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
dt = max(float(sys.argv[3]) - float(sys.argv[2]), 1e-6)
emb = sys.argv[4]
exp_sha = sys.argv[5]
n_tr = int(m["measured_train_transitions"])
n_sc = int(m["measured_behavior_scored_transitions"])
n_wu = int(m["measured_behavior_warmup_transitions"])
n_non_wu = n_sc - n_wu
abs_r = m.get("post_warmup_abs_raw_reward_mean")
if n_tr <= 0:
    raise SystemExit(f"{emb} preflight recorded zero transitions")
if n_non_wu <= 0:
    raise SystemExit(f"{emb} preflight had zero non-warmup CNN scores (scored={n_sc}, warmup={n_wu})")
if abs_r is None or not math.isfinite(float(abs_r)) or float(abs_r) < 0.0:
    raise SystemExit(f"{emb} preflight did not cross SAC warmup (abs_r={abs_r!r})")
if str(m.get("framediff_scorer_sha256", "")).lower() != exp_sha.lower():
    raise SystemExit(f"{emb} preflight scorer SHA mismatch")
tps = n_tr / dt
est_hr = (1_000_000.0 / tps) / 3600.0
print(f"Preflight PASSED [{emb}]: {n_tr} transitions ({n_non_wu} non-warmup CNN scores) in {dt:.1f}s ({tps:.1f} steps/s, est 1M wall ~{est_hr:.2f}h), post_warmup_abs_r={abs_r:.4f}")
PY
}

echo "Step 4a: 4-worker spawn+EGL preflight on quad_target_long_light..."
run_preflight "quad_target_long_light" "$QUAD_SMOKE_NAME" "$QUAD_SMOKE_DIR"

echo "Step 4b: 4-worker spawn+EGL preflight on cheetah..."
run_preflight "cheetah" "$CHEETAH_SMOKE_NAME" "$CHEETAH_SMOKE_DIR"

if [[ "$SKIP_BASELINE_AUDIT" != "0" || "$USE_GPU" != "1" || "$PREFLIGHT_N_PARALLEL" != "4" || "$DEVICE" != "cuda" ]]; then
    echo "Development override detected (SKIP_BASELINE_AUDIT=${SKIP_BASELINE_AUDIT}, USE_GPU=${USE_GPU}, PREFLIGHT_N_PARALLEL=${PREFLIGHT_N_PARALLEL}, DEVICE=${DEVICE}). Candidate bundle built at ${BUNDLE_DIR}, refusing to publish production ready_bundle." >&2
    exit 1
fi

echo "Step 5: Publishing immutable content-addressed ready_bundle descriptor after production preflights passed..."
READY_BUNDLE="$("$VENV_PYTHON" -B - "$BUNDLE_DIR" "$CKPT_PATH" "$CKPT_SHA" "$BEHAVIOR_LAMBDA" "$QUAD_SMOKE_DIR/run_manifest.json" "$CHEETAH_SMOKE_DIR/run_manifest.json" <<'PY'
import json, sys
from pathlib import Path
from hierarchical_dodont.framediff_scorer import write_ready_bundle_descriptor

bundle_dir = Path(sys.argv[1])
ckpt_path = Path(sys.argv[2])
ckpt_sha = sys.argv[3]
lam = float(sys.argv[4])
quad_m = json.load(open(sys.argv[5], encoding="utf-8"))
cheetah_m = json.load(open(sys.argv[6], encoding="utf-8"))
report = {
    "quad_target_long_light": {
        "measured_train_transitions": int(quad_m["measured_train_transitions"]),
        "non_warmup_scored_transitions": int(quad_m["measured_behavior_scored_transitions"]) - int(quad_m["measured_behavior_warmup_transitions"]),
        "post_warmup_abs_raw_reward_mean": float(quad_m["post_warmup_abs_raw_reward_mean"]),
        "behavior_warmup_rate": quad_m["behavior_warmup_rate"],
        "framediff_scorer_sha256": str(quad_m["framediff_scorer_sha256"]),
    },
    "cheetah": {
        "measured_train_transitions": int(cheetah_m["measured_train_transitions"]),
        "non_warmup_scored_transitions": int(cheetah_m["measured_behavior_scored_transitions"]) - int(cheetah_m["measured_behavior_warmup_transitions"]),
        "post_warmup_abs_raw_reward_mean": float(cheetah_m["post_warmup_abs_raw_reward_mean"]),
        "behavior_warmup_rate": cheetah_m["behavior_warmup_rate"],
        "framediff_scorer_sha256": str(cheetah_m["framediff_scorer_sha256"]),
    },
}
desc = write_ready_bundle_descriptor(
    bundle_dir=bundle_dir,
    checkpoint_path=ckpt_path,
    checkpoint_sha256=ckpt_sha,
    behavior_lambda=lam,
    preflight_report=report,
    baseline_audited=True,
)
print(desc)
PY
)"
echo "Published verified immutable bundle descriptor: ${READY_BUNDLE}"
echo "Next step (submit 6-run array pinned to this immutable bundle):"
echo "  mkdir -p ${LOG_DIR}"
echo "  READY_BUNDLE=${READY_BUNDLE} sbatch --export=ALL,READY_BUNDLE=${READY_BUNDLE} ${PKG_DIR}/scripts/framediff_transfer_6runs_l40s.sbatch"
