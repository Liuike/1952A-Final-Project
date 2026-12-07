#!/usr/bin/env bash
#SBATCH --job-name=dino-build-preflight-l40s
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
BASELINE_LOG_GROUP="${BASELINE_LOG_GROUP:-BehaviorTransfer-1M}"
BASELINE_EXP_DIR="${BASELINE_EXP_DIR:-${EXP_DIR}/${BASELINE_LOG_GROUP}}"
BUNDLE_ROOT="${BUNDLE_ROOT:-${PKG_DIR}/artifacts/oscar_dino_locked}"
LAMBDA_FILE="${LAMBDA_FILE:-${PKG_DIR}/artifacts/oscar_behavior_locked/behavior_lambda.txt}"
CAL_MANIFEST="${CAL_MANIFEST:-${EXP_DIR}/BehaviorTransferCalibration/nominal_lambda_calibration_smoke__seed0__dim1024__ep32/run_manifest.json}"
BACKBONE_PATH="${BACKBONE_PATH:-${PKG_DIR}/artifacts/pretrained_dino/dinov2_vits14_pretrain.pth}"
EXPECTED_BACKBONE_SHA256="${EXPECTED_BACKBONE_SHA256:-b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9}"
SOURCE_DIR="${SOURCE_DIR:-${PROJECT_ROOT}/dodont-quadruped/.work/source}"

# 4. Condition & seed mapping
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONDITION="dino_vits14_build_and_3target_egl_preflight"
SEED="${SEED:-17}"

# 5. DINOv2 build & production-batchsize GPU preflight hyperparameters
IMG_SIZE="${IMG_SIZE:-224}"
DINO_BATCH_SIZE="${DINO_BATCH_SIZE:-256}"
DEVICE="${DEVICE:-cuda}"
USE_GPU="${USE_GPU:-1}"
PREFLIGHT_N_PARALLEL="${PREFLIGHT_N_PARALLEL:-4}"
PREFLIGHT_N_THREAD="${PREFLIGHT_N_THREAD:-1}"
PREFLIGHT_EPOCHS="${PREFLIGHT_EPOCHS:-2}"
PREFLIGHT_TRAJ_BATCH="${PREFLIGHT_TRAJ_BATCH:-8}"
PREFLIGHT_PATH_LEN="${PREFLIGHT_PATH_LEN:-200}"
PREFLIGHT_MIN_BUFFER="${PREFLIGHT_MIN_BUFFER:-1000}"
SKIP_BASELINE_AUDIT="${SKIP_BASELINE_AUDIT:-0}"

# 6. Logging metadata
LOG_GROUP="${LOG_GROUP:-DINOv2Preflight}"
RUN_TAG="${RUN_TAG:-j${SLURM_JOB_ID:-local}_s${SEED}}"

# 7. Command construction
AUDIT_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py"
    --audit_baseline_dir "$BASELINE_EXP_DIR"
)

FIT_COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/dino_scorer.py"
    --source_dir "$SOURCE_DIR"
    --backbone_path "$BACKBONE_PATH"
    --expected_backbone_sha256 "$EXPECTED_BACKBONE_SHA256"
    --bundle_root "$BUNDLE_ROOT"
    --img_size "$IMG_SIZE"
    --seed "$SEED"
    --device "$DEVICE"
    --batch_size 128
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
    echo "Calibration manifest: ${CAL_MANIFEST}"
    echo "Backbone path: ${BACKBONE_PATH}"
    echo "Bundle root: ${BUNDLE_ROOT}"
    echo "Audit command: ${FINAL_AUDIT_COMMAND}"
    echo "Final command: ${FINAL_FIT_COMMAND}"
    exit 0
fi

mkdir -p "$LOG_DIR" "$BUNDLE_ROOT" "${EXP_DIR}/${LOG_GROUP}"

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
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export XDG_CACHE_HOME="${PROJECT_ROOT}/.cache"
export MPLCONFIGDIR="${PROJECT_ROOT}/.mpl"
export TMPDIR="${PROJECT_ROOT}/.tmp"
export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Condition: ${CONDITION}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
    echo "Allocated GPU: ${GPU_NAME}"
fi

cd "$PROJECT_ROOT"

# Step 1: Audit historical vanilla METRA baselines (quad_target_long_light + cheetah)
if [[ "$SKIP_BASELINE_AUDIT" != "1" ]]; then
    echo "Step 1: Auditing historical BehaviorTransfer-1M vanilla METRA baselines..."
    echo "Audit command: ${FINAL_AUDIT_COMMAND}"
    "${AUDIT_COMMAND[@]}"
else
    echo "Step 1: SKIP_BASELINE_AUDIT=1 (ready_bundle will NOT be published)."
fi

# Step 2: Validate fixed behavior_lambda.txt AND verify nominal-only calibration provenance
if [[ ! -f "$LAMBDA_FILE" ]]; then
    echo "Missing locked behavior_lambda.txt: ${LAMBDA_FILE}" >&2
    exit 1
fi
if [[ ! -f "$CAL_MANIFEST" ]]; then
    echo "Missing nominal calibration manifest: ${CAL_MANIFEST}" >&2
    exit 1
fi
CAL_PARSED="$("$VENV_PYTHON" -B - "$LAMBDA_FILE" "$CAL_MANIFEST" <<'PY'
import hashlib, json, math, sys
from pathlib import Path

lam_raw = Path(sys.argv[1]).read_text(encoding="utf-8").strip()
lam_val = float(lam_raw)
if not math.isfinite(lam_val) or lam_val <= 0.0:
    raise SystemExit(f"Invalid behavior_lambda in {sys.argv[1]}: {lam_raw!r}")
lam_str = f"{lam_val:.8f}"
if float(lam_str) <= 0.0:
    raise SystemExit(f"behavior_lambda rounds to <= 0 at 8 decimals: {lam_raw!r}")

cal_path = Path(sys.argv[2])
cal_bytes = cal_path.read_bytes()
cal_sha = hashlib.sha256(cal_bytes).hexdigest()
cal = json.loads(cal_bytes.decode("utf-8"))
if cal.get("embodiment") != "quad_nominal" or cal.get("guidance_mode") != "metra":
    raise SystemExit(
        f"Calibration manifest provenance violation: embodiment={cal.get('embodiment')!r}, mode={cal.get('guidance_mode')!r}"
    )
rec = cal.get("recommended_behavior_lambda_25pct")
if rec is None or f"{float(rec):.8f}" != lam_str:
    raise SystemExit(
        f"behavior_lambda.txt ({lam_str}) != quad_nominal calibration manifest recommended_behavior_lambda_25pct ({rec!r})"
    )
print(lam_str)
print(cal_sha)
PY
)"
mapfile -t CAL_LINES <<< "$CAL_PARSED"
if (( ${#CAL_LINES[@]} != 2 )); then
    echo "Failed to parse validated calibration provenance." >&2
    exit 1
fi
BEHAVIOR_LAMBDA="${CAL_LINES[0]}"
CAL_MANIFEST_SHA256="${CAL_LINES[1]}"
echo "Step 2: Verified nominal-only behavior_lambda=${BEHAVIOR_LAMBDA} (cal_manifest_sha256=${CAL_MANIFEST_SHA256})"

# Step 3: Build & atomically publish immutable DINOv2 head bundle
echo "Step 3: Training posture-gated DINOv2 ViT-S/14 head on 8 pinned quad_nominal clips..."
echo "Fit command: ${FINAL_FIT_COMMAND}"
BUILD_JSON="$("${FIT_COMMAND[@]}")"
echo "$BUILD_JSON"

PARSED_BUNDLE="$("$VENV_PYTHON" -B - "$BUILD_JSON" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(d["bundle_dir"])
print(d["head_path"])
print(d["head_sha256"])
print(d["meta_sha256"])
print(d["backbone_path"])
print(d["backbone_sha256"])
PY
)"
mapfile -t BUNDLE_LINES <<< "$PARSED_BUNDLE"
if (( ${#BUNDLE_LINES[@]} != 6 )); then
    echo "Failed to parse DINO bundle output." >&2
    exit 1
fi
BUNDLE_DIR="${BUNDLE_LINES[0]}"
HEAD_PATH="${BUNDLE_LINES[1]}"
HEAD_SHA256="${BUNDLE_LINES[2]}"
META_SHA256="${BUNDLE_LINES[3]}"
RESOLVED_BB_PATH="${BUNDLE_LINES[4]}"
RESOLVED_BB_SHA256="${BUNDLE_LINES[5]}"
echo "Published immutable DINO bundle: ${BUNDLE_DIR} (head_sha256=${HEAD_SHA256}, meta_sha256=${META_SHA256})"

# Step 4: 4-worker spawn+EGL production-batchsize GPU preflights on ALL 3 unseen targets
PREFLIGHT_REPORT_FILE="${TMPDIR}/dino_preflight_report_${SLURM_JOB_ID:-local}.json"
echo '{}' > "$PREFLIGHT_REPORT_FILE"

run_preflight() {
    local target="$1"
    local run_name="preflight_${target}__${RUN_TAG}"
    local run_dir="${EXP_DIR}/${LOG_GROUP}/${run_name}"
    if [[ -e "$run_dir" ]]; then
        echo "Preflight run_dir already exists: ${run_dir}" >&2
        exit 1
    fi
    echo "Step 4 [${target}]: Running 4-worker spawn+EGL GPU preflight (${PREFLIGHT_EPOCHS}x${PREFLIGHT_TRAJ_BATCH}x${PREFLIGHT_PATH_LEN})..."
    local t0 t1
    t0="$(date +%s)"
    "$VENV_PYTHON" -B -u "${PKG_DIR}/online/train.py" \
        --run_group "$LOG_GROUP" \
        --run_name "$run_name" \
        --exp_dir "$EXP_DIR" \
        --embodiment "$target" \
        --guidance_mode dino_additive \
        --dino_checkpoint "$HEAD_PATH" \
        --expected_dino_sha256 "$HEAD_SHA256" \
        --dino_backbone_weights "$RESOLVED_BB_PATH" \
        --expected_dino_backbone_sha256 "$RESOLVED_BB_SHA256" \
        --dino_batch_size "$DINO_BATCH_SIZE" \
        --behavior_lambda "$BEHAVIOR_LAMBDA" \
        --encoder 0 \
        --dim_option 4 \
        --max_path_length "$PREFLIGHT_PATH_LEN" \
        --n_epochs "$PREFLIGHT_EPOCHS" \
        --traj_batch_size "$PREFLIGHT_TRAJ_BATCH" \
        --trans_minibatch_size 256 \
        --trans_optimization_epochs 10 \
        --sac_min_buffer_size "$PREFLIGHT_MIN_BUFFER" \
        --sac_max_buffer_size 50000 \
        --model_master_dim 1024 \
        --model_master_num_layers 2 \
        --common_lr 1e-4 \
        --alpha 0.01 \
        --sac_tau 5e-3 \
        --sac_discount 0.99 \
        --dual_lam 30.0 \
        --dual_slack 1e-3 \
        --dual_dist one \
        --n_epochs_per_eval 10 \
        --n_epochs_per_log 1 \
        --n_epochs_per_save 10 \
        --n_epochs_per_pt_save 10 \
        --num_random_trajectories 8 \
        --use_gpu "$USE_GPU" \
        --n_parallel "$PREFLIGHT_N_PARALLEL" \
        --n_thread "$PREFLIGHT_N_THREAD" \
        --seed "$SEED"
    t1="$(date +%s)"

    # Verify fresh manifest + final eval
    "$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py" \
        --run_dir "$run_dir" \
        --require_final \
        --steps 20 \
        --num_skills 4 \
        --threads 4

    "$VENV_PYTHON" -B - "$run_dir" "$target" "$HEAD_SHA256" "$RESOLVED_BB_SHA256" "$BEHAVIOR_LAMBDA" "$PREFLIGHT_MIN_BUFFER" "$((t1 - t0))" "$PREFLIGHT_REPORT_FILE" "$DINO_BATCH_SIZE" <<'PY'
import json, math, sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import validate_dino_execution_env

run_dir = Path(sys.argv[1])
target = sys.argv[2]
exp_head = sys.argv[3].strip().lower()
exp_bb = sys.argv[4].strip().lower()
exp_lam = float(sys.argv[5])
exp_min_buf = int(sys.argv[6])
wall_s = max(1, int(sys.argv[7]))
report_file = Path(sys.argv[8])
exp_bs = int(sys.argv[9])

manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
if Path(manifest["log_dir"]).resolve() != run_dir.resolve():
    raise SystemExit(f"Manifest log_dir mismatch: {manifest['log_dir']} != {run_dir}")
if manifest.get("embodiment") != target or manifest.get("guidance_mode") != "dino_additive":
    raise SystemExit(f"Preflight manifest target/mode mismatch: {manifest.get('embodiment')}/{manifest.get('guidance_mode')}")
if f"{float(manifest.get('behavior_lambda', -1.0)):.8f}" != f"{exp_lam:.8f}":
    raise SystemExit("Preflight manifest behavior_lambda mismatch")
if manifest.get("dino_scorer_sha256", "").lower() != exp_head:
    raise SystemExit("Preflight dino_scorer_sha256 mismatch")
if manifest.get("dino_backbone_sha256", "").lower() != exp_bb:
    raise SystemExit("Preflight dino_backbone_sha256 mismatch")
ex = manifest.get("execution_env", {})
validate_dino_execution_env(ex, expected_dino_batch_size=exp_bs, label=f"Preflight[{target}]")

n_trans = int(manifest["measured_train_transitions"])
n_sc = int(manifest["measured_behavior_scored_transitions"])
n_wu = int(manifest["measured_behavior_warmup_transitions"])
non_wu = n_sc - n_wu
abs_r = manifest.get("post_warmup_abs_raw_reward_mean")
if n_trans <= exp_min_buf or non_wu <= 0 or abs_r is None or not math.isfinite(float(abs_r)):
    raise SystemExit(f"Invalid preflight stats: n_trans={n_trans}, non_wu={non_wu}, abs_r={abs_r!r}")

report = json.loads(report_file.read_text(encoding="utf-8"))
report[target] = {
    "preflight_protocol_version": 1,
    "dino_scorer_sha256": str(manifest["dino_scorer_sha256"]).lower(),
    "dino_backbone_sha256": str(manifest["dino_backbone_sha256"]).lower(),
    "behavior_lambda": float(f"{float(manifest['behavior_lambda']):.8f}"),
    "device": str(ex["device"]),
    "n_parallel": int(ex["n_parallel"]),
    "local_sampler": bool(ex["local_sampler"]),
    "start_method": str(ex["start_method"]),
    "mujoco_gl": str(ex["mujoco_gl"]).lower(),
    "replay_has_rgb": bool(ex["replay_has_rgb"]),
    "sac_updates_ran": bool(ex["sac_updates_ran"]),
    "dino_batch_size": int(ex["dino_batch_size"]),
    "traj_batch_size": int(manifest["traj_batch_size"]),
    "max_path_length": int(manifest["max_path_length"]),
    "sac_min_buffer_size": exp_min_buf,
    "measured_train_transitions": n_trans,
    "non_warmup_scored_transitions": int(non_wu),
    "behavior_warmup_rate": float(manifest["behavior_warmup_rate"]),
    "post_warmup_abs_raw_reward_mean": float(abs_r),
    "wall_seconds": wall_s,
}
report_file.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
print(
    f"Preflight PASSED [{target}]: {n_trans} transitions ({non_wu} non-warmup DINO scores) "
    f"in {wall_s}s, post_warmup_abs_r={float(abs_r):.4f}, replay_has_rgb=False"
)
PY
}

run_preflight "quad_target_long_light"
run_preflight "cheetah"
run_preflight "walker"

# Step 5: Publish immutable ready_bundle_<desc_sha12>.json only when production checks passed
if [[ "$SKIP_BASELINE_AUDIT" == "1" || "$USE_GPU" != "1" || "$PREFLIGHT_N_PARALLEL" != "4" || "$DINO_BATCH_SIZE" != "256" || "$PREFLIGHT_TRAJ_BATCH" != "8" || "$PREFLIGHT_PATH_LEN" != "200" ]]; then
    echo "Non-production override detected; skipping ready_bundle publication." >&2
    exit 1
fi

echo "Step 5: Publishing immutable content-addressed DINO ready_bundle descriptor..."
READY_DESC="$("$VENV_PYTHON" -B - "$BUNDLE_DIR" "$RESOLVED_BB_PATH" "$BEHAVIOR_LAMBDA" "$CAL_MANIFEST_SHA256" "$PREFLIGHT_REPORT_FILE" "$META_SHA256" <<'PY'
import json, sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import write_dino_ready_bundle_descriptor

out = write_dino_ready_bundle_descriptor(
    Path(sys.argv[1]),
    backbone_path=Path(sys.argv[2]),
    behavior_lambda=float(sys.argv[3]),
    calibration_manifest_sha256=sys.argv[4],
    preflight_report=json.loads(Path(sys.argv[5]).read_text(encoding="utf-8")),
    expected_meta_sha256=sys.argv[6],
    baseline_audited=True,
)
print(str(out))
PY
)"
echo "Published verified immutable DINO ready descriptor: ${READY_DESC}"
echo "Next step (submit 12-run Stage 3 sweep pinned to this immutable bundle):"
echo "  READY_BUNDLE=${READY_DESC} sbatch --export=ALL,READY_BUNDLE=${READY_DESC} ${PKG_DIR}/scripts/dino_transfer_12runs_l40s.sbatch"
