#!/usr/bin/env bash
#SBATCH --job-name=vjepa-v2-ratio025-norm2m-12runs-l40s
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-11%2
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
VJEPA_VENV="${VJEPA_VENV:-${PROJECT_ROOT}/.venv_vjepa}"
VJEPA_PYTHON="${VJEPA_PYTHON:-${VJEPA_VENV}/bin/python}"
HF_HOME="${HF_HOME:-${PROJECT_ROOT}/.cache/huggingface}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp}"
if [[ "$EXP_DIR" != /* ]]; then
    EXP_DIR="$(pwd)/${EXP_DIR}"
fi
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"

# Pinned V-JEPA 2 v2 head & backbone digests (strictly trained on 8 quad_nominal clips)
VJEPA_HEAD="${VJEPA_HEAD:-${PKG_DIR}/artifacts/scorers/vjepa_v2_head.pt}"
VJEPA_HEAD_SHA256="${VJEPA_HEAD_SHA256:-b26e93ab8c42dfc67df6d73c423619fb23be7aef64ca66091181b7c3f1701a3e}"
VJEPA_MODEL_SHA256="${VJEPA_MODEL_SHA256:-25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b}"
VJEPA_MODEL_REVISION="${VJEPA_MODEL_REVISION:-b3c1679b7c34d3255ef3547f27c7b226aefab26f}"
VJEPA_SNAPSHOT_DIR="${VJEPA_SNAPSHOT_DIR:-${HF_HOME}/hub/models--facebook--vjepa2-vitl-fpc64-256/snapshots/${VJEPA_MODEL_REVISION}}"

# 4. Explicit array-task to (condition, embodiment, pooling, stride, seed) mapping
# Production (PILOT=0, tasks 0..11):
#   0..2:  quad_target_long_light x center_gauss (full) x stride=5  x seeds 0, 1, 2
#   3..5:  quad_target_long_light x uniform      (full) x stride=5  x seeds 0, 1, 2
#   6..8:  cheetah (cont d=4)     x center_gauss (full) x stride=10 x seeds 0, 1, 2
#   9..11: cheetah (cont d=4)     x uniform      (full) x stride=10 x seeds 0, 1, 2
# Pilot (PILOT=1, tasks 0..1):
#   0: quad_target_long_light x center_gauss (full) x stride=5  x seed 0
#   1: cheetah (cont d=4)     x center_gauss (full) x stride=10 x seed 0
PILOT="${PILOT:-0}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if [[ "$PILOT" == "1" ]]; then
    if (( TASK_ID == 0 )); then
        CONDITION="quad_long_light_vjepa_v2_center_ratio025_pilot"
        EMBODIMENT="quad_target_long_light"
        VJEPA_POOLING="center_gauss"
        POOL_TAG="center"
        VJEPA_ANCHOR_STRIDE="5"
        SEED="0"
    elif (( TASK_ID == 1 )); then
        CONDITION="cheetah_cont_d4_vjepa_v2_center_ratio025_pilot"
        EMBODIMENT="cheetah"
        VJEPA_POOLING="center_gauss"
        POOL_TAG="center"
        VJEPA_ANCHOR_STRIDE="10"
        SEED="0"
    else
        echo "Unknown pilot SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..1)" >&2
        exit 1
    fi
else
    if (( TASK_ID >= 0 && TASK_ID < 3 )); then
        CONDITION="quad_long_light_vjepa_v2_center_ratio025"
        EMBODIMENT="quad_target_long_light"
        VJEPA_POOLING="center_gauss"
        POOL_TAG="center"
        VJEPA_ANCHOR_STRIDE="5"
        SEED="$((TASK_ID - 0))"
    elif (( TASK_ID >= 3 && TASK_ID < 6 )); then
        CONDITION="quad_long_light_vjepa_v2_uniform_ratio025"
        EMBODIMENT="quad_target_long_light"
        VJEPA_POOLING="uniform"
        POOL_TAG="uniform"
        VJEPA_ANCHOR_STRIDE="5"
        SEED="$((TASK_ID - 3))"
    elif (( TASK_ID >= 6 && TASK_ID < 9 )); then
        CONDITION="cheetah_cont_d4_vjepa_v2_center_ratio025"
        EMBODIMENT="cheetah"
        VJEPA_POOLING="center_gauss"
        POOL_TAG="center"
        VJEPA_ANCHOR_STRIDE="10"
        SEED="$((TASK_ID - 6))"
    elif (( TASK_ID >= 9 && TASK_ID < 12 )); then
        CONDITION="cheetah_cont_d4_vjepa_v2_uniform_ratio025"
        EMBODIMENT="cheetah"
        VJEPA_POOLING="uniform"
        POOL_TAG="uniform"
        VJEPA_ANCHOR_STRIDE="10"
        SEED="$((TASK_ID - 9))"
    else
        echo "Unknown SLURM_ARRAY_TASK_ID: ${TASK_ID} (expected 0..11)" >&2
        exit 1
    fi
fi

# 5. Shared normalized 2M METRA + SAC hyperparameters (exact parity with DinoV2Ratio025-Norm2M)
GUIDANCE_MODE="vjepa_additive"
ENCODER="0"
NORMALIZER_TYPE="${NORMALIZER_TYPE:-preset}"
DIM_OPTION="4"
DISCRETE="0"
UNIT_LENGTH="1"
MAX_PATH_LENGTH="${MAX_PATH_LENGTH:-200}"
TRAJ_BATCH_SIZE="${TRAJ_BATCH_SIZE:-8}"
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
NUM_RANDOM_TRAJECTORIES="${NUM_RANDOM_TRAJECTORIES:-48}"
USE_GPU="${USE_GPU:-1}"
N_PARALLEL="${N_PARALLEL:-4}"
N_THREAD="${N_THREAD:-1}"
VJEPA_BATCH_SIZE="${VJEPA_BATCH_SIZE:-16}"
VJEPA_INTERNAL_BATCH_SIZE="${VJEPA_INTERNAL_BATCH_SIZE:-8}"
BEHAVIOR_RATIO="${BEHAVIOR_RATIO:-0.25}"
BEHAVIOR_RATIO_MOMENTUM="${BEHAVIOR_RATIO_MOMENTUM:-0.005}"
BEHAVIOR_RATIO_EPS="${BEHAVIOR_RATIO_EPS:-1e-4}"
BEHAVIOR_RATIO_MAX_LAMBDA="${BEHAVIOR_RATIO_MAX_LAMBDA:-10.0}"
EVAL_NUM_SKILLS="${EVAL_NUM_SKILLS:-32}"

if [[ "$PILOT" == "1" ]]; then
    N_EPOCHS="${N_EPOCHS:-15}"
    N_EPOCHS_PER_EVAL="${N_EPOCHS_PER_EVAL:-10}"
    N_EPOCHS_PER_LOG="${N_EPOCHS_PER_LOG:-1}"
    N_EPOCHS_PER_SAVE="${N_EPOCHS_PER_SAVE:-12}"
    N_EPOCHS_PER_PT_SAVE="${N_EPOCHS_PER_PT_SAVE:-12}"
    DEFAULT_LOG_GROUP="VJEPAV2Ratio025-Pilot"
else
    N_EPOCHS="${N_EPOCHS:-1250}"
    N_EPOCHS_PER_EVAL="${N_EPOCHS_PER_EVAL:-125}"
    N_EPOCHS_PER_LOG="${N_EPOCHS_PER_LOG:-10}"
    N_EPOCHS_PER_SAVE="${N_EPOCHS_PER_SAVE:-250}"
    N_EPOCHS_PER_PT_SAVE="${N_EPOCHS_PER_PT_SAVE:-250}"
    DEFAULT_LOG_GROUP="VJEPAV2Ratio025-Norm2M"
fi
EXPECTED_TRANSITIONS="$((N_EPOCHS * TRAJ_BATCH_SIZE * MAX_PATH_LENGTH))"

# 6. Pinned observation normalizer preset & pre-claim artifact check
OBS_PRESET_PATH="${OBS_PRESET_PATH:-${PRESET_DIR}/${EMBODIMENT}.json}"
OBS_PRESET_SHA_FILE="${OBS_PRESET_PATH%.json}.sha256"
OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-}"
if [[ -z "$OBS_PRESET_SHA256" && -f "$OBS_PRESET_SHA_FILE" ]]; then
    OBS_PRESET_SHA256="$(tr -d '[:space:]' < "$OBS_PRESET_SHA_FILE")"
fi
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    for req_file in \
        "$OBS_PRESET_PATH" \
        "$VJEPA_HEAD" \
        "${VJEPA_HEAD%.pt}.sha256" \
        "${VJEPA_SNAPSHOT_DIR}/model.safetensors" \
        "${VJEPA_SNAPSHOT_DIR}/config.json"
    do
        if [[ ! -f "$req_file" ]]; then
            echo "Missing required artifact: ${req_file}" >&2
            exit 1
        fi
    done
    if [[ ! -x "$VENV_PYTHON" ]]; then
        echo "Main project Python is missing or not executable: ${VENV_PYTHON}" >&2
        exit 1
    fi
    if [[ ! -x "$VJEPA_PYTHON" ]]; then
        echo "V-JEPA sidecar Python is missing or not executable: ${VJEPA_PYTHON}" >&2
        exit 1
    fi
    if [[ -z "$OBS_PRESET_SHA256" ]]; then
        echo "Missing pinned OBS_PRESET_SHA256 (checked ${OBS_PRESET_SHA_FILE})." >&2
        exit 1
    fi
else
    OBS_PRESET_SHA256="${OBS_PRESET_SHA256:-<pending-preset-sha256>}"
fi

# 7. Semantic logging metadata
LOG_GROUP="${LOG_GROUP:-${DEFAULT_LOG_GROUP}}"
ATTEMPT_SUFFIX=""
if [[ -n "${ATTEMPT_TAG:-}" ]]; then
    ATTEMPT_SUFFIX="__${ATTEMPT_TAG}"
fi
HEAD_TAG="${VJEPA_HEAD_SHA256:0:8}"
NORM_TAG="norm-${OBS_PRESET_SHA256:0:8}"
if [[ "$OBS_PRESET_SHA256" == "<"* ]]; then
    NORM_TAG="norm-preset"
fi
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__rho${BEHAVIOR_RATIO}__m${BEHAVIOR_RATIO_MOMENTUM}__st${VJEPA_ANCHOR_STRIDE}__ep${N_EPOCHS}__to${TRANS_OPTIMIZATION_EPOCHS}__vj${HEAD_TAG}__${NORM_TAG}${ATTEMPT_SUFFIX}}"
RUN_DIR="${EXP_DIR}/${LOG_GROUP}/${RUN_NAME}"
CLAIM_ROOT="${EXP_DIR}/${LOG_GROUP}/.claims"
CLAIM_FILE="${CLAIM_ROOT}/${RUN_NAME}.claim"
DONE_MARKER="${RUN_DIR}/.eval_complete"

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
    --vjepa_checkpoint "$VJEPA_HEAD"
    --expected_vjepa_sha256 "$VJEPA_HEAD_SHA256"
    --expected_vjepa_model_sha256 "$VJEPA_MODEL_SHA256"
    --vjepa_python "$VJEPA_PYTHON"
    --vjepa_model_dir "$VJEPA_SNAPSHOT_DIR"
    --vjepa_pooling "$VJEPA_POOLING"
    --vjepa_batch_size "$VJEPA_BATCH_SIZE"
    --vjepa_internal_batch_size "$VJEPA_INTERNAL_BATCH_SIZE"
    --vjepa_anchor_stride "$VJEPA_ANCHOR_STRIDE"
    --behavior_ratio "$BEHAVIOR_RATIO"
    --behavior_ratio_momentum "$BEHAVIOR_RATIO_MOMENTUM"
    --behavior_ratio_eps "$BEHAVIOR_RATIO_EPS"
    --behavior_ratio_max_lambda "$BEHAVIOR_RATIO_MAX_LAMBDA"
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
    echo "Pilot mode: ${PILOT}"
    echo "Condition: ${CONDITION}"
    echo "Embodiment: ${EMBODIMENT}"
    echo "V-JEPA pooling: ${VJEPA_POOLING} (${POOL_TAG}) | stride=${VJEPA_ANCHOR_STRIDE} | batch=${VJEPA_BATCH_SIZE} | internal_batch=${VJEPA_INTERNAL_BATCH_SIZE}"
    echo "V-JEPA head: ${VJEPA_HEAD} | sha256=${VJEPA_HEAD_SHA256}"
    echo "V-JEPA model snapshot: ${VJEPA_SNAPSHOT_DIR} | sha256=${VJEPA_MODEL_SHA256}"
    echo "Behavior ratio: rho=${BEHAVIOR_RATIO} | momentum=${BEHAVIOR_RATIO_MOMENTUM} | eps=${BEHAVIOR_RATIO_EPS} | max_lambda=${BEHAVIOR_RATIO_MAX_LAMBDA}"
    echo "Obs normalizer: preset=${OBS_PRESET_PATH} | sha256=${OBS_PRESET_SHA256}"
    echo "Expected transitions: ${EXPECTED_TRANSITIONS} (n_epochs=${N_EPOCHS}, eval=${N_EPOCHS_PER_EVAL}, save=${N_EPOCHS_PER_SAVE})"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Run dir: ${RUN_DIR}"
    echo "Final command: ${FINAL_COMMAND}"
    echo "Evaluation command: ${FINAL_EVAL_COMMAND}"
    exit 0
fi

# 10. Final execution (CUDA preflight BEFORE atomic file-link claim)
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
export HF_HOME
export HF_HUB_OFFLINE=1
export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$HF_HOME"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | ArrayTask: ${TASK_ID} | Pilot: ${PILOT} | Run: ${RUN_NAME}"
echo "Embodiment: ${EMBODIMENT} | Pooling: ${VJEPA_POOLING} | Stride: ${VJEPA_ANCHOR_STRIDE} | Ratio: ${BEHAVIOR_RATIO} (m=${BEHAVIOR_RATIO_MOMENTUM}) | Seed: ${SEED}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

cd "$PROJECT_ROOT"
"$VENV_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in main environment"; print("Main environment GPU:", torch.cuda.get_device_name(0))'
"$VJEPA_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in V-JEPA environment"; print("V-JEPA environment GPU:", torch.cuda.get_device_name(0))'

# Atomic file-link claim (mktemp + ln -T: unique across nodes, zero ownerless window, fail-closed)
HOST_NAME="$(hostname)"
STARTED_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
OWNER_TOKEN="${SLURM_JOB_ID:-local}:${TASK_ID}:${HOST_NAME}:$$:${STARTED_UTC}"
CLAIM_TMP="$(mktemp "${CLAIM_ROOT}/.${RUN_NAME}.claim.XXXXXX")"
cat > "$CLAIM_TMP" <<EOF
OWNER_TOKEN=${OWNER_TOKEN}
SLURM_JOB_ID=${SLURM_JOB_ID:-local}
SLURM_ARRAY_TASK_ID=${TASK_ID}
HOST=${HOST_NAME}
PID=$$
STARTED_UTC=${STARTED_UTC}
RUN_NAME=${RUN_NAME}
EOF
if ! ln -T -- "$CLAIM_TMP" "$CLAIM_FILE" 2>/dev/null; then
    rm -f -- "$CLAIM_TMP"
    echo "Run already claimed (fail-closed, no auto-stealing): ${CLAIM_FILE}" >&2
    if [[ -f "$CLAIM_FILE" ]]; then
        cat "$CLAIM_FILE" >&2 || true
    fi
    echo "If this claim is stale after a SIGKILL/node failure, inspect/remove ${CLAIM_FILE} or relaunch with ATTEMPT_TAG=r2." >&2
    exit 1
fi
rm -f -- "$CLAIM_TMP"

cleanup_claim() {
    if [[ -f "$CLAIM_FILE" ]] && grep -Fqx "OWNER_TOKEN=${OWNER_TOKEN}" "$CLAIM_FILE" 2>/dev/null; then
        rm -f -- "$CLAIM_FILE" || true
    fi
}
trap cleanup_claim EXIT

verify_manifest() {
    "$VENV_PYTHON" -B - \
        "$RUN_DIR" \
        "$EMBODIMENT" \
        "$SEED" \
        "$GUIDANCE_MODE" \
        "$ENCODER" \
        "$NORMALIZER_TYPE" \
        "$DIM_OPTION" \
        "$DISCRETE" \
        "$UNIT_LENGTH" \
        "$N_EPOCHS" \
        "$TRAJ_BATCH_SIZE" \
        "$MAX_PATH_LENGTH" \
        "$EXPECTED_TRANSITIONS" \
        "$TRANS_MINIBATCH_SIZE" \
        "$TRANS_OPTIMIZATION_EPOCHS" \
        "$SAC_MIN_BUFFER_SIZE" \
        "$SAC_MAX_BUFFER_SIZE" \
        "$MODEL_MASTER_DIM" \
        "$MODEL_MASTER_NUM_LAYERS" \
        "$COMMON_LR" \
        "$ALPHA" \
        "$SAC_TAU" \
        "$SAC_DISCOUNT" \
        "$DUAL_LAM" \
        "$DUAL_SLACK" \
        "$DUAL_DIST" \
        "$N_EPOCHS_PER_EVAL" \
        "$N_EPOCHS_PER_LOG" \
        "$N_EPOCHS_PER_SAVE" \
        "$N_EPOCHS_PER_PT_SAVE" \
        "$NUM_RANDOM_TRAJECTORIES" \
        "$USE_GPU" \
        "$N_PARALLEL" \
        "$N_THREAD" \
        "$VJEPA_HEAD_SHA256" \
        "$VJEPA_MODEL_SHA256" \
        "$VJEPA_POOLING" \
        "$VJEPA_ANCHOR_STRIDE" \
        "$VJEPA_BATCH_SIZE" \
        "$VJEPA_INTERNAL_BATCH_SIZE" \
        "$OBS_PRESET_SHA256" \
        "$BEHAVIOR_RATIO" \
        "$BEHAVIOR_RATIO_MOMENTUM" \
        "$BEHAVIOR_RATIO_EPS" \
        "$BEHAVIOR_RATIO_MAX_LAMBDA" <<'PY'
import hashlib, json, math, sys
from pathlib import Path
from hierarchical_dodont.vjepa_scorer import validate_vjepa_execution_env

(
    rdir_s, exp_emb, exp_seed_s, exp_mode, exp_enc_s, exp_norm_type,
    exp_dim_s, exp_disc_s, exp_unit_s, exp_ep_s, exp_tb_s, exp_mpl_s,
    exp_trans_s, exp_tmb_s, exp_toe_s, exp_smin_s, exp_smax_s,
    exp_mdim_s, exp_mlay_s, exp_lr_s, exp_alpha_s, exp_tau_s, exp_disc_sac_s,
    exp_dlam_s, exp_dslack_s, exp_ddist, exp_eval_ep_s, exp_log_ep_s,
    exp_save_ep_s, exp_pt_ep_s, exp_nrand_s, exp_gpu_s, exp_npar_s, exp_nthr_s,
    exp_head_s, exp_model_s, exp_pool, exp_stride_s, exp_vbs_s, exp_vibs_s,
    exp_norm_s, exp_ratio_s, exp_mom_s, exp_eps_s, exp_max_lam_s,
) = sys.argv[1:46]

rdir = Path(rdir_s).resolve()
exp_seed = int(exp_seed_s)
exp_enc = int(exp_enc_s)
exp_dim = int(exp_dim_s)
exp_disc = int(exp_disc_s)
exp_unit = int(exp_unit_s)
exp_ep = int(exp_ep_s)
exp_tb = int(exp_tb_s)
exp_mpl = int(exp_mpl_s)
exp_trans = int(exp_trans_s)
exp_head = exp_head_s.strip().lower()
exp_model = exp_model_s.strip().lower()
exp_stride = int(exp_stride_s)
exp_vbs = int(exp_vbs_s)
exp_vibs = int(exp_vibs_s)
exp_norm = exp_norm_s.strip().lower()
exp_ratio = float(exp_ratio_s)
exp_mom = float(exp_mom_s)
exp_eps = float(exp_eps_s)
exp_max_lam = float(exp_max_lam_s)

mpath = rdir / "run_manifest.json"
ckpt_path = rdir / "option_policy_final.pt"
if not mpath.is_file():
    raise SystemExit(f"Expected run_manifest.json missing in {rdir}")
if not ckpt_path.is_file():
    raise SystemExit(f"Expected option_policy_final.pt missing in {rdir}")
m = json.loads(mpath.read_text(encoding="utf-8"))
if Path(str(m.get("log_dir", ""))).resolve() != rdir:
    raise SystemExit(f"Manifest log_dir mismatch: {m.get('log_dir')} != {rdir}")
if str(m.get("embodiment", "")) != exp_emb:
    raise SystemExit(f"Manifest embodiment mismatch: {m.get('embodiment')} != {exp_emb}")
if int(m.get("seed", -1)) != exp_seed:
    raise SystemExit(f"Manifest seed mismatch: {m.get('seed')} != {exp_seed}")
if str(m.get("guidance_mode", "")) != exp_mode:
    raise SystemExit(f"Manifest guidance_mode mismatch: {m.get('guidance_mode')} != {exp_mode}")
if int(m.get("encoder", -1)) != exp_enc:
    raise SystemExit(f"Manifest encoder mismatch: {m.get('encoder')} != {exp_enc}")
if str(m.get("normalizer_type", "")) != exp_norm_type:
    raise SystemExit(f"Manifest normalizer_type mismatch: {m.get('normalizer_type')} != {exp_norm_type}")
if int(m.get("dim_option", -1)) != exp_dim:
    raise SystemExit(f"Manifest dim_option mismatch: {m.get('dim_option')} != {exp_dim}")
if int(m.get("discrete", -1)) != exp_disc:
    raise SystemExit(f"Manifest discrete mismatch: {m.get('discrete')} != {exp_disc}")
if int(m.get("unit_length", -1)) != exp_unit:
    raise SystemExit(f"Manifest unit_length mismatch: {m.get('unit_length')} != {exp_unit}")
if int(m.get("n_epochs", -1)) != exp_ep or int(m.get("traj_batch_size", -1)) != exp_tb or int(m.get("max_path_length", -1)) != exp_mpl:
    raise SystemExit("Manifest epoch/batch/horizon mismatch.")
if int(m.get("measured_train_transitions", -1)) != exp_trans:
    raise SystemExit(f"Manifest measured_train_transitions={m.get('measured_train_transitions')} != {exp_trans}")
if int(m.get("measured_vjepa_anchor_clips", 0)) <= 0:
    raise SystemExit(f"Manifest measured_vjepa_anchor_clips must be > 0, got {m.get('measured_vjepa_anchor_clips')!r}")
if m.get("digest_pinned") is not True:
    raise SystemExit("Manifest digest_pinned must be True.")
if m.get("replay_has_rgb") is not False:
    raise SystemExit(f"Manifest replay_has_rgb must be False, got {m.get('replay_has_rgb')!r}")

rtc = m.get("resolved_training_config") or {}
int_checks = {
    "encoder": exp_enc,
    "dim_option": exp_dim,
    "discrete": exp_disc,
    "unit_length": exp_unit,
    "n_epochs": exp_ep,
    "traj_batch_size": exp_tb,
    "max_path_length": exp_mpl,
    "trans_minibatch_size": int(exp_tmb_s),
    "trans_optimization_epochs": int(exp_toe_s),
    "sac_min_buffer_size": int(exp_smin_s),
    "sac_max_buffer_size": int(exp_smax_s),
    "model_master_dim": int(exp_mdim_s),
    "model_master_num_layers": int(exp_mlay_s),
    "n_epochs_per_eval": int(exp_eval_ep_s),
    "n_epochs_per_log": int(exp_log_ep_s),
    "n_epochs_per_save": int(exp_save_ep_s),
    "n_epochs_per_pt_save": int(exp_pt_ep_s),
    "num_random_trajectories": int(exp_nrand_s),
    "use_gpu": int(exp_gpu_s),
    "n_parallel": int(exp_npar_s),
    "n_thread": int(exp_nthr_s),
    "action_repeat": 2,
}
for k, v in int_checks.items():
    if int(rtc.get(k, -999999)) != v:
        raise SystemExit(f"Manifest resolved_training_config[{k}]={rtc.get(k)!r} != {v}")
if rtc.get("local_sampler") is not False:
    raise SystemExit(f"Manifest resolved_training_config[local_sampler]={rtc.get('local_sampler')!r} != False")
float_checks = {
    "common_lr": float(exp_lr_s),
    "alpha": float(exp_alpha_s),
    "sac_tau": float(exp_tau_s),
    "sac_discount": float(exp_disc_sac_s),
    "dual_lam": float(exp_dlam_s),
    "dual_slack": float(exp_dslack_s),
}
for k, v in float_checks.items():
    if not math.isclose(float(rtc.get(k, float("nan"))), v, rel_tol=1e-6, abs_tol=1e-12):
        raise SystemExit(f"Manifest resolved_training_config[{k}]={rtc.get(k)!r} != {v}")
if str(rtc.get("normalizer_type", "")) != exp_norm_type:
    raise SystemExit(f"Manifest resolved_training_config[normalizer_type]={rtc.get('normalizer_type')!r} != {exp_norm_type!r}")
if str(rtc.get("dual_dist", "")) != exp_ddist:
    raise SystemExit(f"Manifest resolved_training_config[dual_dist]={rtc.get('dual_dist')!r} != {exp_ddist!r}")

if str(m.get("vjepa_head_sha256", "")).lower() != exp_head:
    raise SystemExit("Manifest vjepa_head_sha256 mismatch.")
if str(m.get("vjepa_model_sha256", "")).lower() != exp_model:
    raise SystemExit("Manifest vjepa_model_sha256 mismatch.")
if str(m.get("vjepa_pooling", "")) != exp_pool:
    raise SystemExit(f"Manifest vjepa_pooling={m.get('vjepa_pooling')!r} != {exp_pool!r}")
if int(m.get("vjepa_anchor_stride", -1)) != exp_stride:
    raise SystemExit(f"Manifest vjepa_anchor_stride={m.get('vjepa_anchor_stride')!r} != {exp_stride}")
if int(m.get("vjepa_batch_size", -1)) != exp_vbs:
    raise SystemExit(f"Manifest vjepa_batch_size={m.get('vjepa_batch_size')!r} != {exp_vbs}")
if int(m.get("vjepa_internal_batch_size", -1)) != exp_vibs:
    raise SystemExit(f"Manifest vjepa_internal_batch_size={m.get('vjepa_internal_batch_size')!r} != {exp_vibs}")
if m.get("normalize_obs") is not True or str(m.get("obs_normalizer_sha256", "")).lower() != exp_norm:
    raise SystemExit("Manifest obs_normalizer mismatch.")

if str(m.get("behavior_scaling_mode", "")) != "ratio_ema_std":
    raise SystemExit(f"Manifest behavior_scaling_mode mismatch: {m.get('behavior_scaling_mode')!r}")
if not math.isclose(float(m.get("behavior_lambda", -1.0)), 0.0, abs_tol=1e-12):
    raise SystemExit(f"Manifest behavior_lambda expected 0.0 in ratio mode, got {m.get('behavior_lambda')!r}")
if not math.isclose(float(m.get("behavior_ratio", -1.0)), exp_ratio, rel_tol=1e-6, abs_tol=1e-9):
    raise SystemExit("Manifest behavior_ratio mismatch.")
if not math.isclose(float(m.get("behavior_ratio_momentum", -1.0)), exp_mom, rel_tol=1e-6, abs_tol=1e-9):
    raise SystemExit("Manifest behavior_ratio_momentum mismatch.")
if not math.isclose(float(m.get("behavior_ratio_eps", -1.0)), exp_eps, rel_tol=1e-6, abs_tol=1e-12):
    raise SystemExit("Manifest behavior_ratio_eps mismatch.")
if not math.isclose(float(m.get("behavior_ratio_max_lambda", -1.0)), exp_max_lam, rel_tol=1e-6, abs_tol=1e-9):
    raise SystemExit("Manifest behavior_ratio_max_lambda mismatch.")
if int(m.get("behavior_ratio_updates", 0)) <= 0:
    raise SystemExit("Manifest behavior_ratio_updates must be > 0.")
fin_lam = m.get("final_effective_behavior_lambda")
mean_lam = m.get("mean_effective_behavior_lambda")
if fin_lam is None or not math.isfinite(float(fin_lam)) or float(fin_lam) < 0.0:
    raise SystemExit(f"Invalid final_effective_behavior_lambda: {fin_lam!r}")
if mean_lam is None or not math.isfinite(float(mean_lam)) or float(mean_lam) < 0.0:
    raise SystemExit(f"Invalid mean_effective_behavior_lambda: {mean_lam!r}")

disk_ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
rec_ckpt_sha = str((m.get("checkpoint_sha256s") or {}).get("option_policy_final.pt", "")).lower()
latest_ckpt_sha = str(m.get("latest_checkpoint_sha256", "")).lower()
if disk_ckpt_sha != rec_ckpt_sha or disk_ckpt_sha != latest_ckpt_sha:
    raise SystemExit("On-disk option_policy_final.pt SHA-256 does not match run_manifest.json.")

validate_vjepa_execution_env(
    m.get("execution_env"),
    expected_vjepa_batch_size=exp_vbs,
    expected_vjepa_pooling=exp_pool,
    expected_vjepa_anchor_stride=exp_stride,
    label="VJEPAV2Ratio025",
)
print(
    f"Verified manifest: emb={exp_emb} pool={exp_pool} stride={exp_stride} seed={exp_seed} "
    f"mode={m['behavior_scaling_mode']} rho={m['behavior_ratio']} "
    f"mean_eff_lambda={float(mean_lam):.4f} final_eff_lambda={float(fin_lam):.4f} "
    f"anchor_clips={m['measured_vjepa_anchor_clips']} updates={m['behavior_ratio_updates']} "
    f"ckpt_sha={disk_ckpt_sha[:12]}"
)
PY
}

write_done_marker() {
    local done_tmp
    done_tmp="$(mktemp "${RUN_DIR}/.eval_complete.XXXXXX")"
    "$VENV_PYTHON" -B - "$RUN_DIR" "$done_tmp" "${SLURM_JOB_ID:-local}" "$TASK_ID" "$EMBODIMENT" "$VJEPA_POOLING" "$SEED" <<'PY'
import datetime, hashlib, json, sys
from pathlib import Path

rdir = Path(sys.argv[1]).resolve()
out_path = Path(sys.argv[2])
job_id, task_id, emb, pool, seed_s = sys.argv[3:8]

mpath = rdir / "run_manifest.json"
cpath = rdir / "option_policy_final.pt"
epath = rdir / "behavior_eval.json"
for p in (mpath, cpath, epath):
    if not p.is_file():
        raise SystemExit(f"Cannot write .eval_complete: missing {p}")

c_sha = hashlib.sha256(cpath.read_bytes()).hexdigest()
ev = json.loads(epath.read_text(encoding="utf-8"))
if str(ev.get("checkpoint_sha256", "")).lower() != c_sha:
    raise SystemExit("behavior_eval.json checkpoint_sha256 does not match option_policy_final.pt.")
if str(ev.get("target_name", "")) != emb:
    raise SystemExit(f"behavior_eval.json target_name={ev.get('target_name')!r} != {emb!r}")

doc = {
    "completed_utc": datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"),
    "slurm_job_id": job_id,
    "slurm_array_task_id": int(task_id),
    "embodiment": emb,
    "vjepa_pooling": pool,
    "seed": int(seed_s),
    "manifest_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
    "final_checkpoint_sha256": c_sha,
    "behavior_eval_sha256": hashlib.sha256(epath.read_bytes()).hexdigest(),
}
out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
    mv -f -- "$done_tmp" "$DONE_MARKER"
}

verify_done_marker() {
    "$VENV_PYTHON" -B - "$RUN_DIR" "$DONE_MARKER" "$EMBODIMENT" "$VJEPA_POOLING" "$SEED" <<'PY'
import hashlib, json, sys
from pathlib import Path

rdir = Path(sys.argv[1]).resolve()
marker_path = Path(sys.argv[2])
exp_emb, exp_pool, exp_seed_s = sys.argv[3], sys.argv[4], sys.argv[5]

doc = json.loads(marker_path.read_text(encoding="utf-8"))
if (
    str(doc.get("embodiment", "")) != exp_emb
    or str(doc.get("vjepa_pooling", "")) != exp_pool
    or int(doc.get("seed", -1)) != int(exp_seed_s)
):
    raise SystemExit("DONE_MARKER embodiment/pooling/seed mismatch.")

mpath = rdir / "run_manifest.json"
cpath = rdir / "option_policy_final.pt"
epath = rdir / "behavior_eval.json"
for key, path in (
    ("manifest_sha256", mpath),
    ("final_checkpoint_sha256", cpath),
    ("behavior_eval_sha256", epath),
):
    if not path.is_file():
        raise SystemExit(f"Missing artifact for DONE_MARKER check: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if str(doc.get(key, "")).lower() != actual:
        raise SystemExit(f"DONE_MARKER {key} mismatch.")

ev = json.loads(epath.read_text(encoding="utf-8"))
if str(ev.get("checkpoint_sha256", "")).lower() != str(doc["final_checkpoint_sha256"]).lower():
    raise SystemExit("behavior_eval.json checkpoint_sha256 mismatch.")
if str(ev.get("target_name", "")) != exp_emb:
    raise SystemExit("behavior_eval.json target_name mismatch.")
print(f"Verified DONE_MARKER for {exp_emb} pool={exp_pool} seed={exp_seed_s} (ckpt={doc['final_checkpoint_sha256'][:12]}).")
PY
}

if [[ -f "$DONE_MARKER" ]]; then
    echo "Found ${DONE_MARKER}; re-verifying manifest and marker bindings before exiting."
    if ! verify_manifest || ! verify_done_marker; then
        echo "Completed-run verification FAILED on ${RUN_DIR}. Preserving artifacts; inspect/remove ${RUN_DIR} or relaunch with ATTEMPT_TAG=r2." >&2
        exit 1
    fi
    exit 0
elif [[ -f "${RUN_DIR}/run_manifest.json" && -f "${RUN_DIR}/option_policy_final.pt" ]]; then
    echo "Found existing trained run artifacts in ${RUN_DIR}; auditing manifest before eval recovery."
    if ! verify_manifest; then
        echo "Manifest audit FAILED on existing run_dir (${RUN_DIR}). Preserving artifacts; inspect/remove ${RUN_DIR} or relaunch with ATTEMPT_TAG=r2." >&2
        exit 1
    fi
    echo "Evaluation command: ${FINAL_EVAL_COMMAND}"
    "${EVAL_COMMAND[@]}"
    write_done_marker
    exit 0
elif [[ -e "$RUN_DIR" ]]; then
    echo "Partial/incomplete run_dir already exists without final artifacts: ${RUN_DIR}" >&2
    echo "Preserving partial outputs; inspect/remove ${RUN_DIR} or relaunch with ATTEMPT_TAG=r2." >&2
    exit 1
fi

echo "Final command: ${FINAL_COMMAND}"
echo "Evaluation command: ${FINAL_EVAL_COMMAND}"

TRAIN_START_SEC="$(date +%s)"
"${COMMAND[@]}"
TRAIN_END_SEC="$(date +%s)"
verify_manifest
EVAL_START_SEC="$(date +%s)"
"${EVAL_COMMAND[@]}"
EVAL_END_SEC="$(date +%s)"
write_done_marker
echo "Wall timing summary: train_sec=$((TRAIN_END_SEC - TRAIN_START_SEC)) eval_sec=$((EVAL_END_SEC - EVAL_START_SEC)) total_sec=$((EVAL_END_SEC - TRAIN_START_SEC))"
