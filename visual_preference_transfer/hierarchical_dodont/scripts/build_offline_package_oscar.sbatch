#!/usr/bin/env bash
#SBATCH --job-name=hdodont-build-offline-pkg
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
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

# 4. Task, condition, and seed mapping
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONDITION="${CONDITION:-offline_knowledge_package_build}"
SEED="${SEED:-17}"

# 5. Shared offline training hyperparameters
SOURCE_DIR="${SOURCE_DIR:-${PROJECT_ROOT}/dodont-quadruped/.work/source}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${PKG_DIR}/artifacts/oscar_locked}"
PACKAGE_PATH="${PACKAGE_PATH:-${ARTIFACT_DIR}/knowledge_package.pt}"
SHA_FILE="${SHA_FILE:-${ARTIFACT_DIR}/knowledge_package.sha256}"
HUMAN_PREFS_JSONL="${HUMAN_PREFS_JSONL:-}"
HUMAN_AUDIT_JSONL="${HUMAN_AUDIT_JSONL:-}"
MANIFOLD_EPOCHS="${MANIFOLD_EPOCHS:-60}"
EXPERT_EPOCHS="${EXPERT_EPOCHS:-100}"
ROUTER_EPOCHS="${ROUTER_EPOCHS:-80}"
MIN_VAL_PAIRS="${MIN_VAL_PAIRS:-16}"
MIN_VAL_ACC="${MIN_VAL_ACC:-0.70}"
MAX_VAL_ECE="${MAX_VAL_ECE:-0.15}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

# 7. Logging metadata
LOG_GROUP="${LOG_GROUP:-HierarchicalDoDont-offline-build}"
RUN_NAME="${RUN_NAME:-${CONDITION}__seed${SEED}__m${MANIFOLD_EPOCHS}_e${EXPERT_EPOCHS}_r${ROUTER_EPOCHS}}"

# 8. Command construction
COMMAND=(
    "$VENV_PYTHON" -B -u "${PKG_DIR}/offline_train.py"
    --source_dir "$SOURCE_DIR"
    --output "$PACKAGE_PATH"
    --manifold_epochs "$MANIFOLD_EPOCHS"
    --expert_epochs "$EXPERT_EPOCHS"
    --router_epochs "$ROUTER_EPOCHS"
    --min_val_pairs "$MIN_VAL_PAIRS"
    --min_val_acc "$MIN_VAL_ACC"
    --max_val_ece "$MAX_VAL_ECE"
    --seed "$SEED"
    --device "$DEVICE"
    --threads "$THREADS"
)
if [[ -n "$HUMAN_PREFS_JSONL" ]]; then
    COMMAND+=(--human_preferences_jsonl "$HUMAN_PREFS_JSONL")
fi
if [[ -n "$HUMAN_AUDIT_JSONL" ]]; then
    COMMAND+=(--human_audit_preferences_jsonl "$HUMAN_AUDIT_JSONL")
fi

printf -v FINAL_COMMAND "%q " "${COMMAND[@]}"

# 9. DRY_RUN output
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Condition: ${CONDITION}"
    echo "Seed: ${SEED}"
    echo "Task id: ${TASK_ID:-none}"
    echo "Log group: ${LOG_GROUP}"
    echo "Run name: ${RUN_NAME}"
    echo "Package path: ${PACKAGE_PATH}"
    echo "Digest pin file: ${SHA_FILE}"
    echo "Final command: ${FINAL_COMMAND}"
    exit 0
fi

# 10. Final execution
mkdir -p "$LOG_DIR" "$ARTIFACT_DIR" "${PROJECT_ROOT}/.tmp" "${PROJECT_ROOT}/.mpl"
cd "$PROJECT_ROOT"
unset LD_LIBRARY_PATH || true
unset VIRTUAL_ENV || true

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
export TMPDIR="${PROJECT_ROOT}/.tmp"
export MPLBACKEND="Agg"
export MPLCONFIGDIR="${PROJECT_ROOT}/.mpl"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONUNBUFFERED="1"
export TF_CPP_MIN_LOG_LEVEL="3"
export OPENBLAS_NUM_THREADS="1"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-none} | Run: ${RUN_NAME}"
echo "Final command: ${FINAL_COMMAND}"
"${COMMAND[@]}"

sha256sum "$PACKAGE_PATH" | awk '{print $1}' > "${SHA_FILE}.tmp"
mv -f "${SHA_FILE}.tmp" "$SHA_FILE"
echo "Locked package SHA-256 written to ${SHA_FILE}: $(cat "$SHA_FILE")"
