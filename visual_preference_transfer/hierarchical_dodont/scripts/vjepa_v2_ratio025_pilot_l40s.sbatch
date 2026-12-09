#!/usr/bin/env bash
#SBATCH --job-name=vjepa-v2-ratio025-pilot-l40s
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --array=0-1%2
#SBATCH --output=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.out
#SBATCH --error=/oscar/scratch/ezhan153/metra-quadruped-1952a/logs/%x_%A_%a.err

set -euo pipefail

# Resolve the shared launcher from PKG_DIR / PROJECT_ROOT rather than BASH_SOURCE[0],
# because Slurm executes a spooled copy of this batch script outside scripts/.
PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
SHARED_LAUNCHER="${SHARED_LAUNCHER:-${PKG_DIR}/scripts/vjepa_v2_ratio025_norm2m_12runs_l40s.sbatch}"

if [[ ! -f "$SHARED_LAUNCHER" ]]; then
    echo "Missing shared V-JEPA launcher: ${SHARED_LAUNCHER}" >&2
    exit 1
fi

PILOT=1
export PILOT
exec bash "$SHARED_LAUNCHER"
