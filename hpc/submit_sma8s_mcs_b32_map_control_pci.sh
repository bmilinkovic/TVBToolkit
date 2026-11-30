#!/usr/bin/env bash
#SBATCH --job-name=tvb-mcs32-map-pci
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=14-00:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
set -euo pipefail
source "${TVB_REPO:-/home/bmilinkovic/TVBToolkit}/hpc/slurm_env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${SMA8S_MCS_B32_MAP_BANK:?Set SMA8S_MCS_B32_MAP_BANK to the completed bank}"
: "${SMA8S_MCS_B32_MAP_PCI:?Set SMA8S_MCS_B32_MAP_PCI to a new analysis directory}"
: "${SMA8S_MCS_B32_COMBINED:?Set SMA8S_MCS_B32_COMBINED to the completed b=32 combined hybrid directory}"
: "${SMA8S_OLD_MAP_PCI:?Set SMA8S_OLD_MAP_PCI to the completed b=35/40 map-control hybrid directory}"
args=(
  --bank "${SMA8S_MCS_B32_MAP_BANK}"
  --output "${SMA8S_MCS_B32_MAP_PCI}"
  --reference-summary "${SMA8S_MCS_B32_COMBINED}/subject_summary.csv"
  --reference-trials "${SMA8S_MCS_B32_COMBINED}/trial_scores.csv"
  --uws-control-summary "${SMA8S_OLD_MAP_PCI}/subject_summary.csv"
  --workers "${SLURM_CPUS_PER_TASK}"
)
if [[ "${SMA8S_MCS_B32_MAP_DELETE_RECORDINGS:-0}" == 1 ]]; then
  args+=(--delete-recordings-after-analysis)
fi
python experiments/sma8s_mcs_b32_map_control/analyze.py "${args[@]}"
