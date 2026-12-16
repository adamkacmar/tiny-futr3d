#!/bin/bash -l
#SBATCH --job-name=aqr-inspect
#SBATCH --account=perun26012560
#SBATCH --partition=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate futr3d-h200-test
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

checkpoint=${1:?Pass an AQR checkpoint}
shift
out="work_dirs/aqr_inspect_${SLURM_JOB_ID}"
printf 'Inspection output: %s\n' "$out"
srun python -u tools/inspect_aqr_routes.py \
  plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_aqr.py "$checkpoint" \
  --out "$out" "$@"
