#!/bin/bash -l
#SBATCH --job-name=aqr-encoder-init
#SBATCH --account=perun26012560
#SBATCH --partition=gpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate futr3d-h200-test
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

variant=${1:?Use drop or no-drop}
train_info=$(realpath -e "${2:?Pass the verified corrected training pickle}")
epochs=${3:-12}
samples_per_gpu=${4:-4}
mode=${5:-full}
resume_args=()
review=False
case "$mode" in
  full) ;;
  review) review=True ;;
  resume)
    resume_checkpoint=$(realpath -e "${6:?Pass the review checkpoint}")
    if [[ ! -s "$resume_checkpoint" ]]; then
      printf 'Resume checkpoint missing or empty: %s\n' "$resume_checkpoint" >&2
      exit 1
    fi
    resume_args=(--resume-from "$resume_checkpoint")
    ;;
  *) printf 'Use full, review, or resume\n' >&2; exit 2 ;;
esac
prefix=plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_aqr_encoder_init
case "$variant" in
  drop) config="${prefix}.py" ;;
  no-drop) config="${prefix}_no_drop.py" ;;
  *) printf 'Unknown training variant: %s\n' "$variant" >&2; exit 2 ;;
esac

checkpoint=work_dirs/lidar_0075_cam_vov_900q/lidar_0075_cam_vov_900q.pth
for file in "$train_info" "$checkpoint"; do
  if [[ ! -s "$file" ]]; then
    printf 'Missing or empty: %s\n' "$file" >&2
    exit 1
  fi
done

run_dir="work_dirs/${SLURM_JOB_NAME}_b$((8 * samples_per_gpu))_${epochs}e_seed0_${SLURM_JOB_ID}"
mkdir -p work_dirs
mkdir "$run_dir"
printf 'Run directory: %s\n' "$run_dir"
if [[ "$mode" == resume ]]; then
  printf 'Resuming from: %s\n' "$resume_checkpoint"
  sha256sum "$resume_checkpoint" > "$run_dir/resume.sha256"
fi
sha256sum "$checkpoint" "$train_info" > "$run_dir/inputs.sha256"

srun python -u -m torch.distributed.run --standalone --nproc-per-node=8 \
  tools/train.py "$config" --launcher pytorch --seed 0 --work-dir "$run_dir" \
  "${resume_args[@]}" \
  --cfg-options "sensor_encoder_checkpoint=$checkpoint" \
    "data.train.ann_file=$train_info" "runner.max_epochs=$epochs" \
    "review_after_epoch_one=$review" \
    "data.samples_per_gpu=$samples_per_gpu" data.workers_per_gpu=1 \
    log_config.interval=50
