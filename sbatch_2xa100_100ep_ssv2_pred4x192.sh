#!/bin/bash
#SBATCH --job-name=vjepa2-ssv2-100ep-pred4x192
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # app.main spawns one process per GPU itself
#SBATCH --partition=a100_short,a100_long,radiology   # whichever starts first
#SBATCH --gres=gpu:a100:2            # 2x A100 -> global batch 2 x 64 = 128
#SBATCH --cpus-per-task=20           # 8 dataloader workers per GPU + main procs
#SBATCH --mem=120G
#SBATCH --time=20:00:00              # 100 epochs x 1,319 steps = 131,900 steps; resume with RUN_ID if it hits the limit
#SBATCH --output=/gpfs/scratch/sd6701/vjepa2_runs/logs/%x_%j.log
#SBATCH --error=/gpfs/scratch/sd6701/vjepa2_runs/logs/%x_%j.err
#SBATCH --requeue                    # a requeue keeps the job id -> same RUN_ID -> resumes from latest.pt
#SBATCH --open-mode=append
#
# Submit (logs dir must exist first; SLURM does not create it):
#   mkdir -p /gpfs/scratch/sd6701/vjepa2_runs/logs
#   sbatch sbatch_2xa100_100ep_ssv2_pred4x192.sh
# Resume a run after the time limit (same checkpoints / wandb run):
#   sbatch --export=ALL,RUN_ID=<id from the log> sbatch_2xa100_100ep_ssv2_pred4x192.sh
#   (keep 2 GPUs when resuming so steps/epoch and the LR schedule stay the same)
# Other configs:
#   sbatch --export=ALL,CONFIG=configs/train/vits16/<file>.yaml sbatch_2xa100_100ep_ssv2_pred4x192.sh

set -uo pipefail

REPO=/gpfs/scratch/sd6701/personal/salt/vjepa2
ENV=/gpfs/scratch/sd6701/conda-envs/vjepa2-312
CONFIG="${CONFIG:-configs/train/vits16/pretrain-256px-16f-100ep-ssv2-pred4x192.yaml}"
# Default id is tied to the SLURM job id, so it is stable across requeues.
RUN_ID="${RUN_ID:-$(basename "$CONFIG" .yaml)_${SLURM_JOB_ID}}"

# conda's shell hook trips over `set -u`
set +u
source ~/.bashrc
conda activate "$ENV" || { echo "conda activate $ENV failed" >&2; exit 1; }
set -u
set -e

cd "$REPO"
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation; no act-ckpt
export WANDB_MODE="${WANDB_MODE:-online}"   # use WANDB_MODE=offline if compute nodes have no internet

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEVICES=$(seq -s ' ' -f 'cuda:%g' 0 $((NGPU - 1)))

echo "=== job $SLURM_JOB_ID on $(hostname) | run_id=$RUN_ID | config=$CONFIG ==="
echo "python: $(which python) | gpus: $NGPU -> $DEVICES"
nvidia-smi
echo "=== starting $(date) ==="

# shellcheck disable=SC2086
python -m app.main \
  --fname "$CONFIG" \
  --run_id "$RUN_ID" \
  --devices $DEVICES

echo "=== finished $(date) ==="
