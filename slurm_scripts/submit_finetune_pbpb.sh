#!/bin/bash
#SBATCH --job-name=pbpb_pid_finetune
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=20:00:00
#SBATCH --output=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_pbpb_finetune_%j.out
#SBATCH --error=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_pbpb_finetune_%j.err

# Stage 2: fine-tune the O-O model on Pb-Pb.
# Submit from the slurm_scripts folder:  cd slurm_scripts && sbatch submit_finetune_pbpb.sh
#
# First job: starts from the O-O weights (--resume_from).
# If it hits the time limit, just sbatch this same script again: --resume picks up
# the saved state (weights, optimizers, epoch) from ../data/PbPb_data/checkpoints/*_state.
# Keep --epoch, the architecture flags and the number of GPUs (8) unchanged between jobs.
#
# wandb (--wandb): losses (incl. loss_psi and diff = loss without the psi term) and learning
# rates per epoch, project $WANDB_PROJECT (default hi-omnilearn). A resubmitted job continues
# the same wandb run; submit_eval_pbpb.sh adds the plots to it. Needs once:
#   module load tensorflow && pip install --user wandb && wandb login

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

OO_WEIGHTS=../data/OO_data/checkpoints/PET_lhcHI_8_local_layer_scale_token_baseline_generator.weights.h5
PBPB_DIR=../data/PbPb_data

if [ ! -f "$PBPB_DIR/lhcHI/train_lhcHI.h5" ]; then
    echo "No Pb-Pb training data in $PBPB_DIR/lhcHI - run prep_pbpb.sh first." >&2
    exit 1
fi
mkdir -p "$PBPB_DIR/checkpoints" "$PBPB_DIR/histories"

srun -n 8 --gpu-bind=none python -u -m hi_omnilearn.train \
    --local \
    --layer_scale \
    --folder "$PBPB_DIR" \
    --resume_from "$OO_WEIGHTS" \
    --resume \
    --lambda_psi 0.1 \
    --batch 32 \
    --epoch 25 \
    --lr 3e-5 \
    --wandb
