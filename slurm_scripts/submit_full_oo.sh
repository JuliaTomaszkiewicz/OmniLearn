#!/bin/bash
#SBATCH --job-name=oo_pid_full
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=20:00:00
#SBATCH --output=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_oo_full_%j.out
#SBATCH --error=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_oo_full_%j.err

# Stage 1: train on O-O.
# Submit from the slurm_scripts folder:  cd slurm_scripts && sbatch submit_full_oo.sh

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

srun -n 8 --gpu-bind=none python -u -m hi_omnilearn.train \
    --local \
    --layer_scale \
    --folder ../data/OO_data \
    --batch 512 \
    --epoch 520
