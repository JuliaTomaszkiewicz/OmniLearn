#!/bin/bash
#SBATCH --job-name=hi_sweep
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=20:00:00
#SBATCH --output=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_sweep_%j.out
#SBATCH --error=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_sweep_%j.err

# Runs ONE trial of a wandb sweep (training + generation + validation).
#
# Usually submitted by launch_sweep.sh, which creates the sweep and submits N of these:
#         cd slurm_scripts && bash launch_sweep.sh pbpb 20
#
# By hand:
# Once:   module load tensorflow && pip install --user wandb && wandb login
# Create the sweep (from the repo root):
#         wandb sweep --project hi-omnilearn slurm_scripts/sweeps/pbpb_finetune.yaml
#   -> prints a sweep id like  <entity>/hi-omnilearn/abc123
# Then, from the slurm_scripts folder, submit one job per trial:
#         cd slurm_scripts && sbatch submit_sweep_agent.sh <entity>/hi-omnilearn/abc123
#   (several jobs may run at the same time; each one asks wandb for new hyperparameters)
#
# Every trial uses 2 nodes x 4 GPUs = 8 ranks: keep it that way within one sweep, the
# effective batch size and the learning rate depend on the number of GPUs.

SWEEP_ID=${1:?"usage: sbatch submit_sweep_agent.sh <entity>/<project>/<sweep id>"}

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

# The agent starts sweep_trial.sh (see the sweep's command), which calls srun itself.
wandb agent --count 1 "$SWEEP_ID"
