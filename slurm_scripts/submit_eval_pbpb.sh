#!/bin/bash
#SBATCH --job-name=pbpb_pid_eval
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=05:00:00
#SBATCH --output=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_pbpb_eval_%j.out
#SBATCH --error=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_pbpb_eval_%j.err

# Generation + plots for the fine-tuned Pb-Pb model.
# Submit from the slurm_scripts folder:  cd slurm_scripts && sbatch submit_eval_pbpb.sh
# Uses the best checkpoint from fine-tuning:
#   ../data/PbPb_data/checkpoints/PET_lhcHI_8_local_layer_scale_token_baseline_generator.weights.h5
# Generated events are written to ../data/PbPb_data/lhcHI/PET_lhcHI_8_local_layer_scale_token_baseline_generator.h5
# (paths relative to the repo root)
# Step 2 logs the plots (as PNG) to the wandb run of the fine-tuning (--wandb); the run id
# is read from ../data/PbPb_data/checkpoints/*_wandb_id.txt, written by submit_finetune_pbpb.sh.
# Step 2 also computes and logs FPD/KPD, W1 and PID fractions (--ext_metrics); add --classifier
# for the classifier AUC.
# Each generated event is conditioned on one event of val_lhcHI.h5 (~40 000 events, split over
# the GPUs), so at most ~40 000 events can be generated; a larger NEVTS is silently capped.
# Generation is slow: ~155 s per 1/60 of a GPU's events at ~83 events per part (A100-40GB),
# i.e. ~1.9 s per event per GPU. Step 1: 8 GPUs x 5000 events = 60 x 155 s ~ 2.6 h.
# Step 2 (plots + metrics on 40 000 events, one GPU): roughly 15-45 min. 5 h limit leaves a margin.

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

PBPB_DIR=../data/PbPb_data

# Krok 1: Generacja 40 000 zdarzeń Pb-Pb z dostrojonego modelu
NEVTS=40000
NRANKS=8
srun -n $NRANKS --gpu-bind=none python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$PBPB_DIR" \
    --plot_folder "$PBPB_DIR/plots" \
    --sample --nevts $((NEVTS / NRANKS))

# Krok 2: Wykresy (prawda vs. generacja) + metryki; one process (required by --ext_metrics)
srun -n 1 -N 1 python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$PBPB_DIR" \
    --plot_folder "$PBPB_DIR/plots" \
    --ext_metrics --plots all --nevts $NEVTS \
    --wandb
