#!/bin/bash
#SBATCH --job-name=pbpb_pid_eval
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm_pbpb_eval_%j.out
#SBATCH --error=slurm_pbpb_eval_%j.err

# Generation + plots for the fine-tuned Pb-Pb model.
# Submit from the slurm_scripts folder:  cd slurm_scripts && sbatch submit_eval_pbpb.sh
# Uses the best checkpoint from fine-tuning:
#   ../data/PbPb_data/checkpoints/PET_lhcHI_8_local_layer_scale_token_baseline_generator.weights.h5
# Generated events are written to ../data/PbPb_data/lhcHI/PET_lhcHI_8_local_layer_scale_token_baseline_generator.h5
# (paths relative to the repo root)
# Step 2 logs the plots (as PNG) to the wandb run of the fine-tuning (--wandb); the run id
# is read from ../data/PbPb_data/checkpoints/*_wandb_id.txt, written by submit_finetune_pbpb.sh.
# Add --ext_metrics (and --classifier) to step 2 to also log FPD/KPD, W1 and classifier AUC.

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

PBPB_DIR=../data/PbPb_data

# Krok 1: Generacja 20 000 zdarzeń Pb-Pb z dostrojonego modelu
srun -n 1 python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$PBPB_DIR" \
    --plot_folder "$PBPB_DIR/plots" \
    --sample --nevts 20000

# Krok 2: Wykresy (prawda vs. generacja)
srun -n 1 python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$PBPB_DIR" \
    --plot_folder "$PBPB_DIR/plots" \
    --plot --nevts 20000 \
    --wandb
