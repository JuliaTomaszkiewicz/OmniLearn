#!/bin/bash
#SBATCH --job-name=oo_pid_eval
#SBATCH --account=alice
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_oo_eval_%j.out
#SBATCH --error=/global/cfs/cdirs/alice/jtomaszk/OmniLearn/logs/slurm_oo_eval_%j.err

# Generation + plots for the O-O model.
# Submit from the slurm_scripts folder:  cd slurm_scripts && sbatch submit_eval_oo.sh

# Slurm runs a copy of this script, so locate the repo from the submit dir (slurm_scripts/..).
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

module load tensorflow

OO_DIR=../data/OO_data

# Krok 1: Generacja 20 000 zdarzeń z wytrenowanego modelu (~5 minut na 1x A100)
srun -n 1 python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$OO_DIR" \
    --plot_folder "$OO_DIR/plots" \
    --sample --nevts 20000

# Krok 2: Wygenerowanie wszystkich 66 wykresów PDF
srun -n 1 python -u -m hi_omnilearn.evaluate \
    --local --layer_scale \
    --folder "$OO_DIR" \
    --plot_folder "$OO_DIR/plots" \
    --plots all --nevts 20000
