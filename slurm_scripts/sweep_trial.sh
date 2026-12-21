#!/bin/bash
# One wandb sweep trial: train on 8 GPUs, generate a sample, validate and log to wandb.
# Not submitted by itself: `wandb agent` runs it inside submit_sweep_agent.sh, with the
# hyperparameters of this trial as arguments, e.g.
#     bash slurm_scripts/sweep_trial.sh pbpb --lr=4e-05 --lr_factor=3.2
# The working directory is the repo root (submit_sweep_agent.sh changes to it).
#
# Everything this trial writes goes to <data folder>/runs/<wandb run id>/:
# checkpoints, histories, the generated sample and the plots.

STAGE=$1
shift
RUN_NAME=${WANDB_RUN_ID:?"WANDB_RUN_ID not set - this script is started by wandb agent"}

OO_WEIGHTS=../data/OO_data/checkpoints/PET_lhcHI_8_local_layer_scale_token_baseline_generator.weights.h5
ARCH=(--local --layer_scale)  # must match the O-O model when fine-tuning

case "$STAGE" in
    oo)
        DATA=../data/OO_data
        TRAIN=(--batch 512 --epoch 520)
        ;;
    pbpb)
        DATA=../data/PbPb_data
        TRAIN=(--resume_from "$OO_WEIGHTS" --lambda_psi 0.1 --batch 32 --epoch 25)
        ;;
    *)
        echo "first argument must be oo or pbpb, got '$STAGE'" >&2
        exit 1
        ;;
esac

OUT="$DATA/runs/$RUN_NAME"
COMMON=("${ARCH[@]}" --folder "$DATA" --run_name "$RUN_NAME")

# Validation sample: NEVTS events in total. --sample takes --nevts per rank.
NEVTS=20000
NRANKS=8

# 1. Training. The sweep's arguments ("$@") come last, so they override the defaults above.
#    --resume: if this trial is restarted it continues from its own saved state.
srun -n $NRANKS --gpu-bind=none python -u -m hi_omnilearn.train \
    "${COMMON[@]}" "${TRAIN[@]}" --resume --wandb "$@" || exit 1

# 2. Generation, split over all GPUs (each rank generates NEVTS / NRANKS events).
srun -n $NRANKS --gpu-bind=none python -u -m hi_omnilearn.evaluate \
    "${COMMON[@]}" --plot_folder "$OUT/plots" \
    --sample --nevts $((NEVTS / NRANKS)) || exit 1

# 3. Plots, extended metrics and classifier test on one rank (they need the whole truth sample),
#    logged to the same wandb run.
srun -n 1 python -u -m hi_omnilearn.evaluate \
    "${COMMON[@]}" --plot_folder "$OUT/plots" \
    --plot --ext_metrics --classifier --n_boot 5 --nevts $NEVTS --wandb || exit 1
