#!/bin/bash
# Create a wandb sweep and submit its trials as Slurm jobs (run this on a login node).
#
#   bash launch_sweep.sh pbpb 20        # new Pb-Pb fine-tuning sweep, 20 trials
#   bash launch_sweep.sh oo 10 2        # new O-O sweep, 10 trials, at most 2 running at once
#   bash launch_sweep.sh <entity>/<project>/<sweep id> 5   # 5 more trials for an existing sweep
#
# Arguments: <pbpb | oo | sweep path>  <number of trials>  [max. trials at the same time, default 4]
#
# Every trial is one submit_sweep_agent.sh job (2 nodes, 8 GPUs). To keep at most
# MAX_PARALLEL trials running, trial i only starts after trial i - MAX_PARALLEL has
# ended (finished, failed or timed out). Fewer parallel trials let the Bayesian search
# learn from more finished trials before choosing the next hyperparameters.
#
# Project: $WANDB_PROJECT, default hi-omnilearn. Entity: $WANDB_ENTITY, default your
# wandb default entity. Needs `wandb login` once (on Perlmutter: module load tensorflow;
# pip install --user wandb; wandb login).

TARGET=${1:?"usage: bash launch_sweep.sh <pbpb|oo|sweep path> <n trials> [max parallel]"}
N_TRIALS=${2:?"usage: bash launch_sweep.sh <pbpb|oo|sweep path> <n trials> [max parallel]"}
MAX_PARALLEL=${3:-4}

if ! [[ "$N_TRIALS" =~ ^[1-9][0-9]*$ && "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "number of trials and max parallel must be positive integers" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

if ! command -v wandb >/dev/null 2>&1; then
    module load tensorflow 2>/dev/null
fi
if ! command -v wandb >/dev/null 2>&1; then
    echo "wandb not found: module load tensorflow && pip install --user wandb && wandb login" >&2
    exit 1
fi

export WANDB_PROJECT=${WANDB_PROJECT:-hi-omnilearn}

case "$TARGET" in
    pbpb) CONFIG=slurm_scripts/sweeps/pbpb_finetune.yaml ;;
    oo)   CONFIG=slurm_scripts/sweeps/oo_train.yaml ;;
    *)    CONFIG="" ; SWEEP_PATH="$TARGET" ;;
esac

if [ -n "$CONFIG" ]; then
    # wandb sweep must run from the repo root: the config's program path is relative to it
    cd "$REPO_DIR" || exit 1
    OUTPUT=$(wandb sweep --project "$WANDB_PROJECT" ${WANDB_ENTITY:+--entity "$WANDB_ENTITY"} "$CONFIG" 2>&1)
    STATUS=$?
    echo "$OUTPUT"
    # last word of "wandb: Run sweep agent with: wandb agent <entity>/<project>/<id>", colours removed
    SWEEP_PATH=$(echo "$OUTPUT" | sed 's/\x1b\[[0-9;]*m//g' | grep "Run sweep agent with" | awk '{print $NF}')
    if [ $STATUS -ne 0 ] || [ -z "$SWEEP_PATH" ]; then
        echo "Could not create the sweep (see the output above)." >&2
        exit 1
    fi
fi

# sbatch from slurm_scripts/: submit_sweep_agent.sh finds the repo from there, logs land there
cd "$SCRIPT_DIR" || exit 1
JOBS=()
for ((i = 0; i < N_TRIALS; i++)); do
    DEP=()
    if (( i >= MAX_PARALLEL )); then
        DEP=(--dependency="afterany:${JOBS[i - MAX_PARALLEL]}")
    fi
    JOB=$(sbatch --parsable "${DEP[@]}" submit_sweep_agent.sh "$SWEEP_PATH") || {
        echo "sbatch failed after ${#JOBS[@]} jobs" >&2
        break
    }
    JOBS+=("${JOB%%;*}")
done

echo
echo "Sweep:  $SWEEP_PATH"
echo "Jobs:   ${JOBS[*]}  (${#JOBS[@]} trials, at most $MAX_PARALLEL at a time)"
echo "Cancel the remaining trials:  scancel ${JOBS[*]}"
echo "More trials later:            bash launch_sweep.sh $SWEEP_PATH <n trials>"
