"""Where a training run keeps its outputs.

Without --run_name: checkpoints/, histories/ and generated samples (lhcHI/) sit
directly in --folder, as before. With --run_name NAME they go to
--folder/runs/NAME/, so runs with different hyperparameters (e.g. a wandb
sweep) do not overwrite each other's checkpoints or resume from each other's
state. The training and validation data are always read from --folder/lhcHI/.

Provenance: thesis team.
"""
import os


def add_run_name_argument(parser):
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="Keep checkpoints, histories and generated samples in FOLDER/runs/RUN_NAME "
        "instead of FOLDER (one folder per run, e.g. per sweep trial)",
    )


def output_dir(flags):
    """Base folder for this run's checkpoints/, histories/ and lhcHI/ samples."""
    name = getattr(flags, "run_name", "")
    if not name:
        return flags.folder
    if os.sep in name or name in (".", ".."):
        raise ValueError(f"--run_name must be a plain folder name, got {name!r}")
    return os.path.join(flags.folder, "runs", name)
