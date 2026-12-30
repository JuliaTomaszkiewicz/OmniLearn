"""Generate heavy-ion events with a trained PET_lhcHI (--sample) and validate
them against the truth sample (--metrics, --classifier, --plots).

Provenance: written by R. Sadek (baseline commit ff911ea, scripts/evaluate_lhcHI.py).
Our changes since ff911ea: per-rank sample files merged by rank 0, sampling also
saves the particle mask and raw pre-argmax PID/charge outputs, validation moved
to hi_omnilearn.validation (metrics/classifier -> JSON + valctx.npz / *_clf_runs.npz),
plotting via hi_omnilearn.validation.plots (--plots), --run_name output
folders, wandb logging of metrics and plots (--wandb).

Run:  python -m hi_omnilearn.evaluate --folder ... --sample --plots all [flags]   (or: hi-evaluate ...)
"""
import json
import os
import h5py as h5
import numpy as np
import tensorflow as tf
import horovod.tensorflow.keras as hvd
import argparse
import logging

from ._upstream.utils import setup_gpus, get_model_name
from .data.loader import lhcHIDataLoader
from .model.pet_hi import PET_lhcHI
from .paths import add_run_name_argument, output_dir
from . import tracking

hvd.init()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PLOT_GROUPS = ("1d", "2d", "corr", "debug", "losses", "summary", "clf")

base_vars = 4
add_vars = 2


def parse_arguments():
    parser = argparse.ArgumentParser(description="Process elec data.")
    parser.add_argument("--dataset", type=str, default="lhcHI", help="Dataset to use")
    parser.add_argument(
        "--folder",
        default="/pscratch/sd/v/vmikuni/PET/",
        help="Folder containing input files",
    )
    parser.add_argument(
        "--mode",
        default="generator",
        help="Loss type to train the model: [all/classifier/generator]",
    )
    parser.add_argument("--fine_tune", action="store_true", help="Fine tune a model")
    parser.add_argument("--local", action="store_true", help="Use local embedding")
    parser.add_argument(
        "--num_layers", type=int, default=8, help="Number of transformer layers"
    )
    parser.add_argument(
        "--nevts", type=int, default=-1, help="Number of events to load"
    )
    parser.add_argument(
        "--drop_probability",
        type=float,
        default=0.0,
        help="Stochastic Depth drop probability",
    )
    parser.add_argument(
        "--simple", action="store_true", help="Use simplified head model"
    )
    parser.add_argument(
        "--talking_head", action="store_true", help="Use talking head attention"
    )
    parser.add_argument(
        "--layer_scale",
        action="store_true",
        help="Use layer scale in the residual connections",
    )
    parser.add_argument(
        "--sample", action="store_true", help="Sample from trained model"
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        default=[],
        choices=("all",) + PLOT_GROUPS,
        help="Plot groups to generate via validation/plots.py: all, or any of "
        + ", ".join(PLOT_GROUPS),
    )
    parser.add_argument(
        "--metrics",
        "--ext_metrics",
        dest="metrics",
        action="store_true",
        help="Compute numerical validation metrics (metrics_lhcHI.py -> JSON + valctx.npz)",
    )
    parser.add_argument(
        "--classifier", action="store_true",
        help="Classifier test (LLF/HLF, AUC, ROC, weights) incl. truth-vs-truth baseline",
    )
    parser.add_argument("--n_boot", type=int, default=20, help="Bootstrap replicas (extended metrics)")
    parser.add_argument(
        "--cent_var", default="mult",
        help="Centrality variable: event feature (e.g. b) or derived observable (mult)",
    )
    parser.add_argument(
        "--cent_low_is_central", action="store_true",
        help="Small value of --cent_var = central (e.g. impact parameter b)",
    )
    parser.add_argument(
        "--ext_paired", action="store_true",
        help="Truth A = first N events (generation conditioned per event); default: random A/B split",
    )
    parser.add_argument("--fpd_backend", default="local", choices=["jetnet", "local"])
    parser.add_argument("--clf_seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--clf_epochs", type=int, default=50)
    parser.add_argument(
        "--pt_min", type=float, default=1.0, help="pT cut for boundary leakage checks"
    )
    parser.add_argument(
        "--eta_max", type=float, default=0.9, help="|eta| cut for boundary leakage checks"
    )
    parser.add_argument(
        "--min_particles",
        type=int,
        default=2,
        help="Min multiplicity cut for boundary leakage checks",
    )
    parser.add_argument(
        "--plot_folder", default="../plots", help="Folder to save the outputs"
    )
    add_run_name_argument(parser)
    tracking.add_wandb_arguments(parser)
    flags = parser.parse_args()
    if not (flags.sample or flags.metrics or flags.classifier or flags.plots):
        parser.error(
            "Nothing to do: give at least one of --sample, --metrics, --classifier, --plots"
        )
    return flags


def expand_plot_groups(plots_arg):
    if not plots_arg:
        return []
    if "all" in plots_arg:
        return list(PLOT_GROUPS)
    seen = []
    for g in plots_arg:
        if g not in seen:
            seen.append(g)
    return seen


def get_data_info(flags):
    test = lhcHIDataLoader(
        os.path.join(flags.folder, "lhcHI", "val_lhcHI.h5"),
        rank=hvd.rank(),
        size=hvd.size(),
    )
    return test


def load_data_and_model(flags):

    test = get_data_info(flags)
    model = PET_lhcHI(
        num_feat=test.num_feat,
        num_jet=test.num_jet,
        num_classes=test.num_classes,
        num_part=test.num_part,
        local=flags.local,
        num_layers=flags.num_layers,
        drop_probability=flags.drop_probability,
        simple=flags.simple,
        layer_scale=flags.layer_scale,
        talking_head=flags.talking_head,
        mode=flags.mode,
        fine_tune=False,
        model_name=None,
        norm=test.norm,
    )

    # print(model.summary())

    model_name = os.path.join(
        output_dir(flags), "checkpoints", get_model_name(flags, flags.fine_tune)
    )
    model.load_weights(model_name, skip_mismatch=True)
    return test, model


def sample_data(test, model, flags, sample_name):
    """Sample events from the model and save physical arrays, mask, and raw
    pre-argmax PID/charge outputs to HDF5."""
    nevts = flags.nevts if flags.nevts > 0 else len(test.y)
    y = test.y[:nevts]
    # ~350 events per split keeps GPU memory safe for both 20k and 50k+ samples
    nsplit = max(1, min(len(y), int(np.ceil(len(y) / 350))))

    p_norm, j_norm = model.generate(
        y, jets=None, nsplit=nsplit, use_tqdm=hvd.rank() == 0
    )

    # Active particle slots come from model.generate() masking padded slots to exact 0
    mask = np.any(p_norm != 0, axis=-1)

    raw_idx = (
        ([test.charge_idx] if test.charge_idx is not None else [])
        + list(test.pid_idx)
    )
    raw_names = [test.part_names[i] for i in raw_idx]
    raw_pid = None
    if raw_idx:
        p_raw = test.revert_preprocess(p_norm, mask, discretize=False)
        raw_pid = p_raw[:, :, raw_idx].astype(np.float32)

    p = test.revert_preprocess(p_norm, mask, discretize=True).astype(np.float32)
    j = test.revert_preprocess_jet(j_norm).astype(np.float32)

    if hvd.rank() == 0:
        logger.info("Finished generating. Saving rank files and merging...")

    out_rank = sample_name.replace(".h5", f".rank{hvd.rank():04d}.h5")
    with h5.File(out_rank, "w") as h5f:
        h5f.create_dataset("data", data=p, compression="gzip", chunks=True)
        h5f.create_dataset("jet", data=j, compression="gzip", chunks=True)
        h5f.create_dataset("mask", data=mask.astype(np.bool_), compression="gzip", chunks=True)
        if raw_pid is not None:
            h5f.create_dataset("raw_pid", data=raw_pid, compression="gzip", chunks=True)

    hvd.allreduce(tf.constant(0.0), name="barrier")

    if hvd.rank() == 0:
        rank_files = [
            sample_name.replace(".h5", f".rank{r:04d}.h5") for r in range(hvd.size())
        ]
        parts_list, jets_list, mask_list, raw_list = [], [], [], []
        for rf in rank_files:
            with h5.File(rf, "r") as h:
                parts_list.append(h["data"][:])
                jets_list.append(h["jet"][:])
                mask_list.append(h["mask"][:])
                if "raw_pid" in h:
                    raw_list.append(h["raw_pid"][:])

        with h5.File(sample_name, "w") as h5f:
            h5f.create_dataset("data", data=np.concatenate(parts_list, axis=0), compression="gzip", chunks=True)
            h5f.create_dataset("jet", data=np.concatenate(jets_list, axis=0), compression="gzip", chunks=True)
            h5f.create_dataset("mask", data=np.concatenate(mask_list, axis=0), compression="gzip", chunks=True)
            if raw_list:
                h5f.create_dataset("raw_pid", data=np.concatenate(raw_list, axis=0), compression="gzip", chunks=True)
                h5f.attrs["raw_pid_names"] = raw_names
            h5f.attrs["part_names"] = test.part_names
            h5f.attrs["jet_names"] = test.jet_names

        for rf in rank_files:
            if os.path.exists(rf):
                os.remove(rf)

        logger.info(
            "Saved merged sample to %s: data=%s, jet=%s%s",
            sample_name,
            np.concatenate(parts_list, axis=0).shape if len(parts_list) == 1 else (sum(x.shape[0] for x in parts_list),) + parts_list[0].shape[1:],
            (sum(x.shape[0] for x in jets_list),) + jets_list[0].shape[1:],
            f", raw_pid=({sum(x.shape[0] for x in raw_list)}, {raw_list[0].shape[1]}, {raw_list[0].shape[2]})"
            if raw_list
            else "",
        )

def _decode_attr_list(arr):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]


def get_generated_data(sample_name, nevts=-1):
    with h5.File(sample_name, "r") as h5f:
        jets_gen = h5f["jet"][:].astype(np.float32)
        particles_gen = h5f["data"][:].astype(np.float32)
        mask_gen = h5f["mask"][:].astype(bool) if "mask" in h5f else None
        raw_pid_gen = h5f["raw_pid"][:].astype(np.float32) if "raw_pid" in h5f else None
        raw_pid_names = (
            _decode_attr_list(h5f.attrs["raw_pid_names"])
            if "raw_pid_names" in h5f.attrs
            else None
        )

    if nevts > 0:
        jets_gen = jets_gen[:nevts]
        particles_gen = particles_gen[:nevts]
        if mask_gen is not None:
            mask_gen = mask_gen[:nevts]
        if raw_pid_gen is not None:
            raw_pid_gen = raw_pid_gen[:nevts]

    if mask_gen is None:
        mask_gen = particles_gen[:, :, 2] != 0

    particles_gen = particles_gen * mask_gen[:, :, None]
    if raw_pid_gen is not None:
        raw_pid_gen = raw_pid_gen * mask_gen[:, :, None]
    return jets_gen, particles_gen, mask_gen, raw_pid_gen, raw_pid_names


def get_from_dataloader(test, nevts=-1):
    jets, particles = test.jet, test.X
    if nevts < 0:
        nevts = jets.shape[0]
    mask = particles[:nevts, :, 2] != 0
    particles = particles[:nevts] * mask[:, :, None]
    jets = jets[:nevts]
    return jets, particles, mask


def main():
    setup_gpus()
    if hvd.rank() == 0:
        logger.info("Horovod and GPUs initialized successfully.")
    flags = parse_arguments()
    plot_groups = expand_plot_groups(flags.plots)

    os.makedirs(flags.plot_folder, exist_ok=True)

    model_weights_name = get_model_name(flags, flags.fine_tune)
    prefix = model_weights_name.replace(".weights.h5", "")
    sample_dir = os.path.join(output_dir(flags), "lhcHI")
    os.makedirs(sample_dir, exist_ok=True)
    sample_name = os.path.join(sample_dir, prefix + ".h5")

    if hvd.rank() == 0:
        logger.info("Sample path: %s", sample_name)

    if flags.sample:
        if hvd.rank() == 0:
            logger.info("Sampling data...")
        test, model = load_data_and_model(flags)
        sample_data(test, model, flags, sample_name)

    need_eval = flags.metrics or flags.classifier or bool(plot_groups)
    if not need_eval:
        return

    if hvd.size() > 1:
        if hvd.rank() == 0:
            logger.warning(
                "Evaluation with %d ranks: truth loader holds only this rank's shard. "
                "Run --metrics / --classifier / --plots with srun -n 1.",
                hvd.size(),
            )
    if hvd.rank() != 0:
        return

    base = os.path.join(flags.plot_folder, prefix)
    valctx_npz = base + "_valctx.npz"
    metrics_json = base + "_metrics.json"
    clf_json = base + "_classifier.json"
    clf_runs_npz = base + "_clf_runs.npz"

    # Shortcut: if only loss curves are requested, no need to load HDF5 samples
    only_losses = (
        not flags.metrics
        and not flags.classifier
        and set(plot_groups) == {"losses"}
    )
    if only_losses:
        from .validation import plots as pl

        pl.run_plots(
            plot_groups,
            plot_folder=flags.plot_folder,
            prefix=prefix,
            history_folder=output_dir(flags),
            model_weights_name=model_weights_name,
        )
        return

    from .validation import metrics as ml

    logger.info("Loading truth and generated samples...")
    test = get_data_info(flags)
    jets_all, particles_all, mask_all = get_from_dataloader(test, -1)
    jets_gen, particles_gen, mask_gen, raw_pid_gen, raw_pid_names = get_generated_data(
        sample_name, flags.nevts
    )
    logger.info("Loaded shapes: truth=%s, gen=%s", particles_all.shape, particles_gen.shape)

    pid_names = [n for n in test.part_names if n.startswith("is_")]
    ctx = ml.build_context(
        particles_all,
        jets_all,
        particles_gen,
        jets_gen,
        test.part_names,
        test.jet_names,
        truth_mask=mask_all,
        gen_mask=mask_gen,
        pid_names=pid_names,
        gen_raw_pid=raw_pid_gen,
        raw_pid_names=raw_pid_names,
        cent_var=flags.cent_var,
        central_is_high=not flags.cent_low_is_central,
        paired=flags.ext_paired,
    )
    ml.save_context_npz(ctx, valctx_npz)

    if flags.metrics:
        ml.run_metrics(
            ctx,
            metrics_json,
            n_boot=flags.n_boot,
            fpd_backend=flags.fpd_backend,
            pt_min=flags.pt_min,
            eta_max=flags.eta_max,
            min_particles=flags.min_particles,
        )

    if flags.classifier:
        from .validation import classifier as cl

        cl.run_classifier_test(
            ctx,
            clf_json,
            out_runs_npz=clf_runs_npz,
            seeds=flags.clf_seeds,
            epochs=flags.clf_epochs,
        )

    if plot_groups:
        from .validation import plots as pl

        pl.run_plots(
            plot_groups,
            plot_folder=flags.plot_folder,
            prefix=prefix,
            ctx=ctx,
            history_folder=output_dir(flags),
            model_weights_name=model_weights_name,
            metrics_json=metrics_json if os.path.exists(metrics_json) else None,
            clf_json=clf_json if os.path.exists(clf_json) else None,
            clf_runs_npz=clf_runs_npz if os.path.exists(clf_runs_npz) else None,
            pt_min=flags.pt_min,
            eta_max=flags.eta_max,
            min_particles=flags.min_particles,
        )

    if flags.wandb:
        # reopen the training run (id saved next to the checkpoint) and add the results
        checkpoint_name = get_model_name(flags, flags.fine_tune)
        run = tracking.start_run(
            flags,
            tracking.run_id_file(output_dir(flags), checkpoint_name),
            reuse_id=True,
            job_type="evaluate",
        )
        metrics_res = json.load(open(metrics_json)) if os.path.exists(metrics_json) else None
        clf_res = json.load(open(clf_json)) if os.path.exists(clf_json) else None
        summary = tracking.log_validation(
            run, flags, metrics_res, clf_res,
            json_files=(valctx_npz, metrics_json, clf_json, clf_runs_npz),
        )
        logging.info("Logged %d validation metrics to wandb run %s", len(summary), run.id)
        run.finish()


if __name__ == "__main__":
    main()
