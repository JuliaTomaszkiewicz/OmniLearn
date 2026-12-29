"""Generate heavy-ion events with a trained PET_lhcHI (--sample) and validate
them against the truth sample (--plot, --ext_metrics, --classifier).

Provenance: written by R. Sadek (baseline commit ff911ea, scripts/evaluate_lhcHI.py).
Our changes since ff911ea: per-rank sample files merged by rank 0,
validation moved to hi_omnilearn.validation, extended metrics and classifier test,
--run_name output folders, wandb logging of metrics and plots (--wandb).

Run:  python -m hi_omnilearn.evaluate --folder ... --sample --plot [flags]   (or: hi-evaluate ...)
"""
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
from .style import plot_utils
from .validation import plots as validate

hvd.init()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        "--plot", action="store_true", help="Make truth-vs-generated plots (validate_lhcHI.plot_results)"
    )
    parser.add_argument(
        "--ext_metrics", action="store_true",
        help="Extended metrics: W1/KL/chi2 with truth A/B baseline and bootstrap, PID, FPD, KPD",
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
    parser.add_argument("--fpd_backend", default="jetnet", choices=["jetnet", "local"])
    parser.add_argument("--clf_seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--clf_epochs", type=int, default=50)
    parser.add_argument(
        "--plot_folder", default="../plots", help="Folder to save the outputs"
    )
    add_run_name_argument(parser)
    tracking.add_wandb_arguments(parser)
    flags = parser.parse_args()
    if not (flags.sample or flags.plot or flags.ext_metrics or flags.classifier):
        parser.error("nothing to do: give at least one of --sample, --plot, --ext_metrics, --classifier")
    return flags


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
    )

    # print(model.summary())

    model_name = os.path.join(
        output_dir(flags), "checkpoints", get_model_name(flags, flags.fine_tune)
    )
    model.load_weights(model_name, skip_mismatch=True)
    return test, model


def sample_data(test, model, flags, sample_name):
    """Sample data using the model and save to file."""
    nevts = flags.nevts if flags.nevts > 0 else len(test.y)
    y, j = test.y[:nevts], None

    nsplit = min(60, len(y))

    p, j = model.generate(y, jets=j, nsplit=nsplit, use_tqdm=hvd.rank() == 0)
    p = test.revert_preprocess(p, p[:, :, 2] != 0)
    j = test.revert_preprocess_jet(j)

    print("Finished generating. preprocess. allgather. saving:")

    p = p.astype(np.float32)
    j = j.astype(np.float32)

    out_rank = sample_name.replace(".h5", f".rank{hvd.rank():04d}.h5")
    with h5.File(out_rank, "w") as h5f:
        h5f.create_dataset("data", data=p, compression="gzip", chunks=True)
        h5f.create_dataset("jet", data=j, compression="gzip", chunks=True)

    hvd.allreduce(tf.constant(0.0), name="barrier")

    if hvd.rank() == 0:
        rank_files = [sample_name.replace(".h5", f".rank{r:04d}.h5") for r in range(hvd.size())]
        with h5.File(sample_name, "w") as h5f:
            h5f.create_dataset("data", data=np.concatenate([h5.File(f, "r")["data"][:] for f in rank_files]))
            h5f.create_dataset("jet", data=np.concatenate([h5.File(f, "r")["jet"][:] for f in rank_files]))

def get_generated_data(sample_name, nevts=-1):
    with h5.File(sample_name, "r") as h5f:
        jets_gen = h5f["jet"][:].astype(np.float32)
        particles_gen = h5f["data"][:].astype(np.float32)
    if nevts > 0:
        jets_gen = jets_gen[:nevts]
        particles_gen = particles_gen[:nevts]

    mask_gen = particles_gen[:, :, 2] != 0
    particles_gen = particles_gen * mask_gen[:, :, None]
    return jets_gen, particles_gen


def get_from_dataloader(test, nevts=-1):
    jets, particles = test.jet, test.X
    if nevts < 0:
        nevts = jets.shape[0]
    mask = particles[:nevts, :, 2] != 0
    particles = particles[:nevts] * mask[:, :, None]
    jets = jets[:nevts]
    return jets, particles


def main():
    plot_utils.SetStyle()
    setup_gpus()
    if hvd.rank() == 0:
        logging.info("Horovod and GPUs initialized successfully.")
    flags = parse_arguments()

    os.makedirs(flags.plot_folder, exist_ok=True)

    sample_dir = os.path.join(output_dir(flags), "lhcHI")
    os.makedirs(sample_dir, exist_ok=True)
    sample_name = os.path.join(
        sample_dir,
        get_model_name(flags, flags.fine_tune).replace(".weights.h5", ".h5"),
    )

    print("The sample_name: ", sample_name)

    if flags.sample:
        if hvd.rank() == 0:
            logging.info("Sampling the data.")
        test, model = load_data_and_model(flags)
        sample_data(test, model, flags, sample_name)

    extended = flags.ext_metrics or flags.classifier
    if extended and hvd.size() > 1:
        logger.warning("Extended validation with %d ranks: the truth loader holds only this "
                       "rank's shard. Run validation with a single rank.", hvd.size())

    if (flags.plot or extended) and hvd.rank() == 0:
        logging.info("Loading saved samples.")
        test = get_data_info(flags)
        # extended validation uses the whole val file (split into truth A and B inside),
        # plots use the first nevts events as before
        jets_all, particles_all = get_from_dataloader(test, -1 if extended else flags.nevts)
        n = flags.nevts if flags.nevts > 0 else len(jets_all)
        jets, particles = jets_all[:n], particles_all[:n]
        jets_gen, particles_gen = get_generated_data(sample_name, flags.nevts)
        print(particles_gen.shape, particles.shape)
        if flags.wandb:
            validate.EXTRA_FORMATS.append("png")
        if flags.plot:
            validate.plot_results(
                jets, jets_gen, particles, particles_gen, flags, test.part_names, test.jet_names
            )
        results = {}
        if extended:
            results = validate.run_extended_validation(
                flags, os.path.basename(sample_name).replace(".h5", ""),
                jets_all, jets_gen, particles_all, particles_gen,
                test.part_names, test.jet_names,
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
            summary = tracking.log_validation(
                run, flags, results.get("metrics"), results.get("classifier"),
                json_files=results.get("files", ()),
            )
            logging.info("Logged %d validation metrics to wandb run %s", len(summary), run.id)
            run.finish()

if __name__ == "__main__":
    main()
