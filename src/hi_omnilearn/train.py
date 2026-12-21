"""Train PET_lhcHI (stage 1: O-O; stage 2: Pb-Pb fine-tuning with --resume_from).

Provenance: written by R. Sadek (baseline commit ff911ea, scripts/train_lhcHI.py).
Our changes since ff911ea: --resume (full training state via
tf.train.CheckpointManager), CSV history, normalisation passed to the model,
lambda_psi set after loading weights, diff/val_diff logged (loss without
the psi term), --run_name output folders, --lr_factor also for --resume_from,
wandb logging (--wandb).

Run:  python -m hi_omnilearn.train --folder ... [flags]   (or: hi-train ...)
"""
from mpi4py import MPI

import os
import numpy as np
import tensorflow as tf
import horovod.tensorflow.keras as hvd
import argparse
import logging
import pickle
import csv
import time


# Custom local imports
from ._upstream.utils import setup_gpus, get_model_name
from .data.loader import lhcHIDataLoader
from .model.pet_hi import PET_lhcHI
from .paths import add_run_name_argument, output_dir
from . import tracking


# Keras imports
from tensorflow.keras.optimizers import schedules, Lion
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping, Callback, CSVLogger

# Initialize Horovod
hvd.init()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train the PET model on PbPb datasets."
    )
    parser.add_argument("--dataset", type=str, default="lhcHI", help="Dataset to use")
    parser.add_argument(
        "--folder",
        type=str,
        default="/pscratch/sd/v/vmikuni/PET/",
        help="Folder containing input files",
    )
    parser.add_argument(
        "--mode", type=str, default="generator", help="Loss type to train the model"
    )
    parser.add_argument("--batch", type=int, default=512, help="Batch size")
    parser.add_argument("--epoch", type=int, default=520, help="Max epoch")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    parser.add_argument(
        "--lr_factor",
        type=float,
        default=1.0,
        help="Divide the learning rate of the transformer body by this factor when "
        "starting from pretrained weights (--fine_tune or --resume_from)",
    )
    parser.add_argument(
        "--fine_tune", action="store_true", default=False, help="Fine tune a model"
    )
    parser.add_argument(
        "--local", action="store_true", default=False, help="Use local embedding"
    )
    parser.add_argument(
        "--num_layers", type=int, default=8, help="Number of transformer layers"
    )
    parser.add_argument(
        "--drop_probability", type=float, default=0.0, help="Drop probability"
    )
    parser.add_argument(
        "--simple", action="store_true", default=False, help="Use simplified head model"
    )
    parser.add_argument(
        "--talking_head",
        action="store_true",
        default=False,
        help="Use talking head attention",
    )
    parser.add_argument(
        "--layer_scale",
        action="store_true",
        default=False,
        help="Use layer scale in the residual connections",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the last saved training state (weights, optimizers, epoch); "
        "if there is none yet, start normally (from --resume_from if given). "
        "Keep --epoch and the architecture flags fixed between resumed jobs.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default="",
        help="Path to .weights.h5 to fine-tune from",
    )
    parser.add_argument(
        "--lambda_psi", type=float, default=0, help="lambda_psi for PbPb"
    )
    add_run_name_argument(parser)
    tracking.add_wandb_arguments(parser)

    return parser.parse_args()


def get_data_loader(flags):

    train = lhcHIDataLoader(
        os.path.join(flags.folder, "lhcHI", "train_lhcHI.h5"),
        flags.batch,
        hvd.rank(),
        hvd.size(),
    )
    val = lhcHIDataLoader(
        os.path.join(flags.folder, "lhcHI", "test_lhcHI.h5"),
        flags.batch,
        hvd.rank(),
        hvd.size(),
    )

    return train, val


def configure_optimizers(flags, train_loader, lr_factor=1.0):
    scale_lr = flags.lr * np.sqrt(hvd.size())
    lr_schedule = schedules.CosineDecay(
        initial_learning_rate=flags.lr / lr_factor,
        warmup_target=scale_lr / lr_factor,
        warmup_steps=3 * train_loader.nevts // flags.batch // hvd.size(),
        decay_steps=flags.epoch * train_loader.nevts // flags.batch // hvd.size(),
    )
    optimizer = Lion(learning_rate=lr_schedule, clipnorm=1.0, beta_1=0.95, beta_2=0.99)
    return hvd.DistributedOptimizer(optimizer)

class DiffusionLoss(Callback):
    """Add diff and val_diff to the epoch logs: the loss without the psi term,
    loss - lambda_psi * loss_psi. All of them are epoch means over the same batches,
    so this is exactly the epoch mean of the per-batch diffusion loss. It stays
    comparable between runs with different lambda_psi, unlike loss and part.

    Derived here instead of with a new tracker in PET_lhcHI: a new tracker would change
    what the .weights.h5 files contain, and loading existing checkpoints would fail.
    Must come after hvd.callbacks.MetricAverageCallback, so it uses rank-averaged values."""

    def __init__(self, lambda_psi):
        super().__init__()
        self.lambda_psi = float(lambda_psi)

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        for prefix in ("", "val_"):
            if prefix + "loss" in logs:
                psi = float(logs.get(prefix + "loss_psi", 0.0))  # absent when lambda_psi == 0
                logs[prefix + "diff"] = float(logs[prefix + "loss"]) - self.lambda_psi * psi


class WandbEpochLogger(Callback):
    """One wandb row per epoch (rank 0 only): train/ and val/ losses (already averaged
    over ranks, incl. diff), the learning rate of both optimizers, epoch time and the
    best val_diff so far (the sweep objective). Must come after DiffusionLoss."""

    def __init__(self, run, optimizers):
        super().__init__()
        self.run, self.optimizers = run, optimizers
        self.best = self.run.summary.get("best_val_diff")  # carried over on resume
        self.t0 = None

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        row = tracking.epoch_row(logs)
        row["epoch"] = epoch + 1
        for name, opt in self.optimizers.items():
            lr = tracking.current_lr(opt)
            if lr is not None:
                row[f"lr/{name}"] = lr
        if self.t0 is not None:
            row["epoch_time_s"] = time.time() - self.t0
        if "val/diff" in row and (self.best is None or row["val/diff"] < self.best):
            self.best = row["val/diff"]
            self.run.summary["best_epoch"] = epoch + 1
        if self.best is not None:
            row["best_val_diff"] = self.best
        self.run.log(row)


class SaveState(Callback):
    """After every epoch: store the number of finished epochs, the best val_loss and the
    full training state (weights incl. EMA copies, both optimizers with their step counters,
    so the LR schedule continues where it stopped)."""

    def __init__(self, manager, epoch, best, is_writer):
        super().__init__()
        self.manager, self.epoch, self.best, self.is_writer = manager, epoch, best, is_writer

    def on_epoch_end(self, epoch, logs=None):
        self.epoch.assign(epoch + 1)
        val = (logs or {}).get("val_loss")
        if val is not None and val < self.best:
            self.best.assign(val)
        if self.is_writer:
            self.manager.save()

def main():
    setup_gpus()
    flags = parse_arguments()

    train_loader, val_loader = get_data_loader(flags)

    if flags.fine_tune:
        model_name = (
            get_model_name(flags, flags.fine_tune)
            .replace(flags.dataset, "jetclass")
            .replace("fine_tune", "baseline")
            .replace(flags.mode, "all")
        )
        model_name = os.path.join(flags.folder, "checkpoints", model_name)
    else:
        model_name = None

    model = PET_lhcHI(
        num_feat=train_loader.num_feat,
        num_jet=train_loader.num_jet,
        num_part=train_loader.num_part,
        local=flags.local,
        num_layers=flags.num_layers,
        drop_probability=flags.drop_probability,
        simple=flags.simple,
        layer_scale=flags.layer_scale,
        talking_head=flags.talking_head,
        mode=flags.mode,
        model_name=model_name,
        fine_tune=flags.fine_tune,
        lambda_psi=0.0,  # always start with this. When finetuning on PbPb, the lambda_psi will be set to the value in flags later to avoid errors
        norm=train_loader.norm,
    )

    # Smaller body LR whenever we start from pretrained weights: the jetclass model
    # (--fine_tune) or the O-O model for the Pb-Pb fine-tune (--resume_from).
    pretrained = flags.fine_tune or bool(flags.resume_from)
    optimizer_body = configure_optimizers(
        flags, train_loader, lr_factor=flags.lr_factor if pretrained else 1
    )
    optimizer_head = configure_optimizers(flags, train_loader)
    model.compile(optimizer_body, optimizer_head)

    out_dir = output_dir(flags)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "histories"), exist_ok=True)

    checkpoint_name = get_model_name(flags, flags.fine_tune)
    history_csv = os.path.join(
        out_dir, "histories", checkpoint_name.replace(".weights.h5", ".csv")
    )
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    best_var = tf.Variable(np.inf, dtype=tf.float64, trainable=False)
    state = tf.train.Checkpoint(
        model=model,
        optimizer_body=optimizer_body,
        optimizer_head=optimizer_head,
        epoch=epoch_var,
        best=best_var,
    )
    manager = tf.train.CheckpointManager(
        state,
        os.path.join(out_dir, "checkpoints", checkpoint_name.replace(".weights.h5", "_state")),
        max_to_keep=1,
    )

    initial_epoch, best = 0, None
    if flags.resume and manager.latest_checkpoint:
        # create the optimizer slots first, so that their saved values are restored right away
        optimizer_body.build(model.body.trainable_variables)
        optimizer_head.build(model.model_jet.trainable_variables + model.head.trainable_variables)
        state.restore(manager.latest_checkpoint)
        initial_epoch, best = int(epoch_var.numpy()), float(best_var.numpy())
        if hvd.rank() == 0:
            logger.info(
                "Resuming after epoch %d (best val_loss %.5f, optimizer step %d)",
                initial_epoch, best, int(optimizer_head.iterations.numpy()),
            )
    elif flags.resume_from:
        model.load_weights(flags.resume_from)
        if hvd.rank() == 0:
            logger.info("Initialised weights from %s", flags.resume_from)

    model.lambda_psi = float(flags.lambda_psi)   # set lambda_psi to the value in flags after loading weights, to avoid errors when finetuning on PbPb

    callbacks = [
        hvd.callbacks.BroadcastGlobalVariablesCallback(0),
        hvd.callbacks.MetricAverageCallback(),
        DiffusionLoss(flags.lambda_psi),  # after the averaging, before CSVLogger
        EarlyStopping(patience=200, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=300, min_lr=1e-6),
    ]

    if hvd.rank() == 0:
        checkpoint_name = get_model_name(flags, flags.fine_tune)
        checkpoint_path = os.path.join(out_dir, "checkpoints", checkpoint_name)
        checkpoint_callback = ModelCheckpoint(
            checkpoint_path,
            save_best_only=True,
            mode="auto",
            save_weights_only=True,
            period=1,
            initial_value_threshold=best,
        )
        callbacks.append(checkpoint_callback)
        callbacks.append(CSVLogger(history_csv, append=initial_epoch > 0))

    run = None
    if flags.wandb and hvd.rank() == 0:
        size = hvd.size()
        peak_lr = flags.lr * np.sqrt(size)
        body_factor = flags.lr_factor if pretrained else 1.0
        config = dict(vars(flags))
        config.update(
            n_gpus=size,
            global_batch=flags.batch * size,
            peak_lr_head=peak_lr,
            peak_lr_body=peak_lr / body_factor,
            lr_factor_applied=body_factor,
            run_dir=out_dir,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        )
        run = tracking.start_run(
            flags,
            tracking.run_id_file(out_dir, checkpoint_name),
            reuse_id=initial_epoch > 0,  # continue the run of the job that saved this state
            job_type="train",
            config=config,
            tags=[os.path.basename(os.path.normpath(flags.folder))],
        )
        tracking.define_epoch_metrics(run)
        # last, so it sees the rank-averaged logs including diff/val_diff
        callbacks.append(WandbEpochLogger(run, {"body": optimizer_body, "head": optimizer_head}))

    callbacks.append(SaveState(manager, epoch_var, best_var, is_writer=hvd.rank() == 0))

    hist = model.fit(
        train_loader.make_tfdata(),
        epochs=flags.epoch,
        initial_epoch=initial_epoch,
        validation_data=val_loader.make_tfdata(),
        batch_size=flags.batch,
        callbacks=callbacks,
        steps_per_epoch=train_loader.steps_per_epoch,
        validation_steps=val_loader.steps_per_epoch,
        verbose=hvd.rank() == 0,
    )

    if hvd.rank() == 0:
        with open(history_csv) as f:
            rows = list({r["epoch"]: r for r in csv.DictReader(f)}.values())  # an epoch may repeat after a time-out
        history = {k: [float(r[k]) for r in rows] for k in rows[0] if k != "epoch"}
        with open(
            os.path.join(
                out_dir,
                "histories",
                get_model_name(flags, flags.fine_tune).replace(
                    ".weights.h5", ".pkl"
                ),
            ),
            "wb",
        ) as f:
            pickle.dump(history, f)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
