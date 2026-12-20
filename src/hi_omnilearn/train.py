"""Train PET_lhcHI (stage 1: O-O; stage 2: Pb-Pb fine-tuning with --resume_from).

Provenance: written by R. Sadek (baseline commit ff911ea, scripts/train_lhcHI.py).
Thesis-team changes since ff911ea: --resume (full training state via
tf.train.CheckpointManager), CSV history, normalisation passed to the model,
lambda_psi set after loading weights.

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


# Custom local imports
from ._upstream.utils import setup_gpus, get_model_name
from .data.loader import lhcHIDataLoader
from .model.pet_hi import PET_lhcHI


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
        "--lr_factor", type=float, default=1.0, help="Factor to adjust learning rate"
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

    optimizer_body = configure_optimizers(
        flags, train_loader, lr_factor=flags.lr_factor if flags.fine_tune else 1
    )
    optimizer_head = configure_optimizers(flags, train_loader)
    model.compile(optimizer_body, optimizer_head)

    checkpoint_name = get_model_name(flags, flags.fine_tune)
    history_csv = os.path.join(
        flags.folder, "histories", checkpoint_name.replace(".weights.h5", ".csv")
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
        os.path.join(flags.folder, "checkpoints", checkpoint_name.replace(".weights.h5", "_state")),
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
        EarlyStopping(patience=200, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=300, min_lr=1e-6),
    ]

    if hvd.rank() == 0:
        checkpoint_name = get_model_name(flags, flags.fine_tune)
        checkpoint_path = os.path.join(flags.folder, "checkpoints", checkpoint_name)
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
                flags.folder,
                "histories",
                get_model_name(flags, flags.fine_tune).replace(
                    ".weights.h5", ".pkl"
                ),
            ),
            "wb",
        ) as f:
            pickle.dump(history, f)


if __name__ == "__main__":
    main()
