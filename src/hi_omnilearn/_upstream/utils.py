import numpy as np
import h5py as h5
from sklearn.utils import shuffle
import os
import tensorflow as tf
import gc
import random
import itertools
import pickle
import copy
from scipy.stats import norm


def setup_gpus():
    import horovod.tensorflow.keras as hvd  # [hi_omnilearn] moved from module top level, see UPSTREAM.md

    hvd.init()
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        tf.config.experimental.set_visible_devices(gpus[hvd.local_rank()], "GPU")


def get_model_name(flags, fine_tune=False, add_string=""):
    model_name = "PET_{}_{}_{}_{}_{}_{}_{}{}.weights.h5".format(
        flags.dataset,
        flags.num_layers,
        "local" if flags.local else "nolocal",
        "layer_scale" if flags.layer_scale else "nolayer_scale",
        "simple" if flags.simple else "token",
        "fine_tune" if fine_tune else "baseline",
        flags.mode,
        add_string,
    )
    return model_name


def load_pickle(folder, f):
    file_name = os.path.join(folder, "histories", f.replace(".weights.h5", ".pkl"))
    with open(file_name, "rb") as file_pi:
        history_dict = pickle.load(file_pi)
    return history_dict



class DataLoader:
    """Base class for all data loaders with common preprocessing methods."""

    def __init__(self, path, batch_size=512, rank=0, size=1, **kwargs):

        self.path = path
        self.batch_size = batch_size
        self.rank = rank
        self.size = size

        self.mean_part = [
            0.0,
            0.0,
            -0.0278,
            1.8999407,
            -0.027,
            2.244736,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        self.std_part = [
            0.215,
            0.215,
            0.070,
            1.2212526,
            0.069,
            1.2334691,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]

        self.mean_jet = [6.18224920e02, 0.0, 1.2064709e02, 3.94133173e01]
        self.std_jet = [106.71761, 0.88998157, 40.196922, 15.096386]

        self.part_names = [
            "$\eta_{rel}$",
            "$\phi_{rel}$",
            "log($1 - p_{Trel}$)",
            "log($p_{T}$)",
            "log($1 - E_{rel}$)",
            "log($E$)",
            "$\Delta$R",
        ]
        self.jet_names = [
            "Jet p$_{T}$ [GeV]",
            "Jet $\eta$",
            "Jet Mass [GeV]",
            "Multiplicity",
        ]

    def pad(self, x, num_pad):
        return np.pad(
            x,
            pad_width=((0, 0), (0, 0), (0, num_pad)),
            mode="constant",
            constant_values=0,
        )

    def data_from_file(self, file_path, preprocess=False):
        with h5.File(file_path, "r") as file:
            data_chunk = file["particle"][:]
            mask_chunk = data_chunk[:, :, 2] != 0

            jet_chunk = file["jet"][:]
            label_chunk = file["pid"][:]

            if preprocess:
                data_chunk = self.preprocess(data_chunk, mask_chunk)
                data_chunk = self.pad(data_chunk, num_pad=self.num_pad)
                jet_chunk = self.preprocess_jet(jet_chunk)

            points_chunk = data_chunk[:, :, :2]

        return [data_chunk, points_chunk, mask_chunk, jet_chunk], label_chunk

    def make_eval_data(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)

        tf_zip = tf.data.Dataset.from_tensor_slices(
            {
                "input_features": X,
                "input_points": X[:, :, :2],
                "input_mask": self.mask.astype(np.float32),
                "input_jet": jet,
                "input_time": np.zeros((self.jet.shape[0], 1)),
            }
        )

        return tf_zip.cache().batch(self.batch_size).prefetch(tf.data.AUTOTUNE), self.y

    def make_tfdata(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)
        tf_zip = tf.data.Dataset.from_tensor_slices(
            {
                "input_features": X,
                "input_points": X[:, :, :2],
                "input_mask": self.mask.astype(np.float32),
                "input_jet": jet,
            }
        )

        tf_y = tf.data.Dataset.from_tensor_slices(self.y)
        del self.X, self.y, self.mask
        gc.collect()

        return (
            tf.data.Dataset.zip((tf_zip, tf_y))
            .cache()
            .shuffle(self.batch_size * 100)
            .batch(self.batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    ##
    def load_data(self, path, batch_size=512, rank=0, size=1, nevts=None):
        ## self.path = path

        self.X = h5.File(self.path, "r")["particle"][rank:nevts:size]
        self.jet = h5.File(self.path, "r")["jet"][rank:nevts:size]
        self.mask = self.X[:, :, 2] != 0

        self.batch_size = batch_size
        self.nevts = (
            h5.File(self.path, "r")["particle"].shape[0] if nevts is None else nevts
        )
        self.num_part = self.X.shape[1]
        self.num_jet = self.jet.shape[1]

    def preprocess(self, x, mask):
        num_feat = x.shape[-1]
        return (
            mask[:, :, None]
            * (x[:, :, :num_feat] - self.mean_part[:num_feat])
            / self.std_part[:num_feat]
        )

    def preprocess_jet(self, x):
        return (x - self.mean_jet) / self.std_jet

    def revert_preprocess(self, x, mask):
        num_feat = x.shape[-1]
        new_part = mask[:, :, None] * (
            x[:, :, :num_feat] * self.std_part[:num_feat] + self.mean_part[:num_feat]
        )
        new_part[:, :, 2] = np.minimum(new_part[:, :, 2], 0.0)
        return new_part

    def revert_preprocess_jet(self, x):

        new_x = self.std_jet * x + self.mean_jet
        # Convert multiplicity back into integers
        new_x[:, -1] = np.round(new_x[:, -1])
        new_x[:, -1] = np.clip(new_x[:, -1], 1, self.num_part)
        return new_x

