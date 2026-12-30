"""Heavy-ion data loader and multiplicity helper.

Provenance: lhcHIDataLoader and revert_npart were first written by R. Sadek
(baseline commit ff911ea, scripts/utils.py) and later rewritten by the thesis
team: normalisation.json instead of hard-coded constants, consistency check,
PID/charge handling, integer event features. `git diff ff911ea -- scripts/utils.py`
on the main branch shows our changesto the code.

The base class DataLoader is unmodified upstream OmniLearn code (_upstream/utils.py).
"""
import json
import os

import numpy as np

from .._upstream.utils import DataLoader


NPART_STATS = {}


def revert_npart(npart, name="30"):
    # Reverse the preprocessing to recover the particle multiplicity
    stats = {
        "30": (29.03636, 2.7629626),
        "49": (21.66242333, 8.86935969),
        "50": (29.983576, 11.832739),
        "150": (49.398304, 20.772636),
        "279": (57.28675, 29.41252836),
        "846": (2265.99, 287.6999),
        "445": (282.4002, 35.806),
        "444": (287.66464, 43.422558),
        "400": (400, 1e-6),
        "3103": (2263.353, 282.1345),
        "9531": (2580.53451, 2496.26410),
    }
    stats.update(NPART_STATS)  # values from normalisation.json take precedence
    if name not in stats:
        raise KeyError(
            f"No multiplicity statistics for padded length {name}. "
            "Put the normalisation.json from preprocess_lhcHI.py next to the data files, "
            "or add an entry to revert_npart."
        )
    mean, std = stats[name]
    return np.round(npart * std + mean).astype(np.int32)


class lhcHIDataLoader(DataLoader):
    """Heavy-ion events: event-level features + padded particle point clouds.

    Normalisation constants are read from `normalisation.json` (written by
    preprocess_lhcHI.py) in the same folder as the HDF5 file, or from `norm_path`
    if given. If no file is found, the hard-coded Pb-Pb constants of Sadek et al.
    (9531-particle dataset, 6 kinematic features) are used as a fallback.

    Expected HDF5 content (see preprocess_lhcHI.py):
      particle : (N_events, N_max, F)  physical values, zero-padded
                 F = 6 kinematic [phi_rel, pT_rel, eta_rel, pT, eta, phi]
                     (+ charge and one-hot species 'is_*' columns with --pid)
      jet      : (N_events, 11)        physical values, n_particles last
    """

    # Fallback: original hard-coded Pb-Pb constants
    DEFAULT_NORM = {
        "part_names": ["phi_rel", "pT_rel", "eta_rel", "pT", "eta", "phi"],
        "mean_part": [0.0, -0.48153, 0.0, 0.37967, 0.00011, -0.00066],
        "std_part": [1.81338, 1.06327, 1.16277, 0.42194, 1.16350, 1.81384],
        "jet_names": ["e_pT", "sum_pT", "Qx", "Qy", "eta_jet", "ep_angle",
                      "b", "n_coll", "n_part", "e_phi", "n_particles"],
        "mean_jet": [0.37158, 979.75843, 0.11923, 0.94407, -0.00005, 0.01649,
                     9.63325, 614.26108, 139.92031, -0.00024, 2580.53451],
        "std_jet": [0.04027, 957.18324, 34.26750, 34.34513, 0.13243, 0.90496,
                    3.72294, 730.62332, 124.46002, 0.13830, 2496.26410],
    }

    def __init__(self, path, batch_size=512, rank=0, size=1, norm_path=None):
        super().__init__(path, batch_size, rank, size)

        self.load_data(path, batch_size, rank, size)
        self.num_feat = self.X.shape[2]

        # ---- normalisation constants
        if norm_path is None:
            norm_path = os.path.join(os.path.dirname(path), "normalisation.json")
        if os.path.exists(norm_path):
            with open(norm_path) as f:
                norm = json.load(f)
            source = norm_path
        else:
            norm = self.DEFAULT_NORM
            source = "hard-coded Pb-Pb defaults (no normalisation.json found)"

        self.part_names = list(norm["part_names"])
        self.mean_part = np.asarray(norm["mean_part"], dtype=np.float32)
        self.std_part = np.asarray(norm["std_part"], dtype=np.float32)
        self.jet_names = list(norm["jet_names"])
        self.mean_jet = np.asarray(norm["mean_jet"], dtype=np.float32)
        self.std_jet = np.asarray(norm["std_jet"], dtype=np.float32)
        self.norm = norm
        self._check_consistency(source)

        # register the multiplicity statistics for revert_npart (used in generate())
        NPART_STATS[str(self.num_part)] = (float(self.mean_jet[-1]), float(self.std_jet[-1]))

        # one-hot PID columns (empty without PID); used to clean up generated samples
        self.pid_idx = [i for i, n in enumerate(self.part_names) if n.startswith("is_")]
        self.charge_idx = self.part_names.index("charge") if "charge" in self.part_names else None

        # the model is not conditioned
        self.y = np.zeros((self.X.shape[0], 1))
        self.num_classes = self.y.shape[1]
        self.num_pad = 0
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]

    # class-level, next to the other name lists
        INT_JET_NAMES = ("n_coll", "n_part", "n_particles")
    
        # in __init__, after self.jet_names / self.part_names are set
        self.int_jet_idx = [self.jet_names.index(n) for n in INT_JET_NAMES if n in self.jet_names]
            
        if rank == 0:
            print(f"Loaded {path}: {self.X.shape[0]} events (this rank), "
                  f"padded to {self.num_part} particles, {self.num_feat} particle features, "
                  f"{self.num_jet} event features")
            print(f"Normalisation from: {source}")
            if self.pid_idx:
                print(f"PID columns: {[self.part_names[i] for i in self.pid_idx]}")

    def _check_consistency(self, source):
        """Fail early if the constants do not match the file."""
        problems = []
        if len(self.mean_part) != self.num_feat or len(self.std_part) != self.num_feat:
            problems.append(f"{len(self.mean_part)} particle constants for {self.num_feat} particle features")
        if len(self.mean_jet) != self.num_jet or len(self.std_jet) != self.num_jet:
            problems.append(f"{len(self.mean_jet)} event constants for {self.num_jet} event features")
        if self.jet_names and self.jet_names[-1] != "n_particles":
            problems.append("last event feature must be n_particles (used by generate())")
        if np.any(self.std_part <= 0) or np.any(self.std_jet <= 0):
            problems.append("non-positive standard deviation")
        if problems:
            raise ValueError(f"Normalisation from {source} does not match {self.path}: " + "; ".join(problems))

    def revert_preprocess(self, x, mask, discretize=True):
        """Undo the normalisation. When discretize=True (default), turn the
        generated one-hot PID columns back into a valid one-hot vector (argmax)
        and round the charge to +-1. Set discretize=False to inspect raw diffusion
        outputs before argmax/rounding."""
        num_feat = x.shape[-1]
        new_part = mask[:, :, None] * (
            x[:, :, :num_feat] * self.std_part[:num_feat] + self.mean_part[:num_feat]
        )
        if discretize:
            if self.pid_idx and max(self.pid_idx) < num_feat:
                pid_cols = new_part[:, :, self.pid_idx]
                onehot = np.zeros_like(pid_cols)
                np.put_along_axis(onehot, np.argmax(pid_cols, axis=-1)[..., None], 1.0, axis=-1)
                new_part[:, :, self.pid_idx] = onehot * mask[:, :, None]
            if self.charge_idx is not None and self.charge_idx < num_feat:
                q = new_part[:, :, self.charge_idx]
                new_part[:, :, self.charge_idx] = np.where(q >= 0, 1.0, -1.0) * mask
        return new_part

    def revert_preprocess_jet(self, jet):
        new_jet = jet * self.std_jet + self.mean_jet
        for i in self.int_jet_idx:
            new_jet[:, i] = np.maximum(np.rint(new_jet[:, i]), 0.0) 
        return new_jet
