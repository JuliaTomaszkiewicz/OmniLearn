"""Automated unit and I/O tests for the extended heavy-ion OmniLearn pipeline.

Tests custom preprocessing helpers, HDF5/JSON data loading and post-processing
(including PID discretization and integer event-feature rounding), binning,
and extended validation (A/B split, NPZ context I/O, JSON metric export).
Runs on CPU using synthetic point-cloud arrays.
"""

import json
import os
import sys
import tempfile
import unittest
import warnings
from types import SimpleNamespace

import h5py
import numpy as np

# Suppress verbose TensorFlow C++ logs in test output
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "preprocessing"))

import metrics_lhcHI as ml  # noqa: E402
import utils  # noqa: E402
import validate_lhcHI as vl  # noqa: E402

try:
    import preprocess_lhcHI as prep  # noqa: E402
    HAS_PREP = True
except ImportError:
    prep = None
    HAS_PREP = False


PART_NAMES = [
    "phi_rel", "pT_rel", "eta_rel", "pT", "eta", "phi",
    "charge", "is_pion", "is_kaon", "is_proton", "is_electron", "is_muon", "is_other",
]
JET_NAMES = [
    "e_pT", "sum_pT", "Qx", "Qy", "eta_jet", "ep_angle",
    "b", "n_coll", "n_part", "e_phi", "n_particles",
]


def make_synthetic_dataset(n_events=60, n_max=12, seed=42):
    """Generate deterministic synthetic heavy-ion events with PID and zero-padding."""
    rng = np.random.default_rng(seed)
    particles = np.zeros((n_events, n_max, len(PART_NAMES)), dtype=np.float32)
    jets = np.zeros((n_events, len(JET_NAMES)), dtype=np.float32)

    probs = [0.65, 0.17, 0.11, 0.02, 0.01, 0.04]
    for i in range(n_events):
        k = int(rng.integers(4, n_max + 1))
        pt = rng.exponential(scale=0.8, size=k) + 1.0
        eta = rng.uniform(-0.9, 0.9, size=k)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=k)

        mean_pt = float(pt.mean())
        mean_eta = float(eta.mean())
        mean_phi = float(phi.mean())

        eta_rel = eta - mean_eta
        eta_rel = np.where(eta_rel == 0.0, 1e-6, eta_rel)  # preserve mask convention
        phi_rel = (phi - mean_phi + np.pi) % (2.0 * np.pi) - np.pi
        pt_rel = np.log(pt / mean_pt)

        charge = rng.choice([-1.0, 1.0], size=k)
        species = rng.choice(6, size=k, p=probs)
        one_hot = np.eye(6, dtype=np.float32)[species]

        particles[i, :k, 0] = phi_rel
        particles[i, :k, 1] = pt_rel
        particles[i, :k, 2] = eta_rel
        particles[i, :k, 3] = pt
        particles[i, :k, 4] = eta
        particles[i, :k, 5] = phi
        particles[i, :k, 6] = charge
        particles[i, :k, 7:13] = one_hot

        qx = float(np.sum(pt * np.cos(2.0 * phi)))
        qy = float(np.sum(pt * np.sin(2.0 * phi)))
        ep = 0.5 * float(np.arctan2(qy, qx))
        b = float(rng.uniform(0.0, 10.0))
        n_coll = float(rng.integers(1, 25))
        n_part = float(rng.integers(2, 32))

        jets[i] = [
            mean_pt, float(pt.sum()), qx, qy, mean_eta, ep,
            b, n_coll, n_part, mean_phi, float(k),
        ]

    return particles, jets


def write_h5_and_norm(tmpdir, particles, jets, filename="val_lhcHI.h5", bad_norm=False):
    """Write synthetic HDF5 dataset and matching (or intentionally broken) normalisation.json."""
    h5_path = os.path.join(tmpdir, filename)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("particle", data=particles)
        f.create_dataset("jet", data=jets)

    mask = particles[:, :, 2] != 0
    real = particles[mask]
    mean_part = np.zeros(len(PART_NAMES), dtype=np.float32)
    std_part = np.ones(len(PART_NAMES), dtype=np.float32)
    mean_part[:6] = real[:, :6].mean(axis=0)
    std_part[:6] = np.where(real[:, :6].std(axis=0) > 0, real[:, :6].std(axis=0), 1.0)

    mean_jet = jets.mean(axis=0)
    std_jet = np.where(jets.std(axis=0) > 0, jets.std(axis=0), 1.0)

    norm = {
        "part_names": PART_NAMES[:-1] if bad_norm else PART_NAMES,
        "mean_part": mean_part[:-1].tolist() if bad_norm else mean_part.tolist(),
        "std_part": std_part[:-1].tolist() if bad_norm else std_part.tolist(),
        "jet_names": JET_NAMES,
        "mean_jet": mean_jet.tolist(),
        "std_jet": std_jet.tolist(),
    }
    norm_path = os.path.join(tmpdir, "normalisation.json")
    with open(norm_path, "w") as f:
        json.dump(norm, f, indent=2)

    return h5_path, norm_path


class TestPreprocessingHelpers(unittest.TestCase):
    @unittest.skipUnless(HAS_PREP, "preprocess_lhcHI.py dependencies (e.g. uproot) not available")
    def test_wrap_angle_bounds(self):
        angles = np.array([-3.0 * np.pi, -np.pi, 0.0, np.pi, 4.5 * np.pi])
        wrapped = prep.wrap_angle(angles, 2.0 * np.pi)
        self.assertTrue(np.all(wrapped >= -np.pi))
        self.assertTrue(np.all(wrapped < np.pi))

    @unittest.skipUnless(HAS_PREP, "preprocess_lhcHI.py dependencies (e.g. uproot) not available")
    def test_species_table_completeness(self):
        self.assertEqual(len(prep.SPECIES_NAMES), 6)
        self.assertIn("pion", prep.SPECIES_NAMES)
        self.assertEqual(prep.SPECIES_NAMES[-1], "other")


class TestDataLoaderAndIO(unittest.TestCase):
    def test_loader_reads_h5_and_normalisation_json(self):
        particles, jets = make_synthetic_dataset(n_events=30, n_max=10, seed=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path, _ = write_h5_and_norm(tmpdir, particles, jets)
            loader = utils.lhcHIDataLoader(h5_path, batch_size=8, rank=0, size=1)

            self.assertEqual(loader.X.shape, (30, 10, 13))
            self.assertEqual(loader.jet.shape, (30, 11))
            self.assertEqual(len(loader.pid_idx), 6)
            self.assertEqual(loader.charge_idx, 6)
            self.assertIn("10", utils.NPART_STATS)

            reverted = utils.revert_npart(np.array([0.0]), name="10")
            self.assertEqual(reverted.dtype, np.int32)
            self.assertAlmostEqual(int(reverted[0]), round(float(jets[:, -1].mean())), delta=1)

    def test_loader_rejects_mismatched_normalisation(self):
        particles, jets = make_synthetic_dataset(n_events=10, n_max=8, seed=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path, _ = write_h5_and_norm(tmpdir, particles, jets, bad_norm=True)
            with self.assertRaises(ValueError):
                utils.lhcHIDataLoader(h5_path, batch_size=4, rank=0, size=1)

    def test_preprocess_and_revert_pid_postprocessing(self):
        particles, jets = make_synthetic_dataset(n_events=20, n_max=10, seed=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path, _ = write_h5_and_norm(tmpdir, particles, jets)
            loader = utils.lhcHIDataLoader(h5_path, batch_size=8, rank=0, size=1)

            mask = particles[:, :, 2] != 0
            std_p = loader.preprocess(particles, mask)
            rng = np.random.default_rng(7)
            noisy = std_p.copy()
            # Include small values near 0 to verify sign thresholding avoids spurious 0 charge
            noisy[:, :, 6] = np.where(mask, np.where(particles[:, :, 6] > 0, 0.15, -0.20), 0.0)
            noisy[:, :, 7:13] += rng.normal(0.0, 0.05, size=noisy[:, :, 7:13].shape)
            noisy *= mask[:, :, None]

            reverted = loader.revert_preprocess(noisy, mask)
            self.assertTrue(np.all(reverted[~mask] == 0.0))
            pid_real = reverted[mask][:, 7:13]
            self.assertTrue(np.all(np.isin(pid_real, [0.0, 1.0])))
            self.assertTrue(np.all(pid_real.sum(axis=-1) == 1.0))
            charge_real = reverted[mask][:, 6]
            self.assertTrue(np.all(np.isin(charge_real, [-1.0, 1.0])))

    def test_revert_preprocess_jet_rounds_and_clips_integers(self):
        particles, jets = make_synthetic_dataset(n_events=15, n_max=10, seed=6)
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path, _ = write_h5_and_norm(tmpdir, particles, jets)
            loader = utils.lhcHIDataLoader(h5_path, batch_size=8, rank=0, size=1)

            std_jet = loader.preprocess_jet(jets)
            noisy_jet = std_jet.copy()
            # Force strongly negative standardized value on n_coll to verify clipping at 0
            noisy_jet[0, JET_NAMES.index("n_coll")] = -100.0
            noisy_jet[1:, :] += 0.13

            reverted_jet = loader.revert_preprocess_jet(noisy_jet)
            for col_name in ("n_coll", "n_part", "n_particles"):
                idx = JET_NAMES.index(col_name)
                vals = reverted_jet[:, idx]
                self.assertTrue(np.all(vals >= 0.0))
                self.assertTrue(np.all(vals == np.rint(vals)))

    def test_revert_npart_raises_for_unknown_length(self):
        with self.assertRaises(KeyError):
            utils.revert_npart(np.array([0.0]), name="999999")


class TestValidationAndMetricsIO(unittest.TestCase):
    def test_make_binning_integer_and_continuous(self):
        int_vals = np.array([-1, -1, 1, 1, 1], dtype=np.float32)
        int_bins = vl.make_binning(int_vals, integer=True, nbins=50)
        self.assertTrue(np.allclose(np.diff(int_bins), 1.0))

        cont_vals = np.linspace(1.0, 10.0, 200)
        cont_bins = vl.make_binning(cont_vals, integer=False, nbins=25)
        self.assertEqual(len(cont_bins), 26)

    def test_run_extended_validation_hook_io(self):
        truth_p, truth_j = make_synthetic_dataset(n_events=80, n_max=10, seed=4)
        gen_p, gen_j = make_synthetic_dataset(n_events=40, n_max=10, seed=5)
        with tempfile.TemporaryDirectory() as tmpdir:
            flags = SimpleNamespace(
                plot_folder=tmpdir,
                cent_var=None,
                cent_low_is_central=False,
                ext_paired=False,
                ext_metrics=False,
                classifier=False,
                n_boot=2,
                fpd_backend="local",
            )
            vl.run_extended_validation(
                flags, "unit_test", truth_j, gen_j, truth_p, gen_p, PART_NAMES, JET_NAMES
            )
            npz_path = os.path.join(tmpdir, "unit_test_valctx.npz")
            self.assertTrue(os.path.isfile(npz_path))
            ctx = ml.load_context_npz(npz_path)
            self.assertEqual(len(ctx["A"]), 40)
            self.assertEqual(len(ctx["B"]), 40)
            self.assertEqual(len(ctx["gen"]), 40)

    def test_sample_validation_and_mask_species(self):
        particles, jets = make_synthetic_dataset(n_events=15, n_max=10, seed=5)
        mask = particles[:, :, 2] != 0
        s = ml.Sample(particles, jets, PART_NAMES, JET_NAMES, mask=mask)
        self.assertTrue(np.all(s.species[~mask] == -1))
        self.assertTrue(np.all(s.species[mask] >= 0))

        with self.assertRaises(ValueError):
            ml.Sample(particles, jets, PART_NAMES[:-1], JET_NAMES, mask=mask)

    def test_context_npz_roundtrip_and_run_metrics_json_io(self):
        truth_p, truth_j = make_synthetic_dataset(n_events=160, n_max=12, seed=10)
        gen_p, gen_j = make_synthetic_dataset(n_events=80, n_max=12, seed=11)

        t_mask = truth_p[:, :, 2] != 0
        g_mask = gen_p[:, :, 2] != 0
        pid_names = [n for n in PART_NAMES if n.startswith("is_")]

        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = ml.build_context(
                truth_p, truth_j, gen_p, gen_j, PART_NAMES, JET_NAMES,
                truth_mask=t_mask, gen_mask=g_mask, pid_names=pid_names,
            )
            npz_path = os.path.join(tmpdir, "test_valctx.npz")
            ml.save_context_npz(ctx, npz_path)
            self.assertTrue(os.path.isfile(npz_path))

            reloaded = ml.load_context_npz(npz_path)
            self.assertEqual(len(reloaded["A"]), 80)
            self.assertEqual(len(reloaded["B"]), 80)
            self.assertEqual(len(reloaded["gen"]), 80)
            self.assertTrue(np.array_equal(reloaded["A"].mask, ctx["A"].mask))
            self.assertTrue(np.allclose(reloaded["gen"].evt, ctx["gen"].evt))

            out_json = os.path.join(tmpdir, "test_ext_metrics.json")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ml.run_metrics(reloaded, out_json, n_boot=2)

            self.assertTrue(os.path.isfile(out_json))
            with open(out_json) as f:
                raw_text = f.read()
                parsed = json.loads(raw_text)

            self.assertEqual(parsed["n_events"], 80)
            for key in ("event", "particle", "pid", "fpd_kpd"):
                self.assertIn(key, parsed)
                self.assertIn(key, res)
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
