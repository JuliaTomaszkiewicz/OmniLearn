"""
Preprocess reconstruction-level ALICE O2 trees (O2omnirecoevent / O2omnirecotrack)
into the HDF5 format.

Differences from the generator-level data:
  - Particles are reconstructed tracks. By default ONLY the pT and eta cuts are applied,
    so tracks without ITS, TPC and/or TOF, secondaries and fakes are all kept.
    --quality_cuts switches on a global-track-like ITS-TPC selection (see quality_cuts).
  - The default pT range is 0.15-30 GeV/c. The upper cut removes tracks with a badly wrong
    reconstructed pT (up to 10^4 GeV/c and more), which would dominate the normalisation.
    The TPC dE/dx separates species at low pT, so the lower cut is set to 0.15 GeV/c, not 
    1.0 GeV/c as in the generator-level data.
  - pT, eta, phi and charge are the RECONSTRUCTED values.
  - fMcPdgCode (and the species columns of --pid) is the MC truth of the matched particle.
    It is a truth label, not a detector PID. It will not be used for generation, only validation.
  - b, n_coll, n_part are the MC truth of the matched generated collision -- for validation purposes only.
  - Only the best reconstructed vertex of each generated collision is kept (fIsBest),
    so a split vertex cannot put one collision into two of the train/test/val splits.
  - Events without an FV0A amplitude (fAmpFV0A is NaN) are dropped with all their tracks.

Output: two datasets per file (column names: attributes part_names / jet_names, normalisation.json).
Together they hold every column of the two reco trees except the fIndex* row numbers.
  particle : (N_events, N_max, F)  kinematics (and charge, is_* with --pid) as in preprocess.py,
             then all other track columns
  jet      : (N_events, F)  as in preprocess.py, then all other event columns; n_particles stays last
The added columns keep their ROOT names and order.

  - Values are copied as they are, including the ROOT placeholders of missing detectors: NaN for
    fTPCSignal, fTPCChi2NCl, fITSChi2NCl, fTOFSignal, fLength; 0 for the TPC cluster counts and ITS
    cluster sizes; fITSChi2NCl = -996 for some tracks that do have ITS.
  - Padding is 0 in every column: the particle mask is eta_rel != 0.
  - is_* and fMc* are MC truth, NOT training inputs. fMcPdgCode is float32: exact except for nuclei
    (codes above 10^9), where e.g. deuteron and triton become the same number.
  - normalisation.json: plain mean/std of all training tracks, ignoring NaN. Placeholders and outliers
    are included, so check a column before using its constants. UNSCALED columns have mean 0, std 1.
  - lhcHIDataLoader feeds every column to the model, so it must not be used with these files.

The DF_* directories are read a few at a time and appended to the h5 files, so the memory does not
grow with the number of ROOT files. Each event is assigned to train/test/val by a random number that
depends only on --seed, its DF_* name and its row there: adding ROOT files or changing the cuts never
moves an event to another split. The split fractions are therefore only approximate.

Usage:
  python -m hi_omnilearn.data.preprocess_reco \
      --files "data/run_pbpb_reco_batch_*/AnalysisResults_trees.root" \
      --out_dir /path/to/PbPb_reco_data [--pid] [--pt_min 0.15]
"""

import argparse
import glob
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
import uproot

from .preprocess import ETA_ABS_CUT, JET_NAMES, compute_features

# Lower than the generator-level PT_MIN_CUT (1.0): the TPC dE/dx separates species at low pT
RECO_PT_MIN_CUT = 0.15
RECO_PT_MAX_CUT = 30.0

EVENT_TREE_NAME = "O2omnirecoevent"
TRACK_TREE_NAME = "O2omnirecotrack"

# reco tree name -> name expected by preprocess.compute_features
EVENT_RENAME = {"fMcImpactParameter": "fImpactParameter", 
                "fMcNColl": "fNColl",
                "fMcNPartProj": "fNPartProj", 
                "fMcNPartTarg": "fNPartTarg"}
TRACK_RENAME = {"fPt": "fPt", 
                "fEta": "fEta", 
                "fPhi": "fPhi", 
                "fSign": "fCharge", 
                "fMcPdgCode": "fPdgCode"}

SPLITS = ["train", "test", "val"]
TRACKS_PER_CHUNK = 1000   # h5 chunk size

# already stored by compute_features (phi, pT, eta, b, n_coll)
STORED = ["fPt", "fEta", "fPhi", "fMcImpactParameter", "fMcNColl"]
# flags, signs and codes: not normalised
UNSCALED = ["fHasITS", "fHasTPC", "fHasTOF", "fMcPdgCode", "fSign", "fIsPVContributor", "fMcCharge", "fMcIsPhysicalPrimary"]


def track_cuts(t, pt_min=RECO_PT_MIN_CUT, eta_max=ETA_ABS_CUT, pt_max=RECO_PT_MAX_CUT):
    """The default selection, {label: boolean mask}: kinematics only."""
    return {
        f"|eta| <= {eta_max}": t["fEta"].abs() <= eta_max,
        f"pT >= {pt_min}": t["fPt"] >= pt_min,
        f"pT <= {pt_max}": t["fPt"] <= pt_max,
    }


def quality_cuts(t):
    """Optional (--quality_cuts) global-track-like ITS-TPC selection, {label: boolean mask}.

    Rejects every track without ITS or TPC. The inner-barrel hit also removes tracks
    with the sentinel fITSChi2NCl = -996. NaN values fail their cut.
    """
    inner_barrel = (t["fITSClsSizeL0"] > 0) | (t["fITSClsSizeL1"] > 0) | (t["fITSClsSizeL2"] > 0)
    return {
        "ITS and TPC": (t["fHasITS"] == 1) & (t["fHasTPC"] == 1),
        "TPC crossed rows >= 70": t["fTPCNClsCrossedRows"] >= 70,
        "crossed/findable >= 0.8": t["fTPCNClsCrossedRows"] >= 0.8 * t["fTPCNClsFindable"],
        "TPC chi2/cls < 4": t["fTPCChi2NCl"] < 4,
        "ITS chi2/cls < 36": t["fITSChi2NCl"] < 36,
        "ITS inner-barrel hit": inner_barrel,
        "|DCAz| < 2 cm": t["fDcaZ"].abs() < 2.0,
        "|DCAxy| < f(pT)": t["fDcaXY"].abs() < 0.0105 + 0.0350 / t["fPt"] ** 1.1,
    }


def df_names(root_file):
    """Sorted names of the DF_* directories that hold both reco trees."""
    names = sorted({k.split(";")[0] for k in root_file.keys(recursive=False) if k.startswith("DF_")})
    need = {EVENT_TREE_NAME, TRACK_TREE_NAME}
    return [n for n in names if need <= {k.split(";")[0] for k in root_file[n].keys()}]


def split_of_events(name, n, fractions, seed):
    """Split number (index in SPLITS) of each of the n events of a DF_* directory."""
    x = np.random.default_rng([seed, int(name.split("_")[1])]).random(n)
    return np.searchsorted(np.cumsum(fractions)[:-1], x, side="right")


def add_columns(df, source):
    """Attach the remaining ROOT columns of source, which has the same rows, to df; returns (df, new names)."""
    cols = [c for c in source if c not in STORED + ["evt"] and not c.startswith("fIndex")]
    return pd.concat([df, source[cols].set_index(df.index)], axis=1), cols


def column_sums(x):
    """Per column: number of values that are not NaN, their sum and their sum of squares."""
    x = x.astype(np.float64)
    return np.array([np.isfinite(x).sum(axis=0), np.nansum(x, axis=0), np.nansum(x ** 2, axis=0)])


def process_df(job):
    """Read one DF_* directory and compute everything that is stored for it."""
    filepath, name, args = job
    with uproot.open(filepath) as f:
        ev = f[name][EVENT_TREE_NAME].arrays(library="pd")
        t = f[name][TRACK_TREE_NAME].arrays(library="pd").rename(columns={"fIndexOmniRecoEvents": "evt"})
    ev["evt"] = np.arange(len(ev))
    split = split_of_events(name, len(ev), args.split, args.seed)
    best, has_fv0a = ev["fIsBest"] == 1, ev["fAmpFV0A"].notna()
    count = {"events in the ROOT files": len(ev), "dropped: split vertex": int((~best).sum()),
             "dropped: no fAmpFV0A": int((best & ~has_fv0a).sum()), "tracks in the ROOT files": len(t)}
    ev = ev[best & has_fv0a]

    keep = t["evt"].isin(ev["evt"])
    cuts = track_cuts(t, args.pt_min, args.eta_max, args.pt_max)
    if args.quality_cuts:
        cuts.update(quality_cuts(t))
    for mask in cuts.values():
        keep &= mask
    t = t[keep]
    n = t.groupby("evt").size()
    good = n.index[n >= args.min_particles]
    count[f"dropped: fewer than {args.min_particles} selected tracks"] = len(ev) - len(good)
    if len(good) == 0:
        return count, None
    # tracks sorted by event, in the order that compute_features gives them
    t = t[t["evt"].isin(good)].sort_values("evt", kind="stable")

    ev_out, rows_df, feat_cols = compute_features(
        ev.rename(columns=EVENT_RENAME), t[["evt", *TRACK_RENAME]].rename(columns=TRACK_RENAME),
        min_particles=args.min_particles, use_pid=args.pid)
    if not np.array_equal(t["fPt"].to_numpy(), rows_df["pT"].to_numpy()):
        raise RuntimeError("track order changed in compute_features; cannot attach the other columns")
    rows_df, new = add_columns(rows_df, t)
    feat_cols = feat_cols + new
    ev_out, new = add_columns(ev_out, ev.set_index("evt").loc[ev_out["evt"]])
    jet_cols = JET_NAMES[:-1] + new + JET_NAMES[-1:]   # n_particles stays last

    part = rows_df[feat_cols].to_numpy(dtype=np.float32)
    jet = ev_out[jet_cols].to_numpy(dtype=np.float32)
    split = split[ev_out["evt"]]
    n = ev_out["n_particles"].to_numpy()
    train = split == 0
    return count, {"part_names": feat_cols, "jet_names": jet_cols, "part": part, "jet": jet, "n": n, "split": split,
                   "part_sums": column_sums(part[np.repeat(train, n)]), "jet_sums": column_sums(jet[train])}


def append_events(f, part, jet, n, part_names, jet_names):
    """Append events to an open h5 file. part holds their tracks one event after the other."""
    if "particle" not in f:
        # unwritten parts of a dataset read as 0, which is the padding
        f.create_dataset("particle", (0, 0, part.shape[1]), maxshape=(None, None, part.shape[1]), dtype="float32",
                         chunks=(1, TRACKS_PER_CHUNK, part.shape[1]), compression="lzf")
        f.create_dataset("jet", (0, jet.shape[1]), maxshape=(None, jet.shape[1]), dtype="float32")
        f.attrs["part_names"], f.attrs["jet_names"] = part_names, jet_names
    first, n_max = f["particle"].shape[:2]
    f["particle"].resize((first + len(n), max(n_max, n.max()), part.shape[1]))
    f["jet"].resize(first + len(n), axis=0)
    f["jet"][first:] = jet
    for i, tracks in enumerate(np.split(part, np.cumsum(n)[:-1])):
        f["particle"][first + i, :len(tracks)] = tracks


def mean_std(sums, names):
    """Mean and std from column_sums, as lists; UNSCALED columns get 0 and 1."""
    mean, std = [], []
    for name, (n, s1, s2) in zip(names, sums.T):
        m = s1 / n if n else 0.0
        v = (s2 / n - m ** 2) * n / (n - 1) if n > 1 else 0.0
        scaled = name not in UNSCALED and name != "charge" and not name.startswith("is_")
        mean.append(float(m) if scaled else 0.0)
        std.append(float(np.sqrt(v)) if scaled and v > 0 else 1.0)
    return mean, std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=["data/run_pbpb_reco_batch_*/AnalysisResults_trees.root"])
    p.add_argument("--out_dir", required=True, help="folder passed as --folder to the training")
    p.add_argument("--pt_min", type=float, default=RECO_PT_MIN_CUT)
    p.add_argument("--pt_max", type=float, default=RECO_PT_MAX_CUT)
    p.add_argument("--eta_max", type=float, default=ETA_ABS_CUT)
    p.add_argument("--quality_cuts", action="store_true",
                   help="keep only good ITS-TPC tracks (off by default: tracks with missing detectors are kept)")
    p.add_argument("--pid", action="store_true", help="append charge + one-hot species (MC truth labels)")
    p.add_argument("--min_particles", type=int, default=2)
    p.add_argument("--split", type=float, nargs=3, default=[0.70, 0.15, 0.15], help="train test val fractions (approximate)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4, help="processes used for reading")
    args = p.parse_args()

    files = sorted({f for pat in args.files for f in glob.glob(pat)})
    if not files:
        raise SystemExit(f"No files found for {args.files}")

    jobs = []
    for path in files:
        with uproot.open(path) as f:
            names = df_names(f)
        print(f"{path}: {len(names)} DF directories")
        jobs += [(path, name, args) for name in names]

    out = os.path.join(args.out_dir, "lhcHI")
    os.makedirs(out, exist_ok=True)
    h5 = [h5py.File(os.path.join(out, f"{name}_lhcHI.h5"), "w") for name in SPLITS]
    count, part_sums, jet_sums, names, step = Counter(), 0, 0, None, 8 * args.workers
    with ProcessPoolExecutor(args.workers) as pool:
        for start in range(0, len(jobs), step):   # in steps, so finished results cannot pile up in memory
            for c, d in pool.map(process_df, jobs[start:start + step]):
                count.update(c)
                if d is None:
                    continue
                names = names or (d["part_names"], d["jet_names"])
                if names != (d["part_names"], d["jet_names"]):
                    raise RuntimeError("the ROOT files do not all have the same columns")
                part_sums, jet_sums = part_sums + d["part_sums"], jet_sums + d["jet_sums"]
                for i, f in enumerate(h5):
                    ev = d["split"] == i
                    if ev.any():
                        append_events(f, d["part"][np.repeat(ev, d["n"])], d["jet"][ev], d["n"][ev], *names)
            print(f"{min(start + step, len(jobs))}/{len(jobs)} DF directories done", flush=True)
    if not all("particle" in f for f in h5):
        raise SystemExit("At least one split has no events")

    n_max = max(f["particle"].shape[1] for f in h5)
    for name, f in zip(SPLITS, h5):
        f["particle"].resize(n_max, axis=1)   # same padded length in all splits
        count[f"tracks in {name}"] = int(f["jet"][:, -1].sum(dtype=np.float64))
        print(f"{name}: particle {f['particle'].shape}, jet {f['jet'].shape}")
        f.close()
    for what, k in count.items():
        print(f"  {what}: {k}")

    mean_part, std_part = mean_std(part_sums, names[0])
    mean_jet, std_jet = mean_std(jet_sums, names[1])
    norm = {"part_names": names[0], "mean_part": mean_part, "std_part": std_part,
            "jet_names": names[1], "mean_jet": mean_jet, "std_jet": std_jet,
            "revert_npart": {"key": str(n_max), "mean": mean_jet[-1], "std": std_jet[-1]}}
    with open(os.path.join(out, "normalisation.json"), "w") as f:
        json.dump(norm, f, indent=2)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
