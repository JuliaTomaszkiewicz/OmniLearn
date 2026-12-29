"""
Preprocess ALICE O2 heavy-ion generator trees (O2omnigenevent / O2omnigenpart)
into the HDF5 format read by hi_omnilearn.data.loader.lhcHIDataLoader.

Output: <out_dir>/lhcHI/{train,test,val}_lhcHI.h5, each with
  particle : float32 (N_events, N_max, F), zero-padded, particles sorted by pT (descending)
             F = 6 kinematic features  [phi_rel, pT_rel, eta_rel, pT, eta, phi]
             (+ with --pid: charge, then one-hot species, see SPECIES below)
  jet      : float32 (N_events, 11) event features, in the order the loader expects:
             [mean_pT, sum_pT, Qx, Qy, mean_eta, ep_angle, b, n_coll, n_part, mean_phi, n_particles]
  pdg      : int32 (N_events, N_max) raw PDG codes (0 = padding). Not read by the loader;
             kept for evaluation (e.g. per-species plots).
plus <out_dir>/lhcHI/normalisation.json, read automatically by the loader.

File roles in the existing scripts:
  train_lhcHI.h5 -> training (hi_omnilearn.train)
  test_lhcHI.h5  -> validation during training (hi_omnilearn.train)
  val_lhcHI.h5   -> generation / evaluation (hi_omnilearn.evaluate)

Feature definitions (matching the existing heavy-ion setup):
  phi_rel = phi - <phi>, wrapped to [-pi, pi)
  pT_rel  = log(pT / <pT>)
  eta_rel = eta - <eta>
  Qx, Qy  = sum_i pT_i * cos(2 phi_i), sum_i pT_i * sin(2 phi_i)   (as in PET_lhcHI.psi2_loss_from_x0)
  ep_angle in [-pi/2, pi/2)
  n_part  = fNPartProj + fNPartTarg
  n_particles = number of particles stored for the event (after cuts and --max_part)
All event features are computed from the particles that are actually stored.

Usage:
  python -m hi_omnilearn.data.preprocess --files "data/run_oo_batch_*/AnalysisResults_trees.root" \
      --out_dir /path/to/OO_data [--pid] [--max_part 5000] [--no_cuts]
"""

import os
import glob
import json
import argparse
import numpy as np
import pandas as pd


PT_MIN_CUT = 1.0
ETA_ABS_CUT = 0.9

EVENT_TREE_NAME = "O2omnigenevent"
PART_TREE_NAME = "O2omnigenpart"
EVENT_COLS = ["fImpactParameter", "fReactionPlane", "fNColl", "fNPartProj", "fNPartTarg", "fPosZ", "fNParticles"]
PART_COLS = ["fIndexOmniGenEvents", "fPt", "fEta", "fPhi", "fPdgCode", "fCharge"]

KIN_NAMES = ["phi_rel", "pT_rel", "eta_rel", "pT", "eta", "phi"]
JET_NAMES = ["e_pT", "sum_pT", "Qx", "Qy", "eta_jet", "ep_angle", "b", "n_coll", "n_part", "e_phi", "n_particles"]

# One-hot species, matched on |PDG code| (particle and antiparticle share a flag;
# the charge column distinguishes them). Everything not listed goes to "other",
# so every real particle has exactly one flag set.
SPECIES = {
    "pion": [211],
    "kaon": [321],
    "proton": [2212],
    "electron": [11],
    "muon": [13],
}
SPECIES_NAMES = list(SPECIES) + ["other"]

# Names for the exact-PDG-code census in summary() (carried over from the old eda.py).
PDG_NAMES = {
    211: "pi+", -211: "pi-", 111: "pi0", 321: "K+", -321: "K-",
    2212: "proton", -2212: "antiproton", 2112: "neutron", -2112: "antineutron",
    11: "e-", -11: "e+", 13: "mu-", -13: "mu+", 22: "gamma",
}

# Column 2 (eta_rel) is used by the loader to build the mask (X[:, :, 2] != 0).
# A real particle with eta_rel exactly 0 (always the case for single-particle events)
# would be treated as padding, so exact zeros are nudged by this amount.
MASK_EPS = 1e-6


def wrap_angle(x, period):
    """Wrap angles to [-period/2, period/2)."""
    return (x + period / 2) % period - period / 2


# ----------------------------------------------------------------------------
# Reading AO2D files 
# ----------------------------------------------------------------------------
def read_trees(filepaths, apply_cuts, pt_min, eta_max, charged_only):
    """Read all DF_* directories into one event table and one particle table
    with a global event index ('evt'). Also returns the raw per-event
    multiplicity (fNParticles as generated, before any cuts) for the summary."""
    import uproot

    ev_list, pt_list, mult_raw = [], [], []
    offset = 0
    n_raw = 0
    for filepath in filepaths:
        print(f"Reading {filepath}")
        with uproot.open(filepath) as root_file:
            df_keys = sorted({k.split(";")[0] for k in root_file.keys() if k.startswith("DF_")})
            for df_key in df_keys:
                df_dir = root_file[df_key]
                dir_keys = {k.split(";")[0] for k in df_dir.keys()}
                if EVENT_TREE_NAME not in dir_keys or PART_TREE_NAME not in dir_keys:
                    continue
                ev = df_dir[EVENT_TREE_NAME].arrays(EVENT_COLS, library="pd")
                pt = df_dir[PART_TREE_NAME].arrays(PART_COLS, library="pd")
                n_ev = len(ev)
                n_raw += len(pt)
                mult_raw.append(ev["fNParticles"].copy())

                if apply_cuts:
                    keep = (pt["fPt"] >= pt_min) & (pt["fEta"].abs() <= eta_max)
                    if charged_only:
                        keep &= pt["fCharge"].abs() == 1
                    pt = pt[keep]

                # the particle index is local to each DF_ directory -> make it global
                local = pt["fIndexOmniGenEvents"].to_numpy()
                ok = (local >= 0) & (local < n_ev)
                pt = pt[ok].copy()
                pt["evt"] = local[ok] + offset
                ev = ev.copy()
                ev["evt"] = np.arange(n_ev) + offset
                # per-event count of surviving particles (all events, incl. those
                # later dropped by --min_particles), for the before/after summary
                ev["fNParticles_after"] = np.bincount(local[ok], minlength=n_ev).astype(np.int32)
                offset += n_ev

                ev_list.append(ev)
                pt_list.append(pt.drop(columns=["fIndexOmniGenEvents"]))

    ev_df = pd.concat(ev_list, ignore_index=True)
    pt_df = pd.concat(pt_list, ignore_index=True)
    print(f"Read {len(ev_df)} events; particles before cuts: {n_raw}, after cuts: {len(pt_df)}")
    return ev_df, pt_df, pd.concat(mult_raw, ignore_index=True)


# ----------------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------------
def compute_features(ev_df, pt_df, max_part=None, min_particles=2, use_pid=False):
    """Return (ev_out, pt_out, feat_cols):
       ev_out : DataFrame, one row per kept event, columns JET_NAMES (+ 'evt')
       pt_out : DataFrame, one row per stored particle, with 'row' (event row in ev_out),
                'slot' (position in the padded array), 'fPdgCode' and the feature columns
    """
    pt = pt_df.sort_values("evt", kind="stable").copy()
    pt["slot"] = pt.groupby("evt").cumcount()

    counts = pt.groupby("evt").size()
    good_evts = counts.index[counts >= min_particles]   # with enough particles
    pt = pt[pt["evt"].isin(good_evts)]
    ev = ev_df[ev_df["evt"].isin(good_evts)].sort_values("evt").reset_index(drop=True)
    ev["row"] = np.arange(len(ev))
    pt = pt.merge(ev[["evt", "row"]], on="evt", how="inner")

    # --- event-level quantities from the stored particles; their use is described in Rita's paper 
    pt["_c2"] = pt["fPt"] * np.cos(2 * pt["fPhi"])
    pt["_s2"] = pt["fPt"] * np.sin(2 * pt["fPhi"])
    g = pt.groupby("row")
    agg = pd.DataFrame({
        "e_pT": g["fPt"].mean(),
        "sum_pT": g["fPt"].sum(),
        "Qx": g["_c2"].sum(),
        "Qy": g["_s2"].sum(),
        "eta_jet": g["fEta"].mean(),
        "e_phi": g["fPhi"].mean(),
        "n_particles": g.size(),
    }).reindex(ev["row"])

    ep = 0.5 * np.arctan2(agg["Qy"].to_numpy(), agg["Qx"].to_numpy())

    ev_out = pd.DataFrame({
        "e_pT": agg["e_pT"].to_numpy(),
        "sum_pT": agg["sum_pT"].to_numpy(),
        "Qx": agg["Qx"].to_numpy(),
        "Qy": agg["Qy"].to_numpy(),
        "eta_jet": agg["eta_jet"].to_numpy(),
        "ep_angle": ep,
        "b": ev["fImpactParameter"].to_numpy(),
        "n_coll": ev["fNColl"].to_numpy(),
        "n_part": (ev["fNPartProj"] + ev["fNPartTarg"]).to_numpy(),
        "e_phi": agg["e_phi"].to_numpy(),
        "n_particles": agg["n_particles"].to_numpy(),
        "evt": ev["evt"].to_numpy(),
    })

    # --- particle-level features (relative to the event means)
    pt = pt.merge(ev_out[["e_pT", "eta_jet", "e_phi"]].assign(row=np.arange(len(ev_out))), on="row")
    pt["phi_rel"] = wrap_angle(pt["fPhi"] - pt["e_phi"], 2 * np.pi)
    pt["pT_rel"] = np.log(pt["fPt"] / pt["e_pT"])
    pt["eta_rel"] = pt["fEta"] - pt["eta_jet"]
    pt.loc[pt["eta_rel"] == 0, "eta_rel"] = MASK_EPS
    pt["pT"] = pt["fPt"]
    pt["eta"] = pt["fEta"]
    pt["phi"] = pt["fPhi"]
    feat_cols = list(KIN_NAMES)

    if use_pid:
        pt["charge"] = pt["fCharge"].astype(np.float32)
        absid = pt["fPdgCode"].abs()
        listed = np.zeros(len(pt), dtype=bool)
        for name, codes in SPECIES.items():
            pt[f"is_{name}"] = absid.isin(codes).astype(np.float32)
            listed |= absid.isin(codes).to_numpy()
        pt["is_other"] = (~listed).astype(np.float32)
        feat_cols += ["charge"] + [f"is_{n}" for n in SPECIES_NAMES]

    return ev_out, pt[["row", "slot", "fPdgCode"] + feat_cols], feat_cols


def pad_events(pt_rows, rows, n_max, feat_cols):
    """Build the zero-padded particle array and PDG array for the given event rows."""
    local = {r: i for i, r in enumerate(rows)}
    sub = pt_rows[pt_rows["row"].isin(rows)]
    ii = sub["row"].map(local).to_numpy()
    jj = sub["slot"].to_numpy()
    X = np.zeros((len(rows), n_max, len(feat_cols)), dtype=np.float32)
    P = np.zeros((len(rows), n_max), dtype=np.int32)
    X[ii, jj] = sub[feat_cols].to_numpy(dtype=np.float32)
    P[ii, jj] = sub["fPdgCode"].to_numpy(dtype=np.int32)
    return X, P


def normalisation(ev_out, pt_rows, train_rows, feat_cols):
    """Mean/std on the training split. One-hot and charge columns keep mean 0, std 1
    (as in the EIC loader), so they stay exactly 0/1 and +-1."""
    tr = pt_rows[pt_rows["row"].isin(train_rows)]
    mean_part, std_part = [], []
    for c in feat_cols:
        if c == "charge" or c.startswith("is_"):
            mean_part.append(0.0); std_part.append(1.0)
        else:
            s = float(tr[c].std())
            mean_part.append(float(tr[c].mean())); std_part.append(s if s > 0 else 1.0)
    ev_tr = ev_out.iloc[train_rows]
    mean_jet = [float(ev_tr[c].mean()) for c in JET_NAMES]
    std_jet = [float(ev_tr[c].std()) if ev_tr[c].std() > 0 else 1.0 for c in JET_NAMES]
    return {
        "part_names": feat_cols, "mean_part": mean_part, "std_part": std_part,
        "jet_names": JET_NAMES, "mean_jet": mean_jet, "std_jet": std_jet,
    }


# ----------------------------------------------------------------------------
# Writing the hdf5 file; utils.lhcHIDataLoader will later load it to memory
# In the written file, features are NOT normalised. Normalisation happens at loading.
# ----------------------------------------------------------------------------
def write_split(path, ev_out, pt_rows, rows, n_max, feat_cols, chunk=500):
    import h5py

    n = len(rows)
    with h5py.File(path, "w") as f:
        dX = f.create_dataset("particle", (n, n_max, len(feat_cols)), dtype="float32",
                              chunks=(1, n_max, len(feat_cols)), compression="lzf")
        dP = f.create_dataset("pdg", (n, n_max), dtype="int32", chunks=(1, n_max), compression="lzf")
        f.create_dataset("jet", data=ev_out.iloc[rows][JET_NAMES].to_numpy(dtype=np.float32))
        for s in range(0, n, chunk):
            X, P = pad_events(pt_rows, rows[s:s + chunk], n_max, feat_cols)
            dX[s:s + len(X)] = X
            dP[s:s + len(P)] = P
        f.attrs["part_names"] = feat_cols
        f.attrs["jet_names"] = JET_NAMES
    print(f"Wrote {path}: {n} events, particle array {(n, n_max, len(feat_cols))}")


def summary(ev_df, ev_out, pt_rows, use_pid, mult_raw):
    """Print a dataset summary of what was read and what goes into the .h5 files.
    Centrality classes mirror validation.metrics (cent_var='mult',
    cent_edges=(0, 10, 30, 50, 100), class 0 = most central)."""
    print("\n" + "=" * 70)
    print(f"Events kept: {len(ev_out)}, particles stored: {len(pt_rows)}")

    # --- counts: read vs after cuts vs stored in the .h5
    n_ev_after = int((ev_df["fNParticles_after"] > 0).sum())
    p_before = int(mult_raw.sum())
    p_after = int(ev_df["fNParticles_after"].sum())
    p_stored = len(pt_rows)
    if p_before:
        print(f"Events: read {len(ev_df)}, with particles after cuts {n_ev_after}, "
              f"kept (>= --min_particles) {len(ev_out)}")
        print(f"Particles: before cuts {p_before}, after cuts {p_after} "
              f"({100.0 * p_after / p_before:.2f}%), stored {p_stored} "
              f"({100.0 * p_stored / p_before:.2f}% of before)")

    # --- per-event multiplicity before vs after cuts (all read events)
    stats_cols = ["mean", "std", "min", "25%", "50%", "75%", "max"]
    mult_table = pd.DataFrame({
        "before cuts": mult_raw.describe(),
        "after cuts": ev_df["fNParticles_after"].describe(),
    }).T[stats_cols].round(2)
    print("\n--- Multiplicity per event: before vs after cuts ---")
    print(mult_table.to_string())

    # --- stored particles by exact PDG code
    total = len(pt_rows)
    pdg_counts = pt_rows["fPdgCode"].value_counts().head(15)
    census = pd.DataFrame({
        "PDG code": pdg_counts.index.astype(int),
        "name": [PDG_NAMES.get(int(c), "other/nucleus") for c in pdg_counts.index],
        "count": pdg_counts.to_numpy(),
        "share [%]": (100.0 * pdg_counts.to_numpy() / total).round(2) if total else 0.0,
    })
    print("\n--- Stored particles by PDG code (top 15) ---")
    print(census.to_string(index=False))

    # --- stored particles in pT bins
    pt_edges = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, np.inf]
    labels = [f"[{pt_edges[i]:g},{pt_edges[i + 1]:g})" for i in range(len(pt_edges) - 1)]
    counts = pd.cut(pt_rows["pT"], pt_edges, right=False, labels=labels).value_counts().reindex(labels)
    pt_table = pd.DataFrame({"count": counts.to_numpy(),
                             "share [%]": (100.0 * counts.to_numpy() / total).round(2) if total else 0.0},
                            index=counts.index)
    print("\n--- Stored particles in pT bins [GeV] ---")
    print(pt_table.to_string())

    # --- centrality classes: quantiles of the stored multiplicity, as in
    #     validation.metrics.centrality_labels (class 0 = most central)
    mult = ev_out["n_particles"].to_numpy()
    if len(mult):
        edges_pct = (0, 10, 30, 50, 100)
        ref_sorted = np.sort(mult)
        cdf = np.searchsorted(ref_sorted, mult, side="right") / len(ref_sorted)
        pct = 100.0 * (1.0 - cdf)      # high multiplicity = central = low percentile
        cls = np.searchsorted(np.asarray(edges_pct[1:-1], dtype=float), pct, side="right")
        ev_cls = pd.DataFrame({"mult": mult, "b": ev_out["b"].to_numpy(),
                               "n_part": ev_out["n_part"].to_numpy(), "cls": cls})
        g = ev_cls.groupby("cls")
        cent_table = pd.DataFrame({
            "events": g.size(),
            "mean b": g["b"].mean().round(2),
            "mean n_part": g["n_part"].mean().round(1),
            "particles stored": g["mult"].sum(),
        }).reindex(range(len(edges_pct) - 1), fill_value=0)
        cent_table.index = [f"{edges_pct[i]:d}-{edges_pct[i + 1]:d}%" for i in range(len(edges_pct) - 1)]
        print("\n--- Centrality classes (multiplicity quantiles, 0-10% = most central) ---")
        print(cent_table.to_string())

    print("\nMultiplicity (stored):",
          ev_out["n_particles"].describe()[["mean", "std", "min", "max"]].round(1).to_dict())
    if use_pid:
        shares = {n: round(100 * float(pt_rows[f"is_{n}"].mean()), 2) for n in SPECIES_NAMES}
        print("Species shares [%]:", shares)
    print("=" * 70 + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=["data/run_oo_batch_*/AnalysisResults_trees.root"])
    p.add_argument("--out_dir", required=True, help="folder passed as --folder to train_lhcHI.py")
    p.add_argument("--no_cuts", action="store_true", help="disable pT, eta and charge cuts")
    p.add_argument("--pt_min", type=float, default=PT_MIN_CUT)
    p.add_argument("--eta_max", type=float, default=ETA_ABS_CUT)
    p.add_argument("--all_charges", action="store_true", help="keep neutral particles too")
    p.add_argument("--pid", action="store_true", help="append charge + one-hot species columns")
    p.add_argument("--max_part", type=int, default=None, help="cap on particles per event (highest pT kept)")
    p.add_argument("--min_particles", type=int, default=2)
    p.add_argument("--split", type=float, nargs=3, default=[0.70, 0.15, 0.15], help="train test val fractions")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    files = sorted({f for pat in args.files for f in glob.glob(pat)})
    if not files:
        raise SystemExit(f"No files found for {args.files}")

    ev_df, pt_df, mult_raw = read_trees(files, not args.no_cuts, args.pt_min, args.eta_max,
                                        not args.all_charges)
    ev_out, pt_rows, feat_cols = compute_features(ev_df, pt_df, args.max_part, args.min_particles,
                                                  args.pid)
    summary(ev_df, ev_out, pt_rows, args.pid, mult_raw)

    n_max = int(ev_out["n_particles"].max())
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ev_out))
    n_tr = int(args.split[0] * len(perm))
    n_te = int(args.split[1] * len(perm))
    splits = {"train": np.sort(perm[:n_tr]), "test": np.sort(perm[n_tr:n_tr + n_te]),
              "val": np.sort(perm[n_tr + n_te:])}

    out = os.path.join(args.out_dir, "lhcHI")
    os.makedirs(out, exist_ok=True)
    for name, rows in splits.items():
        write_split(os.path.join(out, f"{name}_lhcHI.h5"), ev_out, pt_rows, rows, n_max, feat_cols)

    norm = normalisation(ev_out, pt_rows, splits["train"], feat_cols)
    i_n = JET_NAMES.index("n_particles")
    norm["revert_npart"] = {"key": str(n_max), "mean": norm["mean_jet"][i_n], "std": norm["std_jet"][i_n]}
    with open(os.path.join(out, "normalisation.json"), "w") as f:
        json.dump(norm, f, indent=2)

    print(f"Normalisation written to {os.path.join(out, 'normalisation.json')}")
    print(f"  particle features: {feat_cols}")
    print(f"  multiplicity (padded to {n_max}): mean {norm['revert_npart']['mean']:.5f}, "
          f"std {norm['revert_npart']['std']:.5f}")
    print("The loader reads this file automatically and passes it to the model; nothing to copy.")


if __name__ == "__main__":
    main()
