"""EDA of the reconstruction-level Pb-Pb trees: tables and one PNG per plot.

Every track plot is made for two selections (--tracks picks one of them):
  all     pT and eta cuts of preprocess_reco.track_cuts, as in the h5 files
  global  the same plus the global-track-like cuts of preprocess_reco.quality_cuts

Written to --out_dir:
  all/*.png, global/*.png   track plots, same names and color scales in both
  event_*.png               event plots that do not depend on the track selection
  summary.json              counts, cut flow, species, missing-detector groups, column lists
  feature_stats.csv         count, missing, mean, std, min, max per column (raw = before any cut)
  nan_counts.csv            NaN count of every column of every tree, before any cut
  missing_values.csv        what the TPC / ITS / TOF columns hold when the detector flag is 0,
                            and how many NaN / negative values they hold when it is 1

  python eda_reco.py --files ".../run_pbpb_reco_batch_*/AnalysisResults_trees.root" --out_dir eda_reco
"""
import argparse
import glob
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot
from matplotlib.colors import LogNorm

from hi_omnilearn.data.preprocess_reco import (
    EVENT_TREE_NAME, RECO_PT_MAX_CUT, RECO_PT_MIN_CUT, TRACK_TREE_NAME, df_names, quality_cuts, track_cuts,
)

TREES = [EVENT_TREE_NAME, TRACK_TREE_NAME, "O2omnigenevent", "O2omnigenpart"]
DETECTOR_COLS = {   # filled only when fHas<detector> is 1
    "TPC": ["fTPCNClsCrossedRows", "fTPCNClsFindable", "fTPCNClsFound", "fTPCNClsShared", "fTPCChi2NCl", "fTPCSignal"],
    "ITS": [f"fITSClsSizeL{i}" for i in range(7)] + ["fITSChi2NCl"],
    "TOF": ["fLength", "fTOFSignal"],
}
# missing-detector group = 1 (no ITS) + 2 (no TPC) + 4 (no TOF)
GROUPS = ["nothing missing", "only ITS missing", "only TPC missing", "ITS and TPC missing",
          "only TOF missing", "ITS and TOF missing", "TPC and TOF missing", "all missing"]
GROUP_COLORS = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#f47230", "#257de0", "#00b894", "#ec4647"]
BLUE, ORANGE = "#257de0", "#f47230"

PT = np.geomspace(RECO_PT_MIN_CUT, RECO_PT_MAX_CUT, 61)
PT_COARSE = np.geomspace(0.15, 15, 24)
DCA = np.linspace(-0.3, 0.3, 121)
RES = np.linspace(-1, 1, 2001)

# file name: (x column, x bins, y column or None, y bins, required detector or None)
HISTS = {
    "pt": ("fPt", PT, None, None, None),
    "eta": ("fEta", np.linspace(-0.9, 0.9, 37), None, None, None),
    "phi": ("fPhi", np.linspace(0, 2 * np.pi, 73), None, None, None),
    "tpc_signal": ("p", np.geomspace(0.15, 10, 121), "fTPCSignal", np.linspace(20, 200, 121), "TPC"),
    "tof_signal": ("fPt", PT, "tof_ns", np.linspace(10, 60, 151), "TOF"),
    **{f"its_layer{i}": ("fPt", PT, f"fITSClsSizeL{i}", np.arange(-0.5, 16), "ITS") for i in range(7)},
}
LABELS = {
    "fPt": "pT [GeV/c]", "fEta": "eta", "fPhi": "phi [rad]", "p": "p [GeV/c]", "fTPCSignal": "TPC dE/dx [a.u.]",
    "tof_ns": "TOF signal [ns]", **{f"fITSClsSizeL{i}": f"ITS layer {i} cluster size (0 = no cluster)" for i in range(7)},
}


def column_sums(df, level):
    """Additive per-column statistics; index columns and PDG codes have no meaningful mean."""
    x = df[[c for c in df if not c.startswith("fIndex") and "Pdg" not in c]].astype("float64")
    x = x.where(np.isfinite(x))
    return pd.DataFrame({"level": level, "count": len(x), "ok": x.count(), "sum": x.sum(), "sq": (x ** 2).sum(),
                         "min": x.min(), "max": x.max()}).rename_axis("column").reset_index()


def analyse_df(job):
    """Histograms (h), counts (n), column sums and events of one DF_* directory."""
    path, name = job
    with uproot.open(path) as f:
        d = f[name]
        n = Counter({("entries", tree): d[tree].num_entries for tree in TREES})
        dfs = {tree: d[tree].arrays(library="pd") for tree in TREES}
    n.update({("nan", tree, c): int(k) for tree, df in dfs.items() for c, k in df.isna().sum().items()})
    ev, t = dfs[EVENT_TREE_NAME], dfs[TRACK_TREE_NAME]
    stats, h = [column_sums(ev, "events"), column_sums(t, "raw")], {}

    for det, cols in DETECTOR_COLS.items():
        has = t[f"fHas{det}"] == 1
        for c in cols:
            for value, k in t.loc[~has, c].value_counts(dropna=False).items():
                n["values", det, c, 0, f"{value:g}"] += k
            n["values", det, c, 1, "nan"] += int(t.loc[has, c].isna().sum())
            n["values", det, c, 1, "< 0"] += int((t.loc[has, c] < 0).sum())

    masks, keep = {}, pd.Series(True, index=t.index)
    n["cut", "no cut"] = len(t)
    for sel, cuts in (("all", track_cuts(t)), ("global", quality_cuts(t))):
        for label, mask in cuts.items():
            keep = keep & mask
            n["cut", label] = int(keep.sum())
        masks[sel] = keep

    for sel, mask in masks.items():
        s = t[mask]
        stats.append(column_sums(s, sel))
        s = s.assign(p=s["fPt"] * np.cosh(s["fEta"]), tof_ns=s["fTOFSignal"] / 1000)
        for plot, (x, xbins, y, ybins, det) in HISTS.items():
            u = s[s[f"fHas{det}"] == 1] if det else s
            h[sel, plot] = np.histogram2d(u[x], u[y], [xbins, ybins])[0] if y else np.histogram(u[x], xbins)[0]
            n["plotted", sel, plot] = len(u)
        prim = s["fMcIsPhysicalPrimary"] == 1
        for kind, m in (("primary", prim), ("secondary", ~prim)):
            h[sel, f"dca_{kind}"] = np.histogram(s["fDcaXY"][m], DCA)[0]
            n["plotted", sel, f"dca_{kind}"] = int(m.sum())
        h[sel, "purity"] = np.array([np.histogram(x, PT_COARSE)[0] for x in (s["fPt"][prim], s["fPt"])])
        h[sel, "resolution"] = np.histogram2d(s["fMcPt"][prim], (s["fPt"] / s["fMcPt"] - 1)[prim].clip(-1, 1),
                                              [PT_COARSE, RES])[0]
        ev[f"n_{sel}"] = np.bincount(s["fIndexOmniRecoEvents"], minlength=len(ev))
        group = (s["fHasITS"] != 1) * 1 + (s["fHasTPC"] != 1) * 2 + (s["fHasTOF"] != 1) * 4
        n.update({("missing", sel, GROUPS[g]): k for g, k in group.value_counts().items()})
        n.update({("species", sel, str(c)): k for c, k in s["fMcPdgCode"].abs().value_counts().items()})
    return h, n, stats, ev


def save(path, xlabel, ylabel, title, logx=False):
    ax = plt.gcf().axes[0]
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    if logx:
        ax.set_xscale("log")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_tracks(h, n, ev, sel, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = lambda name: os.path.join(out_dir, f"{name}.png")
    title = f"{sel} tracks"

    for plot, (x, xbins, y, ybins, det) in HISTS.items():
        counts, total = h[sel, plot], n["plotted", sel, plot]
        if y:
            norm = LogNorm(1, max(v.max() for (_, p), v in h.items() if p == plot))   # same for both selections
            plt.pcolormesh(xbins, ybins, np.ma.masked_equal(counts.T, 0), cmap="Blues", norm=norm, rasterized=True)
            plt.colorbar(label="tracks")
        else:
            plt.stairs(counts / np.diff(xbins), xbins, color=BLUE, lw=2)
            if plot == "pt":
                plt.yscale("log")
            else:
                plt.ylim(bottom=0)
        save(out(plot), LABELS[x], LABELS[y] if y else "tracks / unit",
             f"{title}{f' with {det}' if det else ''}: {total:,} ({100 * (1 - counts.sum() / total):.1f}% outside the plot)",
             logx=x in ("fPt", "p"))

    # track counts show how many of each kind there are, unit area compares the shapes
    for name, scaled in (("dca_xy", False), ("dca_xy_scaled", True)):
        for kind, color in (("primary", BLUE), ("secondary", ORANGE)):
            counts, total = h[sel, f"dca_{kind}"], n["plotted", sel, f"dca_{kind}"]
            plt.stairs(counts / counts.sum() / np.diff(DCA) if scaled else counts, DCA, color=color, lw=2,
                       label=f"{kind}: {total:,} ({100 * (1 - counts.sum() / total):.1f}% outside the plot)")
        plt.yscale("log")
        plt.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        save(out(name), "DCAxy [cm]", "probability density [1/cm]" if scaled else "tracks",
             f"{title}, each curve scaled to unit area" if scaled else title)

    centre = np.sqrt(PT_COARSE[1:] * PT_COARSE[:-1])
    primary, every = h[sel, "purity"]
    plt.plot(centre, primary / np.where(every > 0, every, np.nan), "o-", color=BLUE)
    save(out("purity"), LABELS["fPt"], "primary fraction", title, logx=True)

    # half of the central 68% interval of pT_reco / pT_true - 1
    mid = (RES[1:] + RES[:-1]) / 2
    width = [np.diff(np.interp([0.16, 0.84], np.cumsum(r) / r.sum(), mid))[0] / 2 if r.sum() >= 100 else np.nan
             for r in h[sel, "resolution"]]
    plt.plot(centre, 100 * np.array(width), "o-", color=BLUE)
    plt.ylim(bottom=0)
    save(out("pt_resolution"), "true pT [GeV/c]", "pT resolution [%]", f"{title}, primaries", logx=True)

    plt.hist(ev[f"n_{sel}"], 50, color=BLUE)
    plt.yscale("log")
    save(out("multiplicity"), "tracks / event", "events", title)
    plt.hist2d(ev["fCentFT0C"], ev[f"n_{sel}"], 50, cmap="Blues", norm=LogNorm())
    plt.colorbar(label="events")
    save(out("multiplicity_vs_centrality"), "FT0C centrality [%]", "tracks / event", title)

    k = np.array([n["missing", sel, g] for g in GROUPS])
    show = np.flatnonzero(k >= 0.001 * k.sum())   # smaller slices are invisible; counts are in summary.json
    plt.pie(k[show], colors=[GROUP_COLORS[i] for i in show], startangle=45, wedgeprops={"edgecolor": "white"},
            labels=[f"{GROUPS[i]}\n{100 * k[i] / k.sum():.1f}%" for i in show])
    save(out("missing_detectors"), "", "", title)


def plot_events(ev, out_dir):
    plt.hist(ev["fCentFT0C"], np.arange(0, 101, 5), color=BLUE)
    save(os.path.join(out_dir, "event_centrality.png"), "FT0C centrality [%]", "events", "all events")
    plt.hist(ev["fPosZ"], 40, color=BLUE)
    save(os.path.join(out_dir, "event_vertex_z.png"), "vertex z [cm]", "events", "all events")
    plt.hist2d(ev["fCentFT0C"], ev["fMcImpactParameter"], 50, cmap="Blues", norm=LogNorm())
    plt.colorbar(label="events")
    save(os.path.join(out_dir, "event_impact_parameter.png"), "FT0C centrality [%]", "true b [fm]", "all events")


def write_tables(n, stats, ev, jobs, out_dir):
    s = pd.concat(stats).groupby(["level", "column"], sort=False).agg(
        {"count": "sum", "ok": "sum", "sum": "sum", "sq": "sum", "min": "min", "max": "max"})
    s["missing"], s["mean"] = s["count"] - s["ok"], s["sum"] / s["ok"]
    s["std"] = np.sqrt((s["sq"] / s["ok"] - s["mean"] ** 2).clip(lower=0))
    s = s[["count", "missing", "mean", "std", "min", "max"]]
    s.to_csv(os.path.join(out_dir, "feature_stats.csv"), float_format="%.6g")

    nan = pd.DataFrame([[*key[1:], n["entries", key[1]], k] for key, k in n.items() if key[0] == "nan"],
                       columns=["tree", "column", "entries", "nan"])
    nan["nan_percent"] = (100 * nan["nan"] / nan["entries"]).round(4)
    nan.to_csv(os.path.join(out_dir, "nan_counts.csv"), index=False)

    values = [[*key[1:], k] for key, k in n.items() if key[0] == "values"]
    pd.DataFrame(values, columns=["detector", "column", "flag", "value", "tracks"]).sort_values(
        ["detector", "column", "flag"]).to_csv(os.path.join(out_dir, "missing_values.csv"), index=False)

    def table(*prefix):
        rows = {key[-1]: int(k) for key, k in n.most_common() if key[:-1] == prefix}
        return {name: {"tracks": k, "fraction": k / sum(rows.values())} for name, k in rows.items()}

    with uproot.open(jobs[0][0]) as f:
        columns = {tree: {b.name: b.typename for b in f[jobs[0][1]][tree].branches} for tree in TREES}
    summary = {
        "files": sorted({path for path, _ in jobs}), "df_directories": len(jobs),
        "entries": {key[1]: k for key, k in n.items() if key[0] == "entries"},
        "events": len(ev), "split_vertices": int((ev["fIsBest"] == 0).sum()),
        "cutflow": {key[1]: k for key, k in n.items() if key[0] == "cut"},
        "tracks_per_event": {sel: float(ev[f"n_{sel}"].mean()) for sel in ("all", "global")},
        "missing_detectors": {sel: table("missing", sel) for sel in ("all", "global")},
        "species_abs_pdg": {sel: table("species", sel) for sel in ("all", "global")},
        "columns": columns,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("species_abs_pdg", "columns")}, indent=2))
    print(s.to_string())
    print(nan.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=["data/run_pbpb_reco_batch_*/AnalysisResults_trees.root"])
    p.add_argument("--out_dir", default="eda_reco")
    p.add_argument("--tracks", nargs="+", choices=["all", "global"], default=["all", "global"],
                   help="track selections to plot; the tables always hold both")
    p.add_argument("--max_df", type=int, default=None, help="use only N evenly spaced DF directories")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    jobs = []
    for path in sorted({f for pattern in args.files for f in glob.glob(pattern)}):
        with uproot.open(path) as f:
            jobs += [(path, name) for name in df_names(f)]
    if not jobs:
        raise SystemExit(f"No data found for {args.files}")
    if args.max_df and args.max_df < len(jobs):
        jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, args.max_df).astype(int)]

    h, n, stats, evs = {}, Counter(), [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for h_df, n_df, stats_df, ev_df in pool.map(analyse_df, jobs, chunksize=2):
            h = {k: h.get(k, 0) + v for k, v in h_df.items()}
            n.update(n_df)
            stats += stats_df
            evs.append(ev_df)
    ev = pd.concat(evs, ignore_index=True)

    os.makedirs(args.out_dir, exist_ok=True)
    write_tables(n, stats, ev, jobs, args.out_dir)
    plot_events(ev, args.out_dir)
    for sel in args.tracks:
        plot_tracks(h, n, ev, sel, os.path.join(args.out_dir, sel))
    print(f"\nTables and figures written to {args.out_dir}/")


if __name__ == "__main__":
    main()
