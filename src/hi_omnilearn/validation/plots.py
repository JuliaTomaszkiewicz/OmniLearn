"""
All validation, correlation, 2D, debug, loss, summary, and classifier plots
for heavy-ion OmniLearn in a single module (no TensorFlow / Horovod).

Can be invoked via hi_omnilearn.evaluate (--plots all | 1d 2d corr debug losses summary clf)
or standalone on CPU from saved *_valctx.npz / *_metrics.json / *_clf_runs.npz / histories/*.csv.
"""

import argparse
import csv
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from . import metrics as ml
from ..style import plot_utils

TRUTH, GEN = "lhcHI_truth", "lhcHI_gen"
PLOT_GROUPS = ("1d", "2d", "corr", "debug", "losses", "summary", "clf")

VAR_INFO = {
    # particle features
    "phi_rel": (r"$\phi - \langle \phi \rangle$", False, False),
    "pT_rel": (r"$\ln(p_{T} / \langle p_{T} \rangle)$", False, False),
    "eta_rel": (r"$\eta - \langle \eta \rangle$", False, False),
    "pT": (r"$p_{T}$ [GeV/$c$]", True, False),
    "eta": (r"$\eta$", False, False),
    "phi": (r"$\phi$ [rad]", False, False),
    "charge": (r"Charge [$e$]", False, True),
    # event features
    "e_pT": (r"$\langle p_{T} \rangle$ [GeV/$c$]", False, False),
    "sum_pT": (r"$\Sigma p_{T}$ [GeV/$c$]", True, False),
    "Qx": (r"$Q_{2,x}$ [GeV/$c$]", False, False),
    "Qy": (r"$Q_{2,y}$ [GeV/$c$]", False, False),
    "eta_jet": (r"$\langle \eta \rangle$", False, False),
    "ep_angle": (r"$\Psi_{2}$ [rad]", False, False),
    "b": (r"$b$ [fm]", False, False),
    "n_coll": (r"$N_{\mathrm{coll}}$", True, True),
    "n_part": (r"$N_{\mathrm{part}}$", False, True),
    "e_phi": (r"$\langle \phi \rangle$ [rad]", False, False),
    "n_particles": ("Multiplicity", True, True),
    "net_charge": (r"Net charge per event [$e$]", False, True),
    # derived observables
    "mult": ("Multiplicity", True, True),
    "n_pion": (r"$N_{\pi^{\pm}}$", True, True),
    "n_kaon": (r"$N_{K^{\pm}}$", True, True),
    "n_proton": (r"$N_{p,\bar{p}}$", True, True),
    "n_electron": (r"$N_{e^{\pm}}$", True, True),
    "n_muon": (r"$N_{\mu^{\pm}}$", True, True),
    "n_other": (r"$N_{\mathrm{other}}$", True, True),
    "net_charge_d": (r"Net charge [$e$]", False, True),
    "std_eta": (r"$\sigma(\eta)$", False, False),
    "q2": (r"$q_{2}$", False, False),
    "q3": (r"$q_{3}$", False, False),
}

SPECIES_LABELS = {
    "pion": r"$\pi^{\pm}$",
    "kaon": r"$K^{\pm}$",
    "proton": r"$p, \bar{p}$",
    "electron": r"$e^{\pm}$",
    "muon": r"$\mu^{\pm}$",
    "other": "other",
}

SPECIES_COLORS = {
    "pion": "#1f77b4",
    "kaon": "#ff7f0e",
    "proton": "#2ca02c",
    "electron": "#d62728",
    "muon": "#9467bd",
    "other": "#7f7f7f",
}


def _ensure_style():
    plot_utils.SetStyle()
    plot_utils.colors.setdefault(TRUTH, "#7f7f7f")
    plot_utils.colors.setdefault(GEN, "#d95f02")
    plot_utils.line_style.setdefault(TRUTH, "-")
    plot_utils.line_style.setdefault(GEN, "dotted")
    plot_utils.name_translate.setdefault(TRUTH, "Truth")
    plot_utils.name_translate.setdefault(GEN, "Generated")


def _label_of(name):
    return VAR_INFO.get(name, (name, False, False))[0]


def make_binning(values, integer, nbins=50):
    lo, hi = np.quantile(values, [0.001, 0.999]) if len(values) else (0.0, 1.0)
    if integer and hi - lo < 2 * nbins:
        return np.arange(np.floor(lo), np.ceil(hi) + 2) - 0.5
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, nbins + 1)


# ------------------------------------------------------------ 1. 1D plots
def _plot_1d_columns(arr_t, arr_g, var_names, title, out_dir, label=""):
    for ivar, name in enumerate(var_names):
        xlabel, logy, integer = VAR_INFO.get(name, (name, False, False))
        feed_dict = {TRUTH: arr_t[:, ivar], GEN: arr_g[:, ivar]}
        fig, gs, _ = plot_utils.HistRoutine(
            feed_dict,
            xlabel=xlabel,
            plot_ratio=True,
            logy=logy,
            reference_name=TRUTH,
            ylabel="Normalized entries",
            binning=make_binning(arr_t[:, ivar], integer),
        )
        if label:
            fig.axes[0].set_title(label, fontsize=30)
        fig.savefig(os.path.join(out_dir, f"lhcHI_{title}_{name}.pdf"), bbox_inches="tight")
        plt.close(fig)


def plot_1d_all(ctx, out_dir):
    """All 1D truth-vs-gen histograms: event, inclusive particles, PID fractions,
    per-species kinematics, and per-species multiplicity distributions."""
    os.makedirs(out_dir, exist_ok=True)
    A, gen = ctx["A"], ctx["gen"]

    # Event-level features
    _plot_1d_columns(A.evt, gen.evt, A.evt_names, "Event", out_dir)

    # Net charge per event
    if "charge" in A.part_names:
        iq = A.part_names.index("charge")
        qt = (A.parts[:, :, iq] * A.mask).sum(axis=1)[:, None]
        qg = (gen.parts[:, :, iq] * gen.mask).sum(axis=1)[:, None]
        _plot_1d_columns(qt, qg, ["net_charge"], "Event", out_dir)

    # Active particles
    pt_flat = A.parts[A.mask]
    pg_flat = gen.parts[gen.mask]
    kin = [i for i, n in enumerate(A.part_names) if not n.startswith("is_")]
    kin_names = [A.part_names[i] for i in kin]
    _plot_1d_columns(pt_flat[:, kin], pg_flat[:, kin], kin_names, "Particle", out_dir)

    if not A.pid_idx:
        return
    sp = ml.species_names(A.pid_names)
    sid_t = A.species[A.mask]
    sid_g = gen.species[gen.mask]
    frac_t = np.bincount(sid_t, minlength=len(sp)) / max(len(sid_t), 1)
    frac_g = np.bincount(sid_g, minlength=len(sp)) / max(len(sid_g), 1)

    # Bar chart of species fractions + ratio panel
    x = np.arange(len(sp))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax0.bar(x - 0.2, frac_t, 0.4, label=plot_utils.name_translate[TRUTH],
            color=plot_utils.colors[TRUTH], alpha=0.5)
    ax0.bar(x + 0.2, frac_g, 0.4, label=plot_utils.name_translate[GEN],
            fill=False, edgecolor=plot_utils.colors[GEN], linewidth=2)
    ax0.set_yscale("log")
    ax0.set_ylabel("Fraction of particles")
    ax0.legend()
    ratio = np.divide(frac_g, frac_t, out=np.ones_like(frac_g), where=frac_t > 0)
    ax1.axhline(1.0, color="r", lw=1)
    ax1.axhspan(0.95, 1.05, color="gray", alpha=0.2)
    ax1.plot(x, ratio, "o", color=plot_utils.colors[GEN], ms=8)
    ax1.set_ylim(0.85, 1.15)
    ax1.set_ylabel("Gen / Truth")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SPECIES_LABELS.get(s, s) for s in sp])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lhcHI_species_fractions.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Multiplicity per species on one log plot (cf. EIC Fig. 2 right / HEIDi Fig. 2)
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, sname in enumerate(sp):
        if sname == "other":
            continue
        nt = (A.species == k).sum(axis=1)
        ng = (gen.species == k).sum(axis=1)
        hi = int(np.quantile(nt, 0.999)) + 1
        bins = np.arange(0, max(hi, 3) + 1) - 0.5
        centers = np.arange(0, max(hi, 3))
        ht, _ = np.histogram(nt, bins=bins, density=True)
        hg, _ = np.histogram(ng, bins=bins, density=True)
        col = SPECIES_COLORS.get(sname, None)
        nz_t = ht > 0
        nz_g = hg > 0
        ax.plot(centers[nz_t], ht[nz_t], "-", color=col, lw=2.5, alpha=0.65,
                label=f"{SPECIES_LABELS.get(sname, sname)} (Truth)")
        ax.plot(centers[nz_g], hg[nz_g], "o:", color=col, ms=4, lw=1.2,
                label=f"{SPECIES_LABELS.get(sname, sname)} (Gen)")
    ax.set_yscale("log")
    ax.set_xlabel("Multiplicity per event $N_i$")
    ax.set_ylabel("Normalized events")
    ax.set_title("Per-species multiplicity distributions")
    ax.legend(ncol=2, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lhcHI_species_multiplicity.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Per-species kinematics
    for k, sname in enumerate(sp):
        sel_t, sel_g = sid_t == k, sid_g == k
        if sel_t.sum() == 0 or sel_g.sum() == 0:
            continue
        _plot_1d_columns(
            pt_flat[sel_t][:, kin], pg_flat[sel_g][:, kin],
            kin_names, sname, out_dir, label=SPECIES_LABELS.get(sname, sname),
        )
    print(f"[plots] 1D plots written to {out_dir}")


# ------------------------------------------------------------ 2. 2D ratio maps
def _draw_2d_ratio(ax, x_t, y_t, x_g, y_g, xlabel, ylabel, title=""):
    ratio, xedges, yedges, st = ml.compute_2d_ratio(x_t, y_t, x_g, y_g, nbins=30, min_count=10)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="#e6e6e6")
    norm = TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=1.5)
    im = ax.pcolormesh(xedges, yedges, ratio.T, cmap=cmap, norm=norm, shading="flat")
    # 95% truth quantile guides (cf. Sadek et al. Fig. 4)
    for xv in st["q95_x"]:
        ax.axvline(xv, color="k", ls="--", lw=0.9, alpha=0.7)
    for yv in st["q95_y"]:
        ax.axhline(yv, color="k", ls="--", lw=0.9, alpha=0.7)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    if st["mean_ratio"] is not None:
        score = rf"$\bar{{r}}={st['mean_ratio']:.2f},\ \tilde{{r}}={st['median_ratio']:.2f}$"
        ax.set_title(f"{title} ({score})" if title else score, fontsize=13)
    elif title:
        ax.set_title(title, fontsize=13)
    return im


def plot_2d_ratios(ctx, out_dir):
    """2D Gen/Truth ratio maps at event level, particle level, and per major species
    (inspired by Sadek et al., Fig. 4)."""
    os.makedirs(out_dir, exist_ok=True)
    names = ctx["obs_names"]

    # Event-level 2D pairs
    ev_pairs = [(fx, fy) for fx, fy in ml.PAIRS_2D_EVENT if fx in names and fy in names]
    if ev_pairs:
        ncols = 3
        nrows = int(np.ceil(len(ev_pairs) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows))
        axes = np.atleast_1d(axes).ravel()
        im = None
        for ax, (fx, fy) in zip(axes, ev_pairs):
            ix, iy = names.index(fx), names.index(fy)
            im = _draw_2d_ratio(
                ax,
                ctx["obs"]["A"][:, ix], ctx["obs"]["A"][:, iy],
                ctx["obs"]["gen"][:, ix], ctx["obs"]["gen"][:, iy],
                _label_of(fx), _label_of(fy),
            )
        for ax in axes[len(ev_pairs):]:
            ax.set_visible(False)
        fig.subplots_adjust(right=0.90, wspace=0.32, hspace=0.35)
        if im is not None:
            cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            fig.colorbar(im, cax=cax, label="Generated / Truth")
        fig.suptitle("Event-level 2D ratio maps (dashed = 95% truth quantiles)", fontsize=16, y=0.98)
        fig.savefig(os.path.join(out_dir, "lhcHI_2d_event_ratios.pdf"), bbox_inches="tight")
        plt.close(fig)

    # Particle-level 2D pairs
    A, gen = ctx["A"], ctx["gen"]
    pt_pairs = [(fx, fy) for fx, fy in ml.PAIRS_2D_PARTICLE if fx in A.part_names and fy in A.part_names]
    if pt_pairs:
        fig, axes = plt.subplots(1, len(pt_pairs), figsize=(5.8 * len(pt_pairs), 4.8))
        axes = np.atleast_1d(axes).ravel()
        im = None
        for ax, (fx, fy) in zip(axes, pt_pairs):
            ix, iy = A.part_names.index(fx), A.part_names.index(fy)
            im = _draw_2d_ratio(
                ax,
                A.parts[..., ix][A.mask], A.parts[..., iy][A.mask],
                gen.parts[..., ix][gen.mask], gen.parts[..., iy][gen.mask],
                _label_of(fx), _label_of(fy),
            )
        fig.subplots_adjust(right=0.90, wspace=0.32)
        if im is not None:
            cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            fig.colorbar(im, cax=cax, label="Generated / Truth")
        fig.suptitle("Particle-level 2D ratio maps (all species)", fontsize=16, y=1.02)
        fig.savefig(os.path.join(out_dir, "lhcHI_2d_particle_ratios.pdf"), bbox_inches="tight")
        plt.close(fig)

    # Per-species (pT vs eta) for pi, K, p
    if A.pid_idx and "pT" in A.part_names and "eta" in A.part_names:
        sp = ml.species_names(A.pid_names)
        majors = [s for s in ("pion", "kaon", "proton") if s in sp]
        if majors:
            ix, iy = A.part_names.index("pT"), A.part_names.index("eta")
            fig, axes = plt.subplots(1, len(majors), figsize=(5.8 * len(majors), 4.8))
            axes = np.atleast_1d(axes).ravel()
            im = None
            for ax, sname in zip(axes, majors):
                k = sp.index(sname)
                st_m, sg_m = A.species == k, gen.species == k
                im = _draw_2d_ratio(
                    ax,
                    A.parts[..., ix][st_m], A.parts[..., iy][st_m],
                    gen.parts[..., ix][sg_m], gen.parts[..., iy][sg_m],
                    _label_of("pT"), _label_of("eta"),
                    title=SPECIES_LABELS.get(sname, sname),
                )
            fig.subplots_adjust(right=0.90, wspace=0.32)
            if im is not None:
                cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                fig.colorbar(im, cax=cax, label="Generated / Truth")
            fig.suptitle(r"Per-species 2D ratio maps ($\eta$ vs $p_T$)", fontsize=16, y=1.02)
            fig.savefig(os.path.join(out_dir, "lhcHI_2d_species_eta_pT.pdf"), bbox_inches="tight")
            plt.close(fig)
    print(f"[plots] 2D ratio maps written to {out_dir}")


# ------------------------------------------------------------ 3. Correlations
def _two_particle_dphi(s, pt_trig_min=3.0):
    """Trigger-associated Delta phi = wrap(phi_trig - phi_assoc) within each event."""
    if "pT" not in s.part_names or "phi" not in s.part_names:
        return np.array([]), np.array([])
    ipt = s.part_names.index("pT")
    iphi = s.part_names.index("phi")
    pt_all = s.parts[..., ipt]
    phi_all = s.parts[..., iphi]
    has_trig = np.any(s.mask & (pt_all >= pt_trig_min), axis=1)
    dphi_list, pt_list = [], []
    for ev in np.nonzero(has_trig)[0]:
        m = s.mask[ev]
        pt = pt_all[ev, m]
        phi = phi_all[ev, m]
        if len(pt) < 2:
            continue
        t_idx = np.nonzero(pt >= pt_trig_min)[0]
        for ti in t_idx:
            other = np.arange(len(pt)) != ti
            dphi_list.append(ml.wrap_angle(phi[ti] - phi[other]))
            pt_list.append(np.full(other.sum(), pt[ti], dtype=np.float32))
    if not dphi_list:
        return np.array([]), np.array([])
    return np.concatenate(dphi_list), np.concatenate(pt_list)


def plot_correlations(ctx, out_dir, pt_trig_min=3.0):
    """Correlation matrix (Truth / Gen / Diff), Q-vector closure (Sadek Fig. 5),
    two-particle Delta phi (Sadek Fig. 6), and K/pi, p/pi vs pT & centrality."""
    os.makedirs(out_dir, exist_ok=True)
    A, gen = ctx["A"], ctx["gen"]

    # (A) Event-level Pearson correlation matrix
    used, mats = ml.corr_matrix_data(ctx)
    if len(used) >= 2:
        diff = mats["gen"] - mats["A"]
        off = ~np.eye(len(used), dtype=bool)
        fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
        titles = [
            "Truth correlation matrix",
            "Generated correlation matrix",
            f"Gen - Truth (mean|dR|={np.abs(diff[off]).mean():.4f}, max={np.abs(diff[off]).max():.4f})",
        ]
        for ax, mat, ttl, vmax in zip(
            axes, (mats["A"], mats["gen"], diff), titles, (1.0, 1.0, 0.15)
        ):
            im = ax.imshow(mat, vmin=-vmax, vmax=vmax, cmap="RdBu_r", origin="upper")
            ax.set_xticks(range(len(used)))
            ax.set_yticks(range(len(used)))
            ax.set_xticklabels(used, rotation=60, ha="right", fontsize=10)
            ax.set_yticklabels(used, fontsize=10)
            ax.set_title(ttl, fontsize=13)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lhcHI_corr_matrix.pdf"), bbox_inches="tight")
        plt.close(fig)

    # (B) Q-vector event-particle closure (cf. Sadek et al., Fig. 5)
    reco_g = ml.reconstruct_event_from_particles(gen)
    if "Qx" in gen.evt_names and "Qy" in gen.evt_names and "Qx" in reco_g:
        qx_g = gen.evt[:, gen.evt_names.index("Qx")]
        qy_g = gen.evt[:, gen.evt_names.index("Qy")]
        qx_r, qy_r = reco_g["Qx"], reco_g["Qy"]

        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
        for ax, ev_q, rc_q, lab, cmap in (
            (axes[0], qx_g, qx_r, r"$Q_x$", "Greens"),
            (axes[1], qy_g, qy_r, r"$Q_y$", "Purples"),
        ):
            lo, hi = np.percentile(ev_q, [1, 99])
            bins = np.linspace(lo, hi, 60)
            ax.hist2d(ev_q, rc_q, bins=[bins, bins], cmap=cmap, cmin=1)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
            rho = np.corrcoef(ev_q, rc_q)[0, 1] if np.std(ev_q) > 0 and np.std(rc_q) > 0 else np.nan
            ax.text(0.05, 0.90, rf"$\rho = {rho:.3f}$", transform=ax.transAxes, fontsize=15)
            ax.set_xlabel(f"Generated {lab} (ResNet)")
            ax.set_ylabel(f"Reconstructed {lab} (PET)")

        dqx, dqy = qx_r - qx_g, qy_r - qy_g
        lim = max(np.percentile(np.abs(np.concatenate([dqx, dqy])), 99), 1.0)
        bins = np.linspace(-lim, lim, 70)
        axes[2].hist(dqx, bins=bins, histtype="step", density=True, lw=2, color="seagreen",
                     label=rf"$\Delta Q_x$: $\mu={dqx.mean():.2f},\ \sigma={dqx.std():.2f}$")
        axes[2].hist(dqy, bins=bins, histtype="step", density=True, lw=2, color="rebeccapurple",
                     label=rf"$\Delta Q_y$: $\mu={dqy.mean():.2f},\ \sigma={dqy.std():.2f}$")
        axes[2].axvline(0.0, color="k", ls="--", lw=1)
        axes[2].set_xlabel(r"$\Delta Q = Q^{\mathrm{reco}} - Q^{\mathrm{gen}}$ [GeV/$c$]")
        axes[2].set_ylabel("Normalized entries")
        axes[2].legend(fontsize=11)
        fig.suptitle("Event-particle Q-vector consistency (generated sample)", fontsize=15)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lhcHI_qvector_closure.pdf"), bbox_inches="tight")
        plt.close(fig)

    # (C) Two-particle Delta phi correlations (cf. Sadek et al., Fig. 6)
    dphi_t, pt_t = _two_particle_dphi(A, pt_trig_min=pt_trig_min)
    dphi_g, pt_g = _two_particle_dphi(gen, pt_trig_min=pt_trig_min)
    if len(dphi_t) >= 200 and len(dphi_g) >= 200:
        fig = plt.figure(figsize=(14, 5.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[1, 1.15], hspace=0.08, wspace=0.28)
        ax_top = fig.add_subplot(gs[0, 0])
        ax_rat = fig.add_subplot(gs[1, 0], sharex=ax_top)
        ax_2d = fig.add_subplot(gs[:, 1])

        bins = np.linspace(-np.pi, np.pi, 33)
        centers = 0.5 * (bins[:-1] + bins[1:])
        ht, _ = np.histogram(dphi_t, bins=bins)
        hg, _ = np.histogram(dphi_g, bins=bins)
        pt_norm = ht / ht.sum() / np.diff(bins)
        pg_norm = hg / hg.sum() / np.diff(bins)
        ax_top.stairs(pt_norm, bins, fill=True, alpha=0.35, color=plot_utils.colors[TRUTH], label="Truth")
        ax_top.stairs(pg_norm, bins, lw=2, color="k", label="Generated")
        ax_top.set_ylabel("Normalized entries")
        ax_top.set_title(rf"Trigger $p_T > {pt_trig_min:g}$ GeV/$c$")
        ax_top.legend(fontsize=12)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        rat = np.divide(pg_norm, pt_norm, out=np.ones_like(pg_norm), where=pt_norm > 0)
        err = rat * np.sqrt(1.0 / np.maximum(ht, 1) + 1.0 / np.maximum(hg, 1))
        ax_rat.axhline(1.0, color="k", ls="--", lw=0.9)
        ax_rat.axhspan(0.95, 1.05, color="gray", alpha=0.25)
        ax_rat.axhspan(0.90, 1.10, color="gray", alpha=0.12)
        ax_rat.errorbar(centers, rat, yerr=err, fmt="o", color="k", ms=4, lw=1)
        ax_rat.set_ylim(0.85, 1.15)
        ax_rat.set_xlabel(r"$\Delta\phi = \phi_{\mathrm{trig}} - \phi_{\mathrm{assoc}}$ [rad]")
        ax_rat.set_ylabel("Gen / Truth")

        im = _draw_2d_ratio(
            ax_2d, pt_t, dphi_t, pt_g, dphi_g,
            r"Trigger $p_T$ [GeV/$c$]", r"$\Delta\phi$ [rad]",
            title=r"2D ratio $(\Delta\phi, p_T^{\mathrm{trig}})$",
        )
        fig.colorbar(im, ax=ax_2d, label="Generated / Truth")
        fig.savefig(os.path.join(out_dir, "lhcHI_dphi_correlations.pdf"), bbox_inches="tight")
        plt.close(fig)

    # (D) PID ratios K/pi and p/pi vs pT and vs centrality
    if A.pid_idx and "pT" in A.part_names:
        sp = ml.species_names(A.pid_names)
        if all(x in sp for x in ("pion", "kaon", "proton")):
            i_pi, i_k, i_p = sp.index("pion"), sp.index("kaon"), sp.index("proton")
            ipt = A.part_names.index("pT")
            pt_t_all = A.parts[..., ipt][A.mask]
            edges_pt = np.quantile(pt_t_all, np.linspace(0, 1, 9))
            edges_pt = np.unique(edges_pt)
            centers_pt = 0.5 * (edges_pt[:-1] + edges_pt[1:])

            def ratio_vs_pt(s, num_id):
                pt = s.parts[..., ipt][s.mask]
                sid = s.species[s.mask]
                n_num, _ = np.histogram(pt[sid == num_id], bins=edges_pt)
                n_den, _ = np.histogram(pt[sid == i_pi], bins=edges_pt)
                r = np.divide(n_num, n_den, out=np.full(len(n_num), np.nan, float), where=n_den > 0)
                e = r * np.sqrt(1.0 / np.maximum(n_num, 1) + 1.0 / np.maximum(n_den, 1))
                return r, e

            fig = plt.figure(figsize=(14, 10))
            outer = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

            for col_i, (num_id, rlab) in enumerate(((i_k, r"$K^{\pm}/\pi^{\pm}$"), (i_p, r"$(p+\bar{p})/\pi^{\pm}$"))):
                # Top row: vs pT
                gs_sub = outer[0, col_i].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
                ax0, ax1 = fig.add_subplot(gs_sub[0]), fig.add_subplot(gs_sub[1])
                rt, et = ratio_vs_pt(A, num_id)
                rg, eg = ratio_vs_pt(gen, num_id)
                ax0.errorbar(centers_pt, rt, yerr=et, fmt="s", color=plot_utils.colors[TRUTH], label="Truth")
                ax0.errorbar(centers_pt, rg, yerr=eg, fmt="o", color=plot_utils.colors[GEN], label="Generated")
                ax0.set_ylabel(rlab)
                ax0.legend(fontsize=11)
                plt.setp(ax0.get_xticklabels(), visible=False)
                rr = np.divide(rg, rt, out=np.ones_like(rg), where=rt > 0)
                re = rr * np.sqrt((et / np.maximum(rt, 1e-9)) ** 2 + (eg / np.maximum(rg, 1e-9)) ** 2)
                ax1.axhline(1.0, color="k", ls="--", lw=0.9)
                ax1.axhspan(0.95, 1.05, color="gray", alpha=0.2)
                ax1.errorbar(centers_pt, rr, yerr=re, fmt="o", color=plot_utils.colors[GEN], ms=5)
                ax1.set_ylim(0.85, 1.15)
                ax1.set_xlabel(r"$p_T$ [GeV/$c$]")
                ax1.set_ylabel("Gen/Truth")

                # Bottom row: vs centrality class
                if ctx["cent"] is not None:
                    e_c = ctx["cent_edges"]
                    clabs = [f"{e_c[c]}-{e_c[c + 1]}%" for c in range(len(e_c) - 1)]
                    xc = np.arange(len(clabs))
                    gs_c = outer[1, col_i].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
                    ax2, ax3 = fig.add_subplot(gs_c[0]), fig.add_subplot(gs_c[1])

                    def ratio_vs_cent(s, c_arr, num_id):
                        rs, es = [], []
                        for c in range(len(clabs)):
                            sel = c_arr == c
                            nn = int((s.species[sel] == num_id).sum())
                            nd = int((s.species[sel] == i_pi).sum())
                            r = nn / nd if nd > 0 else np.nan
                            e = r * np.sqrt(1.0 / max(nn, 1) + 1.0 / max(nd, 1)) if nd > 0 else np.nan
                            rs.append(r); es.append(e)
                        return np.array(rs), np.array(es)

                    rtc, etc = ratio_vs_cent(A, ctx["cent"]["A"], num_id)
                    rgc, egc = ratio_vs_cent(gen, ctx["cent"]["gen"], num_id)
                    ax2.errorbar(xc - 0.08, rtc, yerr=etc, fmt="s", color=plot_utils.colors[TRUTH], label="Truth")
                    ax2.errorbar(xc + 0.08, rgc, yerr=egc, fmt="o", color=plot_utils.colors[GEN], label="Generated")
                    ax2.set_ylabel(rlab)
                    ax2.legend(fontsize=11)
                    plt.setp(ax2.get_xticklabels(), visible=False)
                    rrc = np.divide(rgc, rtc, out=np.ones_like(rgc), where=rtc > 0)
                    rec = rrc * np.sqrt((etc / np.maximum(rtc, 1e-9)) ** 2 + (egc / np.maximum(rgc, 1e-9)) ** 2)
                    ax3.axhline(1.0, color="k", ls="--", lw=0.9)
                    ax3.axhspan(0.95, 1.05, color="gray", alpha=0.2)
                    ax3.errorbar(xc, rrc, yerr=rec, fmt="o", color=plot_utils.colors[GEN], ms=5)
                    ax3.set_ylim(0.85, 1.15)
                    ax3.set_xticks(xc)
                    ax3.set_xticklabels(clabs)
                    ax3.set_xlabel(f"Centrality ({ctx['cent_var']})")
                    ax3.set_ylabel("Gen/Truth")

            fig.suptitle("PID particle ratios vs transverse momentum and centrality", fontsize=16, y=0.96)
            fig.savefig(os.path.join(out_dir, "lhcHI_pid_ratios.pdf"), bbox_inches="tight")
            plt.close(fig)
    print(f"[plots] correlation plots written to {out_dir}")


# ------------------------------------------------------------ 4. Debug plots
def plot_debug(ctx, out_dir, pt_min=1.0, eta_max=0.9, min_particles=2):
    """Diagnostic / debug plots: raw pre-argmax PID & charge, ResNet vs PET residuals,
    abs vs rel residuals, cut boundary zooms, and event displays."""
    os.makedirs(out_dir, exist_ok=True)
    A, gen = ctx["A"], ctx["gen"]

    # (A) Raw pre-argmax PID and raw charge
    raw_pid = ctx.get("gen_raw_pid")
    raw_names = ctx.get("raw_pid_names")
    if raw_pid is not None and raw_names is not None:
        active = raw_pid[gen.mask]
        pid_cols = [i for i, n in enumerate(raw_names) if n.startswith("is_")]
        sp = ml.species_names([raw_names[i] for i in pid_cols])
        raw_sp = active[:, pid_cols]
        winner = np.argmax(raw_sp, axis=1)

        with PdfPages(os.path.join(out_dir, "lhcHI_debug_raw_pid.pdf")) as pdf:
            # Page 1: per-species raw distributions (winner vs non-winner)
            ncols = 3
            nrows = int(np.ceil(len(sp) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.5 * nrows))
            axes = np.atleast_1d(axes).ravel()
            bins = np.linspace(-0.5, 1.5, 81)
            for k, (ax, sname) in enumerate(zip(axes, sp)):
                sel = winner == k
                if (~sel).any():
                    ax.hist(raw_sp[~sel, k], bins=bins, density=True, histtype="stepfilled",
                            alpha=0.35, color="tab:blue", label="non-winner (target 0)")
                if sel.any():
                    ax.hist(raw_sp[sel, k], bins=bins, density=True, histtype="step",
                            lw=2, color="tab:orange", label="argmax winner (target 1)")
                ax.axvline(0.0, color="k", ls=":", lw=0.9)
                ax.axvline(1.0, color="k", ls=":", lw=0.9)
                ax.set_yscale("log")
                ax.set_xlabel(f"raw is_{sname}")
                ax.set_title(SPECIES_LABELS.get(sname, sname))
                ax.legend(fontsize=9)
            for ax in axes[len(sp):]:
                ax.set_visible(False)
            fig.suptitle("Raw diffusion PID outputs BEFORE argmax (generated)", fontsize=15)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # Page 2: max, sum, margin, and raw charge
            sorted_sp = np.sort(raw_sp, axis=1)
            top1 = sorted_sp[:, -1]
            margin = sorted_sp[:, -1] - sorted_sp[:, -2] if raw_sp.shape[1] >= 2 else top1
            row_sum = raw_sp.sum(axis=1)

            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            axes[0, 0].hist(top1, bins=np.linspace(0.0, 1.5, 76), density=True, histtype="step", lw=2)
            axes[0, 0].axvline(1.0, color="r", ls="--", lw=1)
            axes[0, 0].axvline(0.5, color="k", ls=":", lw=1)
            axes[0, 0].set_yscale("log")
            axes[0, 0].set_xlabel(r"$\max_k(\mathrm{raw\ PID}_k)$")
            axes[0, 0].set_title(f"Max PID score (frac < 0.5: {(top1 < 0.5).mean():.4f})")

            axes[0, 1].hist(row_sum, bins=np.linspace(0.0, 2.0, 81), density=True, histtype="step", lw=2)
            axes[0, 1].axvline(1.0, color="r", ls="--", lw=1)
            axes[0, 1].set_yscale("log")
            axes[0, 1].set_xlabel(r"$\sum_k \mathrm{raw\ PID}_k$")
            axes[0, 1].set_title(f"Sum of raw PID (mean|sum-1|={np.abs(row_sum - 1).mean():.4f})")

            axes[1, 0].hist(margin, bins=np.linspace(0.0, 1.5, 76), density=True, histtype="step", lw=2)
            axes[1, 0].axvline(1.0, color="r", ls="--", lw=1)
            axes[1, 0].set_yscale("log")
            axes[1, 0].set_xlabel("top1 - top2 margin")
            axes[1, 0].set_title(f"Decision margin (frac < 0.2: {(margin < 0.2).mean():.4f})")

            if "charge" in raw_names:
                q_raw = active[:, raw_names.index("charge")]
                axes[1, 1].hist(q_raw, bins=np.linspace(-1.8, 1.8, 91), density=True, histtype="step", lw=2)
                for x0, col in ((-1.0, "r"), (0.0, "k"), (1.0, "r")):
                    axes[1, 1].axvline(x0, color=col, ls="--" if x0 else ":", lw=1)
                axes[1, 1].set_yscale("log")
                axes[1, 1].set_xlabel("Raw charge BEFORE sign rounding")
                axes[1, 1].set_title(f"Raw charge (frac |q|<0.5: {(np.abs(q_raw) < 0.5).mean():.4f})")
            else:
                axes[1, 1].set_visible(False)

            fig.suptitle("Pre-discretisation PID and charge diagnostics", fontsize=15)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    else:
        print("[plots] debug: no raw_pid in context (old sample?), skipping lhcHI_debug_raw_pid.pdf")

    # (B) ResNet vs PET event-level consistency
    reco_t = ml.reconstruct_event_from_particles(A)
    reco_g = ml.reconstruct_event_from_particles(gen)
    panels = [
        ("sum_pT", "sum_pT", r"$\Delta \Sigma p_T$ [GeV/$c$]"),
        ("e_pT", "e_pT", r"$\Delta \langle p_T \rangle$ [GeV/$c$]"),
        ("eta_jet", "eta_jet", r"$\Delta \langle \eta \rangle$"),
        ("ep_angle", "ep_angle", r"$\Delta \Psi_2$ [rad]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (ecol, rkey, xlab) in zip(axes.ravel(), panels):
        if ecol not in A.evt_names or rkey not in reco_t:
            ax.set_visible(False)
            continue
        dt = reco_t[rkey] - A.evt[:, A.evt_names.index(ecol)]
        dg = reco_g[rkey] - gen.evt[:, gen.evt_names.index(ecol)]
        if ecol == "ep_angle":
            dt = ml.wrap_angle(dt, period=np.pi)
            dg = ml.wrap_angle(dg, period=np.pi)
            lim = np.pi / 2.0
        else:
            lim = max(np.percentile(np.abs(dg), 99), 1e-2)
        bins = np.linspace(-lim, lim, 61)
        ax.hist(dt, bins=bins, density=True, histtype="stepfilled", alpha=0.3,
                color=plot_utils.colors[TRUTH], label=f"Truth (std={dt.std():.3g})")
        ax.hist(dg, bins=bins, density=True, histtype="step", lw=2,
                color=plot_utils.colors[GEN], label=f"Gen (mu={dg.mean():+.3g}, std={dg.std():.3g})")
        ax.axvline(0.0, color="k", ls="--", lw=0.9)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Normalized entries")
        if ecol == "ep_angle":
            ax.set_title(rf"$\langle \cos(2\Delta\Psi_2) \rangle = {np.mean(np.cos(2 * dg)):.3f}$")
        ax.legend(fontsize=10)
    fig.suptitle("Debug: ResNet event vector vs PET reconstructed particles", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lhcHI_debug_resnet_vs_pet.pdf"), bbox_inches="tight")
    plt.close(fig)

    # (C) Particle-level abs vs rel consistency
    rel_specs = []
    for base, rel, key, xlab in (
        ("eta", "eta_rel", "eta_jet", r"$(\eta - \langle\eta\rangle_{\mathrm{reco}}) - \eta_{\mathrm{rel}}$"),
        ("pT", "pT_rel", "e_pT", r"$\ln(p_T/\langle p_T\rangle_{\mathrm{reco}}) - p_{T,\mathrm{rel}}$"),
        ("phi", "phi_rel", "e_phi", r"$\mathrm{wrap}(\phi - \langle\phi\rangle_{\mathrm{reco}} - \phi_{\mathrm{rel}})$"),
    ):
        if base in A.part_names and rel in A.part_names and key in reco_t:
            rel_specs.append((base, rel, key, xlab))
    if rel_specs:
        fig, axes = plt.subplots(1, len(rel_specs), figsize=(5.5 * len(rel_specs), 4.5))
        axes = np.atleast_1d(axes).ravel()
        for ax, (base, rel, key, xlab) in zip(axes, rel_specs):
            def get_res(s, rc):
                vb = s.parts[..., s.part_names.index(base)].astype(np.float64)
                vr = s.parts[..., s.part_names.index(rel)].astype(np.float64)
                if base == "pT":
                    ok = s.mask & (vb > 0) & (rc[key][:, None] > 0)
                    return (np.log(np.clip(vb, 1e-6, None) / np.clip(rc[key][:, None], 1e-6, None)) - vr)[ok]
                if base == "phi":
                    return ml.wrap_angle(ml.wrap_angle(vb - rc[key][:, None]) - vr)[s.mask]
                return ((vb - rc[key][:, None]) - vr)[s.mask]

            rt_v, rg_v = get_res(A, reco_t), get_res(gen, reco_g)
            lim = max(np.percentile(np.abs(rg_v), 99), 1e-2)
            bins = np.linspace(-lim, lim, 71)
            ax.hist(rt_v, bins=bins, density=True, histtype="stepfilled", alpha=0.3,
                    color=plot_utils.colors[TRUTH], label=f"Truth (std={rt_v.std():.3g})")
            ax.hist(rg_v, bins=bins, density=True, histtype="step", lw=2,
                    color=plot_utils.colors[GEN], label=f"Gen (std={rg_v.std():.3g})")
            ax.set_yscale("log")
            ax.set_xlabel(xlab, fontsize=12)
            ax.legend(fontsize=10)
        fig.suptitle("Debug: Particle absolute vs relative coordinate consistency", fontsize=15)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lhcHI_debug_abs_vs_rel.pdf"), bbox_inches="tight")
        plt.close(fig)

    # (D) Cut boundary leakage zooms + q2 vs low multiplicity
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    if "pT" in A.part_names:
        ipt = A.part_names.index("pT")
        pt_t, pt_g = A.parts[..., ipt][A.mask], gen.parts[..., ipt][gen.mask]
        bins = np.linspace(max(0.0, pt_min - 0.5), pt_min + 0.6, 56)
        axes[0, 0].hist(pt_t, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=plot_utils.colors[TRUTH], label="Truth")
        axes[0, 0].hist(pt_g, bins=bins, density=True, histtype="step", lw=2, color=plot_utils.colors[GEN], label="Gen")
        axes[0, 0].axvline(pt_min, color="r", ls="--", lw=1.2)
        axes[0, 0].set_yscale("log")
        axes[0, 0].set_xlabel(r"$p_T$ [GeV/$c$] (zoom near cut)")
        axes[0, 0].set_title(f"pT < {pt_min}: truth={(pt_t < pt_min).mean():.4f}, gen={(pt_g < pt_min).mean():.4f}")
        axes[0, 0].legend(fontsize=10)
    if "eta" in A.part_names:
        ieta = A.part_names.index("eta")
        et_t, et_g = np.abs(A.parts[..., ieta][A.mask]), np.abs(gen.parts[..., ieta][gen.mask])
        bins = np.linspace(max(0.0, eta_max - 0.2), eta_max + 0.2, 51)
        axes[0, 1].hist(et_t, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=plot_utils.colors[TRUTH], label="Truth")
        axes[0, 1].hist(et_g, bins=bins, density=True, histtype="step", lw=2, color=plot_utils.colors[GEN], label="Gen")
        axes[0, 1].axvline(eta_max, color="r", ls="--", lw=1.2)
        axes[0, 1].set_yscale("log")
        axes[0, 1].set_xlabel(r"$|\eta|$ (zoom near cut)")
        axes[0, 1].set_title(f"|eta| > {eta_max}: truth={(et_t > eta_max).mean():.4f}, gen={(et_g > eta_max).mean():.4f}")
        axes[0, 1].legend(fontsize=10)

    mt, mg = A.mask.sum(axis=1), gen.mask.sum(axis=1)
    bins_m = np.arange(0, 13) - 0.5
    axes[1, 0].hist(mt, bins=bins_m, density=True, histtype="stepfilled", alpha=0.35, color=plot_utils.colors[TRUTH], label="Truth")
    axes[1, 0].hist(mg, bins=bins_m, density=True, histtype="step", lw=2, color=plot_utils.colors[GEN], label="Gen")
    axes[1, 0].axvline(min_particles - 0.5, color="r", ls="--", lw=1.2)
    axes[1, 0].set_xlabel("Multiplicity (low-N zoom)")
    axes[1, 0].set_title(f"N < {min_particles}: truth={(mt < min_particles).mean():.4f}, gen={(mg < min_particles).mean():.4f}")
    axes[1, 0].legend(fontsize=10)

    if "q2" in ctx["obs_names"]:
        iq2 = ctx["obs_names"].index("q2")
        q2_t, q2_g = ctx["obs"]["A"][:, iq2], ctx["obs"]["gen"][:, iq2]
        ns = np.arange(max(min_particles, 2), 16)
        mean_t = [q2_t[mt == n].mean() if (mt == n).sum() >= 20 else np.nan for n in ns]
        mean_g = [q2_g[mg == n].mean() if (mg == n).sum() >= 20 else np.nan for n in ns]
        err_t = [q2_t[mt == n].std() / np.sqrt((mt == n).sum()) if (mt == n).sum() >= 20 else np.nan for n in ns]
        err_g = [q2_g[mg == n].std() / np.sqrt((mg == n).sum()) if (mg == n).sum() >= 20 else np.nan for n in ns]
        axes[1, 1].errorbar(ns - 0.1, mean_t, yerr=err_t, fmt="s", color=plot_utils.colors[TRUTH], label="Truth")
        axes[1, 1].errorbar(ns + 0.1, mean_g, yerr=err_g, fmt="o", color=plot_utils.colors[GEN], label="Gen")
        axes[1, 1].set_xlabel("Event multiplicity $N$")
        axes[1, 1].set_ylabel(r"$\langle q_2 \rangle$")
        axes[1, 1].set_title(r"Mean $q_2$ vs multiplicity (peripheral check)")
        axes[1, 1].legend(fontsize=10)
    else:
        axes[1, 1].set_visible(False)

    fig.suptitle("Debug: Cut boundary leakage & low-multiplicity checks", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lhcHI_debug_boundaries.pdf"), bbox_inches="tight")
    plt.close(fig)

    # (E) Event displays (3 multiplicity quantiles, Truth vs Gen matched in N)
    if all(c in A.part_names for c in ("eta", "phi", "pT")):
        ieta, iphi, ipt = A.part_names.index("eta"), A.part_names.index("phi"), A.part_names.index("pT")
        sp = ml.species_names(A.pid_names) if A.pid_idx else []
        targets = [int(np.quantile(mt, q)) for q in (0.20, 0.60, 0.95)]
        fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True, sharey=True)
        for row_i, targ in enumerate(targets):
            it = int(np.argmin(np.abs(mt - targ)))
            ig = int(np.argmin(np.abs(mg - mt[it])))
            for col_i, (s, idx, tag) in enumerate(((A, it, "Truth"), (gen, ig, "Generated"))):
                ax = axes[row_i, col_i]
                m = s.mask[idx]
                eta_e = s.parts[idx, m, ieta]
                phi_e = s.parts[idx, m, iphi]
                pt_e = np.clip(s.parts[idx, m, ipt], 0.2, 20.0)
                if sp:
                    sid_e = s.species[idx, m]
                    for k, sname in enumerate(sp):
                        sel = sid_e == k
                        if sel.any():
                            ax.scatter(
                                eta_e[sel], phi_e[sel], s=25.0 * pt_e[sel],
                                color=SPECIES_COLORS.get(sname, "k"), alpha=0.8,
                                edgecolors="k", linewidths=0.4,
                                label=SPECIES_LABELS.get(sname, sname) if (row_i == 0 and col_i == 0) else None,
                            )
                else:
                    ax.scatter(eta_e, phi_e, s=25.0 * pt_e, alpha=0.8)
                ax.set_title(f"{tag} event #{idx} (N = {int(m.sum())}, sum pT = {pt_e.sum():.1f} GeV/c)", fontsize=11)
                if row_i == 2:
                    ax.set_xlabel(r"$\eta$")
                if col_i == 0:
                    ax.set_ylabel(r"$\phi$ [rad]")
        if sp:
            axes[0, 0].legend(loc="upper right", ncol=3, fontsize=9, framealpha=0.8)
        fig.suptitle(r"Debug: Single-event displays ($\eta$-$\phi$, marker area $\propto p_T$, color = PID)", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lhcHI_debug_event_displays.pdf"), bbox_inches="tight")
        plt.close(fig)
    print(f"[plots] debug plots written to {out_dir}")


# ------------------------------------------------------------ 5. Loss curves
def _load_history(history_folder, model_weights_name):
    hist_dir = os.path.join(history_folder, "histories")
    csv_path = os.path.join(hist_dir, model_weights_name.replace(".weights.h5", ".csv"))
    pkl_path = os.path.join(hist_dir, model_weights_name.replace(".weights.h5", ".pkl"))
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = {int(r["epoch"]): r for r in csv.DictReader(f)}
        ordered = [rows[e] for e in sorted(rows)]
        epochs = np.array([int(r["epoch"]) + 1 for r in ordered], dtype=int)
        hist = {k: np.array([float(r[k]) for r in ordered]) for k in ordered[0] if k != "epoch"}
        return epochs, hist, csv_path
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
        hist = {k: np.asarray(v, dtype=float) for k, v in raw.items()}
        epochs = np.arange(1, len(next(iter(hist.values()))) + 1)
        return epochs, hist, pkl_path
    return None, None, None


def _rolling_mean(y, win=10):
    if len(y) < win:
        return y
    kernel = np.ones(win) / win
    return np.convolve(y, kernel, mode="valid")


def plot_losses(history_folder, model_weights_name, out_dir):
    """Training & validation loss curves (+ LR schedule) from CSV or pickle."""
    epochs, hist, src = _load_history(history_folder, model_weights_name)
    if hist is None:
        print(f"[plots] losses: no history CSV/PKL found in {history_folder}/histories for {model_weights_name}")
        return
    os.makedirs(out_dir, exist_ok=True)

    pairs = [("loss", "val_loss", "Total loss"), ("part", "val_part", "Particle branch loss"), ("jet", "val_jet", "Event branch loss")]
    if "loss_psi" in hist and np.nanmax(np.abs(hist["loss_psi"])) > 0:
        pairs.append(("loss_psi", "val_loss_psi", r"$L_\psi$ loss"))
    has_lr = "lr" in hist
    n_panels = len(pairs) + (1 if has_lr else 0)
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    best_ep = int(epochs[np.argmin(hist["val_loss"])]) if "val_loss" in hist else None
    win = min(10, max(1, len(epochs) // 20))

    for ax, (tk, vk, title) in zip(axes, pairs):
        if tk in hist:
            ax.plot(epochs, hist[tk], color="tab:blue", alpha=0.25, lw=1)
            sm = _rolling_mean(hist[tk], win)
            ax.plot(epochs[win - 1:], sm, color="tab:blue", lw=2, label=f"train (last={hist[tk][-1]:.4f})")
        if vk in hist:
            ax.plot(epochs, hist[vk], color="tab:orange", alpha=0.25, lw=1)
            sm = _rolling_mean(hist[vk], win)
            ax.plot(epochs[win - 1:], sm, color="tab:orange", lw=2, label=f"val (min={hist[vk].min():.4f})")
        if best_ep is not None:
            ax.axvline(best_ep, color="k", ls="--", lw=1, alpha=0.7, label=f"best val_loss @ ep {best_ep}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        # Zoom y-axis skipping the initial transient if long run
        if len(epochs) > 30 and vk in hist:
            tail = hist[vk][min(15, len(epochs) // 5):]
            lo, hi = np.min(tail), np.percentile(tail, 98)
            pad = max(0.15 * (hi - lo), 1e-3)
            ax.set_ylim(lo - pad, hi + pad)
        ax.legend(fontsize=10)

    if has_lr:
        ax = axes[len(pairs)]
        ax.plot(epochs, hist["lr"], color="tab:green", lw=2)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning rate")
        ax.set_title("Learning rate schedule")

    for ax in axes[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(f"Training history ({os.path.basename(src)}, {len(epochs)} epochs)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lhcHI_training_losses.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] loss curves written to {out_dir}")


# ------------------------------------------------------------ 6. Metrics summary
def plot_metrics_summary(metrics_json, out_dir, prefix):
    """Horizontal significance bar charts (moved from metrics_lhcHI.py)."""
    if not metrics_json or not os.path.exists(metrics_json):
        print("[plots] summary: metrics JSON not found, skipping")
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(metrics_json) as f:
        res = json.load(f)

    blocks = [
        ("Event-level observables (all events)", res.get("event", {}).get("all", {})),
        ("Particle features (all species)", {k: v["all"] for k, v in res.get("particle", {}).items() if "all" in v}),
    ]
    path = os.path.join(out_dir, f"{prefix}_metrics_summary.pdf")
    with PdfPages(path) as pdf:
        for title, block in blocks:
            if not block:
                continue
            feats = list(block)
            fig, axes = plt.subplots(1, 3, figsize=(13, 0.38 * len(feats) + 2.2), sharey=True)
            for ax, met in zip(axes, ("w1", "kl", "chi2_ndf")):
                sig = [block[f][met]["signif"] for f in feats]
                ax.barh(feats, sig, color=["tab:red" if abs(x) > 2 else "tab:blue" for x in sig])
                for x0 in (-2, 2):
                    ax.axvline(x0, ls="--", c="k", lw=0.8)
                ax.set_title(met)
                ax.set_xlabel("(gen - null) / sigma")
            fig.suptitle(title)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"[plots] metrics summary written to {path}")


# ------------------------------------------------------------ 7. Classifier plots
def plot_classifier_results(ctx, clf_json, clf_runs_npz, out_dir, prefix):
    """ROC, C(x), weight distribution w=C/(1-C), extreme weight regions, and closure test."""
    if not clf_json or not clf_runs_npz or not os.path.exists(clf_json) or not os.path.exists(clf_runs_npz):
        print("[plots] clf: classifier JSON or runs NPZ not found, skipping")
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(clf_json) as f:
        clf_res = json.load(f)
    runs_f = np.load(clf_runs_npz)
    meta = json.loads(str(runs_f["meta"]))
    obs, obs_names = ctx["obs"], ctx["obs_names"]

    for item in meta:
        key, tag, other, label, skip = item["key"], item["tag"], item["other"], item["label"], item["skip"]
        y = runs_f[f"{key}__y"]
        p = runs_f[f"{key}__p"]
        idx_t = runs_f[f"{key}__idx_truth"]
        idx_o = runs_f[f"{key}__idx_other"]
        summ = clf_res[tag]

        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        w = p_clip / (1.0 - p_clip)
        wt, wo = w[y == 1], w[y == 0]
        ot, oo = obs["A"][idx_t], obs[other][idx_o]

        o = np.argsort(-p)
        yo = y[o]
        tpr = np.concatenate([[0.0], np.cumsum(yo) / yo.sum()])
        fpr = np.concatenate([[0.0], np.cumsum(1 - yo) / (1 - yo).sum()])

        pdf_path = os.path.join(out_dir, f"{prefix}_classifier_{key}.pdf")
        with PdfPages(pdf_path) as pdf:
            # Page 1: ROC
            fig, ax = plt.subplots(figsize=(5.5, 5.5))
            ax.plot(fpr, tpr, label=f"AUC = {summ['auc']:.3f} (null sigma {summ['auc_null_sigma']:.3f})")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_xlabel("False positive rate (other)")
            ax.set_ylabel("True positive rate (truth)")
            ax.set_title(label)
            ax.legend()
            pdf.savefig(fig)
            plt.close(fig)

            # Page 2: classifier score C(x)
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            bins = np.linspace(0, 1, 51)
            ax.hist(p[y == 1], bins, histtype="step", density=True, lw=1.8, label="truth")
            ax.hist(p[y == 0], bins, histtype="step", density=True, lw=1.8, label=other)
            ax.set_yscale("log")
            ax.set_xlabel("Classifier output C(x)")
            ax.set_title(label)
            ax.legend()
            pdf.savefig(fig)
            plt.close(fig)

            # Page 3: likelihood-ratio weights w = C / (1 - C)
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            bins = np.logspace(-2, 2, 61)
            ax.hist(np.clip(wt, 1e-2, 1e2), bins, histtype="step", density=True, lw=1.8, label="truth")
            ax.hist(np.clip(wo, 1e-2, 1e2), bins, histtype="step", density=True, lw=1.8, label=other)
            for x0 in (0.5, 2.0):
                ax.axvline(x0, ls="--", c="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("w = C / (1 - C) = p_truth / p_other")
            ax.set_title(f"{label} (in [0.5, 2]: {summ['w_other']['frac_0p5_2']:.4f})")
            ax.legend()
            pdf.savefig(fig)
            plt.close(fig)

            # Page 4: observables in extreme weight regions w < 0.5 / w > 2
            feats = [n for n in obs_names if n not in skip][:9]
            fig, axes = plt.subplots(3, 3, figsize=(13, 11))
            any_region = False
            for ax, nm in zip(axes.ravel(), feats):
                j = obs_names.index(nm)
                lo, hi = np.percentile(ot[:, j], [1, 99])
                if hi <= lo:
                    ax.set_visible(False)
                    continue
                bins = np.linspace(lo, hi, 40)
                drawn = False
                for data, ww, lab, ls in ((ot, wt, "truth", "-"), (oo, wo, other, "--")):
                    for sel, reg, col in ((ww < 0.5, "w<0.5", "tab:red"), (ww > 2, "w>2", "tab:purple")):
                        if sel.sum() >= 50:
                            ax.hist(data[sel, j], bins, histtype="step", density=True,
                                    ls=ls, color=col, label=f"{lab} {reg}")
                            drawn = True
                            any_region = True
                if not drawn:
                    ax.text(0.5, 0.5, "No region with >= 50 events\n(all weights in [0.5, 2])",
                            ha="center", va="center", transform=ax.transAxes, fontsize=9, color="gray")
                ax.set_xlabel(nm)
            if any_region:
                axes.ravel()[0].legend(fontsize=7)
            fig.suptitle(f"{label}: observables in extreme weight regions (w < 0.5 or w > 2)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # Page 5: closure test
            fig, axes = plt.subplots(3, 3, figsize=(13, 11))
            for ax, nm in zip(axes.ravel(), feats):
                j = obs_names.index(nm)
                lo, hi = np.percentile(ot[:, j], [1, 99])
                if hi <= lo:
                    ax.set_visible(False)
                    continue
                bins = np.linspace(lo, hi, 40)
                ax.hist(ot[:, j], bins, histtype="stepfilled", alpha=0.3, density=True, label="truth")
                ax.hist(oo[:, j], bins, histtype="step", density=True, label=other)
                ax.hist(oo[:, j], bins, weights=wo, histtype="step", ls="--", density=True,
                        label=f"{other} x w")
                ax.set_xlabel(nm)
            axes.ravel()[0].legend(fontsize=7)
            fig.suptitle(f"{label}: closure test ({other} reweighted by w)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"[plots] classifier plots written to {out_dir}")


# ------------------------------------------------------------ orchestrator
def run_plots(plot_groups, plot_folder, prefix="", ctx=None, history_folder=None,
              model_weights_name=None, metrics_json=None, clf_json=None,
              clf_runs_npz=None, pt_min=1.0, eta_max=0.9, min_particles=2):
    _ensure_style()
    if "all" in plot_groups:
        plot_groups = list(PLOT_GROUPS)

    if "1d" in plot_groups and ctx is not None:
        plot_1d_all(ctx, os.path.join(plot_folder, "1d"))
    if "2d" in plot_groups and ctx is not None:
        plot_2d_ratios(ctx, os.path.join(plot_folder, "2d"))
    if "corr" in plot_groups and ctx is not None:
        plot_correlations(ctx, os.path.join(plot_folder, "correlations"))
    if "debug" in plot_groups and ctx is not None:
        plot_debug(ctx, os.path.join(plot_folder, "debug"),
                   pt_min=pt_min, eta_max=eta_max, min_particles=min_particles)
    if "losses" in plot_groups and history_folder and model_weights_name:
        plot_losses(history_folder, model_weights_name, os.path.join(plot_folder, "losses"))
    if "summary" in plot_groups:
        plot_metrics_summary(metrics_json, os.path.join(plot_folder, "summary"), prefix)
    if "clf" in plot_groups and ctx is not None:
        plot_classifier_results(ctx, clf_json, clf_runs_npz, os.path.join(plot_folder, "classifier"), prefix)


def main():
    ap = argparse.ArgumentParser(description="Standalone plotting for lhcHI validation (CPU only).")
    ap.add_argument("--npz", default=None, help="Path to *_valctx.npz")
    ap.add_argument("--metrics_json", default=None, help="Path to *_metrics.json")
    ap.add_argument("--clf_json", default=None, help="Path to *_classifier.json")
    ap.add_argument("--clf_runs_npz", default=None, help="Path to *_clf_runs.npz")
    ap.add_argument("--history_folder", default=None, help="Data folder containing histories/")
    ap.add_argument("--model_name", default="PET_lhcHI_8_local_layer_scale_token_baseline_generator.weights.h5")
    ap.add_argument("--plot_folder", required=True)
    ap.add_argument("--plots", nargs="+", default=["all"], choices=("all",) + PLOT_GROUPS)
    ap.add_argument("--pt_min", type=float, default=1.0)
    ap.add_argument("--eta_max", type=float, default=0.9)
    ap.add_argument("--min_particles", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.plot_folder, exist_ok=True)
    prefix = args.model_name.replace(".weights.h5", "")
    ctx = ml.load_context_npz(args.npz) if args.npz else None
    run_plots(
        args.plots,
        plot_folder=args.plot_folder,
        prefix=prefix,
        ctx=ctx,
        history_folder=args.history_folder,
        model_weights_name=args.model_name,
        metrics_json=args.metrics_json,
        clf_json=args.clf_json,
        clf_runs_npz=args.clf_runs_npz,
        pt_min=args.pt_min,
        eta_max=args.eta_max,
        min_particles=args.min_particles,
    )


if __name__ == "__main__":
    main()
