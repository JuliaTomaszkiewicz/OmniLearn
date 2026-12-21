"""Validation of generated heavy-ion events against the truth sample.

Plotting and metric functions used by hi_omnilearn.evaluate (--plot, --ext_metrics, --classifier).
No TensorFlow/Horovod needed."""
import os

import numpy as np
import matplotlib.pyplot as plt

from ..style import plot_utils

TRUTH, GEN = "lhcHI_truth", "lhcHI_gen"

# Formats saved next to each PDF; evaluate.py adds "png" for wandb, which cannot show PDFs.
EXTRA_FORMATS = []


def _savefig(fig, stem):
    """Save fig as stem.pdf, plus stem.<ext> for every ext in EXTRA_FORMATS."""
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    for ext in EXTRA_FORMATS:
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=72)

VAR_INFO = {
    # particle features
    "phi_rel": (r"$\phi - \langle \phi \rangle$", False, False),
    "pT_rel": (r"$\ln(p_{T} / \langle p_{T} \rangle)$", False, False),
    "eta_rel": (r"$\eta - \langle \eta \rangle$", False, False),
    "pT": (r"$p_{T}$ [GeV/$c$]", True, False),
    "eta": (r"$\eta$", False, False),
    "phi": (r"$\phi$", False, False),
    "charge": (r"Charge [$e$]", False, True),
    # event features
    "e_pT": (r"$\langle p_{T} \rangle$ [GeV/$c$]", False, False),
    "sum_pT": (r"$\Sigma p_{T}$ [GeV/$c$]", True, False),
    "Qx": (r"$Q_{2,x}$ [GeV/$c$]", False, False),
    "Qy": (r"$Q_{2,y}$ [GeV/$c$]", False, False),
    "eta_jet": (r"$\langle \eta \rangle$", False, False),
    "ep_angle": (r"$\Psi_{2}$", False, False),
    "b": (r"$b$ [fm]", False, False),
    "n_coll": (r"$N_{\mathrm{coll}}$", True, True),
    "n_part": (r"$N_{\mathrm{part}}$", False, True),
    "e_phi": (r"$\langle \phi \rangle$", False, False),
    "n_particles": ("Multiplicity", True, True),
    "net_charge": (r"Net charge per event [$e$]", False, True),
}

SPECIES_LABELS = {
    "pion": r"$\pi^{\pm}$",
    "kaon": r"$K^{\pm}$",
    "proton": r"$p, \bar{p}$",
    "electron": r"$e^{\pm}$",
    "muon": r"$\mu^{\pm}$",
    "other": "other",
}


def make_binning(values, integer, nbins=50):
    """One bin per integer value for integer features with a small range,
    otherwise nbins bins between the 0.1% and 99.9% quantiles of the truth."""
    lo, hi = np.quantile(values, [0.001, 0.999]) if len(values) else (0.0, 1.0)
    if integer and hi - lo < 2 * nbins:
        return np.arange(np.floor(lo), np.ceil(hi) + 2) - 0.5
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, nbins + 1)


def plot(jet1, jet2, var_names, title, plot_folder, label=""):
    """Truth (jet1) vs generated (jet2) histogram for every column.
    var_names: feature names of the columns (keys of VAR_INFO)
    title:     part of the file name
    label:     optional text above the plot (e.g. the particle species)"""
    for ivar, name in enumerate(var_names):
        xlabel, logy, integer = VAR_INFO.get(name, (name, False, False))
        feed_dict = {
            TRUTH: jet1[:, ivar],
            GEN: jet2[:, ivar],
        }
        fig, gs, binning = plot_utils.HistRoutine(
            feed_dict,
            xlabel=xlabel,
            plot_ratio=True,
            logy=logy,
            reference_name=TRUTH,
            ylabel="Normalized entries",
            binning=make_binning(jet1[:, ivar], integer),
        )
        if label:
            fig.axes[0].set_title(label, fontsize=35)
        _savefig(fig, f"{plot_folder}/lhcHI_{title}_{name}")
        plt.close(fig)


def plot_species_fractions(frac, frac_gen, species, plot_folder):
    """Bar chart of the fraction of each particle species, truth vs generated."""
    x = np.arange(len(species))
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.bar(x - 0.2, frac, 0.4, label=plot_utils.name_translate[TRUTH],
           color=plot_utils.colors[TRUTH], alpha=0.5)
    ax.bar(x + 0.2, frac_gen, 0.4, label=plot_utils.name_translate[GEN],
           fill=False, edgecolor=plot_utils.colors[GEN], linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels([SPECIES_LABELS.get(s, s) for s in species])
    ax.set_yscale("log")
    ax.set_ylabel("Fraction of particles")
    ax.legend()
    _savefig(fig, f"{plot_folder}/lhcHI_species_fractions")
    plt.close(fig)


def plot_results(jets, jets_gen, particles, particles_gen, flags, part_names, jet_names):
    """All truth-vs-generated plots. part_names / jet_names: column names (loader.part_names / jet_names)."""
    folder = flags.plot_folder

    # Event-level features
    plot(jets, jets_gen, var_names=jet_names, title="Event", plot_folder=folder)

    # Net charge per event (padding is already zero)
    if "charge" in part_names:
        q = part_names.index("charge")
        plot(particles[:, :, q].sum(1)[:, None], particles_gen[:, :, q].sum(1)[:, None],
             var_names=["net_charge"], title="Event", plot_folder=folder)

    # Mask zero-padded particles
    i_eta_rel = part_names.index("eta_rel")
    particles_gen = particles_gen.reshape((-1, particles_gen.shape[-1]))
    particles_gen = particles_gen[particles_gen[:, i_eta_rel] != 0.0]
    particles = particles.reshape((-1, particles.shape[-1]))
    particles = particles[particles[:, i_eta_rel] != 0.0]

    # Inclusive plots with all particles: kinematics and charge
    kin = [i for i, n in enumerate(part_names) if not n.startswith("is_")]
    kin_names = [part_names[i] for i in kin]
    plot(particles[:, kin], particles_gen[:, kin], var_names=kin_names, title="Particle", plot_folder=folder)

    # Species (only if PID columns are present)
    pid = [i for i, n in enumerate(part_names) if n.startswith("is_")]
    if not pid:
        return
    species = [part_names[i][len("is_"):] for i in pid]
    sid = np.argmax(particles[:, pid], axis=1)
    sid_gen = np.argmax(particles_gen[:, pid], axis=1)
    frac = np.bincount(sid, minlength=len(species)) / max(len(sid), 1)
    frac_gen = np.bincount(sid_gen, minlength=len(species)) / max(len(sid_gen), 1)
    for sp, f, f_gen in zip(species, frac, frac_gen):
        print(f"Fraction of {sp}: truth={f:.4f}, gen={f_gen:.4f}")
    plot_species_fractions(frac, frac_gen, species, folder)

    # Separate plots for each particle species
    for k, sp in enumerate(species):
        particles_pid = particles[sid == k][:, kin]
        particles_gen_pid = particles_gen[sid_gen == k][:, kin]
        if len(particles_pid) == 0 or len(particles_gen_pid) == 0:
            continue
        plot(particles_pid, particles_gen_pid, var_names=kin_names, title=sp,
             plot_folder=folder, label=SPECIES_LABELS.get(sp, sp))


def run_extended_validation(flags, name, jets, jets_gen, particles, particles_gen,
                            part_names, jet_names):
    """Extended validation (metrics_lhcHI.py, classifier_lhcHI.py).
    jets/particles: truth, ideally the whole val file (split into A and B inside),
    jets_gen/particles_gen: generated. Same representation as in plot_results;
    padding masked by eta_rel != 0 as in compute_metrics.
    Returns {"metrics": ..., "classifier": ..., "files": [...]}: the result dicts
    (None if not run) and the JSON files written."""
    from . import metrics as ml
    i_eta = part_names.index("eta_rel")
    pid_names = [n for n in part_names if n.startswith("is_")]
    base = os.path.join(flags.plot_folder, name)
    ctx = ml.build_context(particles, jets, particles_gen, jets_gen, part_names, jet_names,
                           truth_mask=particles[:, :, i_eta] != 0,
                           gen_mask=particles_gen[:, :, i_eta] != 0,
                           pid_names=pid_names,
                           cent_var=flags.cent_var,
                           central_is_high=not flags.cent_low_is_central,
                           paired=flags.ext_paired)
    ml.save_context_npz(ctx, base + "_valctx.npz")
    out = {"metrics": None, "classifier": None, "files": []}
    if flags.ext_metrics:
        out["metrics"] = ml.run_metrics(ctx, base + "_ext_metrics.json", flags.plot_folder, name,
                                        n_boot=flags.n_boot, fpd_backend=flags.fpd_backend)
        out["files"].append(base + "_ext_metrics.json")
    if flags.classifier:
        from . import classifier as cl
        out["classifier"] = cl.run_classifier_test(ctx, flags.plot_folder, name,
                                                   base + "_classifier.json",
                                                   seeds=flags.clf_seeds, epochs=flags.clf_epochs)
        out["files"].append(base + "_classifier.json")
    return out
