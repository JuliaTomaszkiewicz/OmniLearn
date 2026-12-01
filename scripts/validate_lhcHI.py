"""Validation of generated heavy-ion events against the truth sample.

Plotting and metric functions used by evaluate_lhcHI.py (--plot, --metrics).
No TensorFlow/Horovod needed."""
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

import plot_utils

TRUTH, GEN = "lhcHI_truth", "lhcHI_gen"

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
        fig.savefig(f"{plot_folder}/lhcHI_{title}_{name}.pdf", bbox_inches="tight")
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
    fig.savefig(f"{plot_folder}/lhcHI_species_fractions.pdf", bbox_inches="tight")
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


def compute_metrics(jets, jets_gen, particles, particles_gen, part_names, jet_names, path):
    """Summary numbers written to a JSON file: 1-Wasserstein distance per feature
    (in units of the truth std, comparable across features), species fractions
    and mean net charge per event. Columns are looked up by name."""
    mask, mask_gen = particles[:, :, 2] != 0, particles_gen[:, :, 2] != 0  # column 2 is eta_rel

    def w1(a, b):
        return float(wasserstein_distance(a, b) / (np.std(a) or 1.0))

    metrics = {
        "n_events": {"truth": len(jets), "gen": len(jets_gen)},
        "w1_event": {n: w1(jets[:, i], jets_gen[:, i]) for i, n in enumerate(jet_names)},
        "w1_particle": {
            n: w1(particles[:, :, i][mask], particles_gen[:, :, i][mask_gen])
            for i, n in enumerate(part_names) if not n.startswith("is_")
        },
    }
    pid = [i for i, n in enumerate(part_names) if n.startswith("is_")]
    if pid:
        metrics["species_fraction"] = {
            label: {part_names[i][3:]: float(p[:, :, i][m].mean()) for i in pid}
            for label, p, m in (("truth", particles, mask), ("gen", particles_gen, mask_gen))
        }
    if "charge" in part_names:
        q = part_names.index("charge")
        metrics["mean_net_charge"] = {
            "truth": float(particles[:, :, q].sum(1).mean()),
            "gen": float(particles_gen[:, :, q].sum(1).mean()),
        }
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics written to {path}")
