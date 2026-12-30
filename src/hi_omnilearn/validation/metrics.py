"""
metrics_lhcHI.py

Numerical validation metrics for the lhcHI generator (no matplotlib):
  * truth split into A (paired or random) and B (independent null sample),
  * event-level bootstrap for 1D W1 / KL / Pearson chi2 (global, per species,
    and per centrality class),
  * PID fractions globally, in pT bins, and in centrality classes + raw
    pre-argmax soft-PID / charge statistics,
  * FPD and KPD on a de-collinearised event-level physics vector,
  * internal consistency (Q-vector closure, ResNet vs PET, abs vs rel),
  * cut-boundary leakage, event correlation-matrix distance, and 2D ratio scores.
"""

import json
import warnings

import numpy as np
from scipy import linalg, stats

DEFAULT_PID_NAMES = ['is_pion', 'is_kaon', 'is_proton',
                     'is_electron', 'is_muon', 'is_other']
PT_CANDIDATES = ['pt', 'part_pt']
PT_LOGREL_CANDIDATES = ['pt_rel', 'part_pt_rel', 'ptrel']
ETA_CANDIDATES = ['eta', 'part_eta', 'etarel', 'part_etarel']
PHI_CANDIDATES = ['phi', 'part_phi', 'phirel', 'part_phirel']

CORR_FEATURES = [
    "b", "n_coll", "n_part", "mult", "sum_pT", "e_pT", "eta_jet",
    "Qx", "Qy", "n_pion", "n_kaon", "n_proton", "net_charge_d",
    "std_eta", "q2", "q3",
]

PAIRS_2D_EVENT = [
    ("e_pT", "eta_jet"),
    ("sum_pT", "n_particles"),
    ("b", "n_particles"),
    ("n_pion", "n_kaon"),
    ("n_pion", "n_proton"),
]

PAIRS_2D_PARTICLE = [
    ("pT", "eta"),
    ("pT", "phi"),
    ("eta", "phi"),
]


# ---------------------------------------------------------------- helpers
def _find_name(names, candidates, explicit=None):
    if explicit is not None:
        if explicit not in names:
            raise ValueError(f'Feature {explicit!r} not found in {names}')
        return explicit
    low = [n.lower() for n in names]
    for c in candidates:
        if c in low:
            return names[low.index(c)]
    return None


def species_names(pid_names):
    return [n[3:] if n.startswith('is_') else n for n in pid_names]


def wrap_angle(x, period=2.0 * np.pi):
    return (x + period / 2.0) % period - period / 2.0


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# ----------------------------------------------------------------- sample
class Sample:
    """Particles (N, P, F), event features (N, E), particle mask, PID species."""

    def __init__(self, parts, evt, part_names, evt_names,
                 pid_names=DEFAULT_PID_NAMES, mask=None):
        self.parts = np.asarray(parts, dtype=np.float32)
        n = len(self.parts)
        if evt is None:
            evt = np.zeros((n, 0), dtype=np.float32)
        self.evt = np.asarray(evt, dtype=np.float32).reshape(n, -1)
        self.part_names = list(part_names)
        self.evt_names = list(evt_names)
        self.pid_names = list(pid_names)
        missing = [p for p in self.pid_names if p not in self.part_names]
        if missing:
            raise ValueError(f'PID columns {missing} not in particle features {self.part_names}')
        if len(self.part_names) != self.parts.shape[-1]:
            raise ValueError('len(part_names) != number of particle features')
        if len(self.evt_names) != self.evt.shape[1]:
            raise ValueError('len(evt_names) != number of event features')
        if mask is None:
            mask = np.any(self.parts != 0, axis=-1)
        self.mask = np.asarray(mask, dtype=bool)
        self.pid_idx = [self.part_names.index(p) for p in self.pid_names]
        self.cont_idx = [i for i in range(len(self.part_names)) if i not in self.pid_idx]
        if self.pid_idx:
            species = np.argmax(self.parts[..., self.pid_idx], axis=-1)
            self.species = np.where(self.mask, species, -1).astype(np.int8)
        else:
            self.species = np.full(self.mask.shape, -1, dtype=np.int8)

    def __len__(self):
        return len(self.parts)


def reconstruct_event_from_particles(s):
    """Recompute event-level summaries directly from active particles."""
    m = s.mask
    mult = m.sum(axis=1).astype(np.float64)
    safe = np.maximum(mult, 1.0)
    out = {"mult": mult}

    if "pT" in s.part_names:
        pt = np.where(m, s.parts[..., s.part_names.index("pT")], 0.0).astype(np.float64)
        out["sum_pT"] = pt.sum(axis=1)
        out["e_pT"] = out["sum_pT"] / safe
    if "eta" in s.part_names:
        eta = np.where(m, s.parts[..., s.part_names.index("eta")], 0.0).astype(np.float64)
        out["eta_jet"] = eta.sum(axis=1) / safe
    if "phi" in s.part_names:
        phi = np.where(m, s.parts[..., s.part_names.index("phi")], 0.0).astype(np.float64)
        out["e_phi"] = phi.sum(axis=1) / safe
    if "pT" in s.part_names and "phi" in s.part_names:
        pt = np.where(m, s.parts[..., s.part_names.index("pT")], 0.0).astype(np.float64)
        phi = s.parts[..., s.part_names.index("phi")].astype(np.float64)
        qx = np.where(m, pt * np.cos(2.0 * phi), 0.0).sum(axis=1)
        qy = np.where(m, pt * np.sin(2.0 * phi), 0.0).sum(axis=1)
        out["Qx"] = qx
        out["Qy"] = qy
        out["ep_angle"] = 0.5 * np.arctan2(qy, qx)
    return out


def event_observables(s, pt_name=None, eta_name=None, phi_name=None, pt_log_rel=False):
    """Event-level observables: all event features + quantities derived from particles.
    Derived names never collide with event-feature names (suffix '_d' if needed).
    std(eta) and |Q_n| are invariant under the per-event shift in eta_rel / phi_rel."""
    names = list(s.evt_names)
    cols = [s.evt[:, j].astype(np.float64) for j in range(len(names))]

    def add(name, values):
        if name in names:
            name = name + '_d'
        names.append(name)
        cols.append(np.asarray(values, dtype=np.float64))

    m = s.mask
    mult = m.sum(axis=1)
    safe = np.maximum(mult, 1)
    add('mult', mult)
    sp = species_names(s.pid_names)
    for k, nm in enumerate(sp):
        add(f'n_{nm}', (s.species == k).sum(axis=1))
    if 'charge' in s.part_names:
        q = s.parts[..., s.part_names.index('charge')].astype(np.float64)
        add('net_charge_d', np.where(m, q, 0.0).sum(axis=1))
    if pt_name is not None:
        pt = s.parts[..., s.part_names.index(pt_name)].astype(np.float64)
        if pt_log_rel:
            pt = np.exp(pt)          # pT / <pT>_event ; sum would equal mult -> skipped
            tag = 'mean_ptrel'
        else:
            add('sum_pt', np.where(m, pt, 0.0).sum(axis=1))
            tag = 'mean_pt'
        for nm in ('pion', 'kaon', 'proton'):
            if nm in sp:
                sel = s.species == sp.index(nm)
                cnt = sel.sum(axis=1)
                add(f'{tag}_{nm}', np.where(sel, pt, 0.0).sum(axis=1) / np.maximum(cnt, 1))
    if eta_name is not None:
        eta = np.where(m, s.parts[..., s.part_names.index(eta_name)], 0.0).astype(np.float64)
        mean = eta.sum(axis=1) / safe
        var = (eta ** 2).sum(axis=1) / safe - mean ** 2
        add('std_eta', np.sqrt(np.clip(var, 0.0, None)))
    if phi_name is not None:
        phi = s.parts[..., s.part_names.index(phi_name)].astype(np.float64)
        for n in (2, 3):
            qx = np.where(m, np.cos(n * phi), 0.0).sum(axis=1)
            qy = np.where(m, np.sin(n * phi), 0.0).sum(axis=1)
            add(f'q{n}', np.hypot(qx, qy) / np.sqrt(safe))
    return np.stack(cols, axis=1), names


# ------------------------------------------------------ split, centrality
def split_truth(n_truth, n_gen, paired=True, seed=0):
    """Indices (A, B, gen). Paired: A = truth[:n] (same events as used for
    generation), B = truth[n:2n]. Otherwise random disjoint halves."""
    n = min(n_gen, n_truth // 2)
    if n < n_gen:
        warnings.warn(f'[ext] only {n_truth} truth events: using N = {n} '
                      f'(< {n_gen} generated) so that A and B have equal size')
    if paired:
        return np.arange(n), np.arange(n, 2 * n), np.arange(n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_truth)
    gen_idx = np.sort(rng.choice(n_gen, n, replace=False))
    return perm[:n], perm[n:2 * n], gen_idx


def centrality_labels(ref, values, edges_pct, central_is_high=True):
    """Class index per event; class 0 = most central. Thresholds from ref (truth A)."""
    ref_sorted = np.sort(ref)
    cdf = np.searchsorted(ref_sorted, values, side='right') / len(ref_sorted)
    pct = 100.0 * (1.0 - cdf) if central_is_high else 100.0 * cdf
    inner = np.asarray(edges_pct[1:-1], dtype=float)
    return np.searchsorted(inner, pct, side='right')


def _finish_context(gen, A, B, paired, pt_name, eta_name, phi_name, pt_log_rel,
                    cent_var, cent_edges, central_is_high,
                    gen_raw_pid=None, raw_pid_names=None):
    obs, obs_names = {}, None
    for k, s in (('gen', gen), ('A', A), ('B', B)):
        obs[k], obs_names = event_observables(s, pt_name, eta_name, phi_name, pt_log_rel)
    copied = []
    if paired:
        for j, nm in enumerate(A.evt_names):
            if np.allclose(gen.evt[:, j], A.evt[:, j], rtol=1e-5, atol=1e-6):
                copied.append(nm)
    cent = None
    if cent_var in obs_names:
        c = obs_names.index(cent_var)
        cent = {k: centrality_labels(obs['A'][:, c], obs[k][:, c], cent_edges, central_is_high)
                for k in obs}
    else:
        warnings.warn(f'[ext] centrality variable {cent_var!r} not in {obs_names}')
    print(f'[ext] N = {len(A)} per sample (gen, truth A, truth B), paired = {paired}')
    print(f'[ext] pT/eta/phi columns: {pt_name} (log-rel: {pt_log_rel}) / {eta_name} / {phi_name}')
    print(f'[ext] event observables: {obs_names}')
    print(f'[ext] event features copied from truth (conditioning): {copied}')
    if gen_raw_pid is not None:
        print(f"[ext] raw pre-argmax PID present: shape={gen_raw_pid.shape}, names={raw_pid_names}")
    return dict(
        gen=gen, A=A, B=B, paired=paired, obs=obs, obs_names=obs_names,
        copied=copied, cent=cent, cent_var=cent_var, cent_edges=list(cent_edges),
        central_is_high=central_is_high, pt_log_rel=pt_log_rel,
        pt_name=pt_name, eta_name=eta_name, phi_name=phi_name,
        gen_raw_pid=gen_raw_pid,
        raw_pid_names=list(raw_pid_names) if raw_pid_names is not None else None,
    )


def build_context(truth_parts, truth_evt, gen_parts, gen_evt, part_names, evt_names,
                  truth_mask=None, gen_mask=None, pid_names=DEFAULT_PID_NAMES,
                  gen_raw_pid=None, raw_pid_names=None,
                  pt_name=None, eta_name=None, phi_name=None,
                  cent_var='mult', cent_edges=(0, 10, 30, 50, 100),
                  central_is_high=True, paired=False, seed=0):
    """Split truth into A/B, subsample gen, compute event observables and centrality."""
    iA, iB, iG = split_truth(len(truth_parts), len(gen_parts), paired, seed)

    def take(parts, evt, mask, idx):
        return Sample(parts[idx], None if evt is None else evt[idx], part_names, evt_names,
                      pid_names, None if mask is None else mask[idx])

    A = take(truth_parts, truth_evt, truth_mask, iA)
    B = take(truth_parts, truth_evt, truth_mask, iB)
    gen = take(gen_parts, gen_evt, gen_mask, iG)
    raw_sub = None if gen_raw_pid is None else np.asarray(gen_raw_pid, dtype=np.float32)[iG]
    if raw_sub is not None and raw_pid_names is None:
        raw_pid_names = (["charge"] if "charge" in part_names else []) + list(pid_names)

    pt_log_rel = False
    pt_found = _find_name(part_names, PT_CANDIDATES, pt_name)
    if pt_found is None:
        pt_found = _find_name(part_names, PT_LOGREL_CANDIDATES)
        pt_log_rel = pt_found is not None
    eta_name = _find_name(part_names, ETA_CANDIDATES, eta_name)
    phi_name = _find_name(part_names, PHI_CANDIDATES, phi_name)
    return _finish_context(
        gen, A, B, paired, pt_found, eta_name, phi_name, pt_log_rel,
        cent_var, cent_edges, central_is_high,
        gen_raw_pid=raw_sub, raw_pid_names=raw_pid_names,
    )


def save_context_npz(ctx, path):
    """Dump gen/A/B (+ optional raw_pid) so classifiers and plots can run standalone."""
    d = {}
    for k in ('gen', 'A', 'B'):
        s = ctx[k]
        d[f'{k}_parts'], d[f'{k}_evt'], d[f'{k}_mask'] = s.parts, s.evt, s.mask
    s = ctx['A']
    d['part_names'] = np.array(s.part_names)
    d['evt_names'] = np.array(s.evt_names)
    d['pid_names'] = np.array(s.pid_names)
    if ctx.get("gen_raw_pid") is not None:
        d["gen_raw_pid"] = ctx["gen_raw_pid"]
        d["raw_pid_names"] = np.array(ctx["raw_pid_names"])
    keys = ('paired', 'pt_name', 'eta_name', 'phi_name', 'pt_log_rel',
            'cent_var', 'cent_edges', 'central_is_high')
    d['settings'] = np.array(json.dumps({k: ctx[k] for k in keys}))
    np.savez_compressed(path, **d)
    print(f'[ext] context saved to {path}')


def load_context_npz(path):
    f = np.load(path)
    pn, en, pid = (list(map(str, f[k])) for k in ('part_names', 'evt_names', 'pid_names'))
    st = json.loads(str(f['settings']))
    smp = {k: Sample(f[f'{k}_parts'], f[f'{k}_evt'], pn, en, pid, f[f'{k}_mask'])
           for k in ('gen', 'A', 'B')}
    gen_raw = f["gen_raw_pid"] if "gen_raw_pid" in f else None
    raw_names = list(map(str, f["raw_pid_names"])) if "raw_pid_names" in f else None
    return _finish_context(
        smp["gen"], smp["A"], smp["B"], st["paired"], st["pt_name"],
        st["eta_name"], st["phi_name"], st.get("pt_log_rel", False),
        st["cent_var"], st["cent_edges"], st["central_is_high"],
        gen_raw_pid=gen_raw, raw_pid_names=raw_names,
    )


# --------------------------------------------------------- 1D metrics
def _binning(ref, nbins_max=100, min_per_bin=20, max_discrete=30):
    """Interior bin edges from the reference (truth A); outer bins are open.
    Discrete features (<= max_discrete distinct values): one bin per value with at
    least min_per_bin entries (rare values fall into the neighbouring bin).
    Continuous features: equiprobable bins from truth quantiles."""
    u, c = np.unique(ref, return_counts=True)
    if len(u) <= max_discrete:
        k = u[c >= min_per_bin]
        return (k[:-1] + k[1:]) / 2.0 if len(k) > 1 else np.array([])
    nb = int(np.clip(len(ref) // min_per_bin, 5, nbins_max))
    inner = np.quantile(ref, np.linspace(0.0, 1.0, nb + 1)[1:-1])
    return np.unique(inner)

def _hist(x, w, inner):
    idx = np.searchsorted(inner, x, side='right')
    return np.bincount(idx, weights=w, minlength=len(inner) + 1)


def hist_metrics(ref, x, inner, scale=None, w_ref=None, w_x=None):
    """W1/scale, KL(ref||x), two-sample chi2 (shape test). scale=None -> categorical."""
    n = _hist(ref, w_ref, inner)
    m = _hist(x, w_x, inner)
    Nn, Nm = n.sum(), m.sum()
    p, q = n / Nn, m / Nm
    nz = p > 0
    kl = float(np.sum(p[nz] * np.log(p[nz] / np.clip(q[nz], 1e-12, None))))
    keep = (n + m) > 0
    chi2 = float(np.sum((np.sqrt(Nm / Nn) * n[keep] - np.sqrt(Nn / Nm) * m[keep]) ** 2
                        / (n[keep] + m[keep])))
    ndf = max(int(keep.sum()) - 1, 1)
    out = {'kl': kl, 'chi2_ndf': chi2 / ndf, 'chi2_p': float(stats.chi2.sf(chi2, ndf))}
    if scale is not None:
        out['w1'] = float(stats.wasserstein_distance(ref, x, w_ref, w_x)) / scale
    else:
        for i in range(len(p)):
            out[f'dfrac_{i}'] = float(q[i] - p[i])
    return out


def _boot_counts(rng, n):
    """Event multiplicities of one bootstrap replica (resampling with replacement)."""
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def compare_feature(A, X, B, n_boot, rng, n_cat=None):
    """A, X, B = (values, event_id_per_value, n_events).
    Returns {metric: {gen, gen_err, null, null_err, signif}}: X vs A and null B vs A,
    nominal value on full samples, error = std over event-level bootstrap replicas.
    chi2_p has no bootstrap error: replicas resample both samples, inflate chi2
    and give p ~ 0, and a p-value is already a statistical statement."""
    vA, eA, nA = A
    if n_cat is None:
        inner = _binning(vA)
        scale = float(np.std(vA)) or 1.0
    else:
        inner = np.arange(n_cat - 1) + 0.5
        scale = None
    out = {}
    for tag, (v, e, n) in (('gen', X), ('null', B)):
        nom = hist_metrics(vA, v, inner, scale)
        reps = [hist_metrics(vA, v, inner, scale,
                             _boot_counts(rng, nA)[eA], _boot_counts(rng, n)[e])
                for _ in range(n_boot)]
        for k, val in nom.items():
            d = out.setdefault(k, {})
            d[tag] = val
            if k != 'chi2_p':
                d[tag + '_err'] = (float(np.std([r[k] for r in reps], ddof=1))
                                   if n_boot > 1 else float('nan'))
    for k, d in out.items():
        if 'gen_err' not in d:          # chi2_p
            continue
        if k.startswith('dfrac'):
            d['signif'] = d['gen'] / d['gen_err'] if d['gen_err'] > 0 else float('nan')
        else:
            den = np.hypot(d['gen_err'], d['null_err'])
            d['signif'] = (d['gen'] - d['null']) / den if den > 0 else float('nan')
    return out


def _event_view(v):
    v = np.asarray(v, dtype=np.float64)
    return v, np.arange(len(v)), len(v)


def _particle_view(s, j, extra=None):
    """Values of particle feature j (j=None -> PID species) with their event ids."""
    sel = s.mask if extra is None else (s.mask & extra)
    ev = np.nonzero(sel)[0]
    vals = s.species[sel] if j is None else s.parts[..., j][sel]
    return vals.astype(np.float64), ev, len(s)


def soft_pid_stats(s, raw_pid=None, raw_pid_names=None):
    """Sharpness of raw PID and charge columns before argmax / sign rounding."""
    if raw_pid is not None and raw_pid_names is not None:
        active = raw_pid[s.mask].astype(np.float64)
        pid_cols = [i for i, n in enumerate(raw_pid_names) if n.startswith("is_")]
        sp_names = species_names([raw_pid_names[i] for i in pid_cols])
        raw = active[:, pid_cols] if pid_cols else np.empty((len(active), 0))
        q_raw = (
            active[:, raw_pid_names.index("charge")]
            if "charge" in raw_pid_names else None
        )
        source = "pre_argmax_raw_pid"
    else:
        raw = s.parts[..., s.pid_idx][s.mask].astype(np.float64)
        sp_names = species_names(s.pid_names)
        q_raw = (
            s.parts[..., s.part_names.index("charge")][s.mask].astype(np.float64)
            if "charge" in s.part_names else None
        )
        source = "discretised_data"

    if len(raw) == 0:
        return {}

    sorted_raw = np.sort(raw, axis=1)
    top1 = sorted_raw[:, -1]
    margin = (sorted_raw[:, -1] - sorted_raw[:, -2]) if raw.shape[1] >= 2 else top1
    row_sum = raw.sum(axis=1)
    onehot = np.all((raw == 0) | (raw == 1), axis=1) & (row_sum == 1)
    winner = np.argmax(raw, axis=1)

    per_sp = {}
    for k, nm in enumerate(sp_names):
        sel = winner == k
        per_sp[nm] = {
            "winner_mean": float(raw[sel, k].mean()) if sel.any() else None,
            "winner_std": float(raw[sel, k].std()) if sel.any() else None,
            "nonwinner_mean": float(raw[~sel, k].mean()) if (~sel).any() else None,
            "nonwinner_std": float(raw[~sel, k].std()) if (~sel).any() else None,
        }

    out = {
        "source": source,
        "frac_max_below_0p5": float((top1 < 0.5).mean()),
        "frac_max_above_0p8": float((top1 > 0.8).mean()),
        "mean_max": float(top1.mean()),
        "std_max": float(top1.std()),
        "mean_margin_top1_top2": float(margin.mean()),
        "frac_margin_below_0p2": float((margin < 0.2).mean()),
        "mean_abs_sum_minus_1": float(np.abs(row_sum - 1.0).mean()),
        "frac_exact_onehot": float(onehot.mean()),
        "per_species": per_sp,
    }
    if q_raw is not None and len(q_raw):
        out["charge_raw"] = {
            "frac_abs_below_0p5": float((np.abs(q_raw) < 0.5).mean()),
            "mean_abs_q": float(np.abs(q_raw).mean()),
            "std_abs_q": float(np.abs(q_raw).std()),
            "frac_pos": float((q_raw >= 0).mean()),
        }
    return out


# ----------------------------------------- consistency, leakage, 2D & corr
def _res_summary(diff):
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return {}
    return {
        "mean": float(np.mean(diff)),
        "std": float(np.std(diff)),
        "rms": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
    }


def consistency_metrics(s):
    """Event-particle closure (ResNet vs PET) and particle abs-vs-rel closure."""
    reco = reconstruct_event_from_particles(s)
    out = {"resnet_vs_pet": {}, "abs_vs_rel": {}}

    for col in ("Qx", "Qy", "sum_pT", "e_pT", "eta_jet", "n_particles"):
        rkey = "mult" if col == "n_particles" else col
        if col in s.evt_names and rkey in reco:
            ev_v = s.evt[:, s.evt_names.index(col)].astype(np.float64)
            rc_v = reco[rkey]
            d = _res_summary(rc_v - ev_v)
            if np.std(ev_v) > 0 and np.std(rc_v) > 0:
                d["pearson_r"] = float(np.corrcoef(ev_v, rc_v)[0, 1])
            out["resnet_vs_pet"][col] = d

    if "ep_angle" in s.evt_names and "ep_angle" in reco:
        psi_ev = s.evt[:, s.evt_names.index("ep_angle")].astype(np.float64)
        psi_rc = reco["ep_angle"]
        dpsi = wrap_angle(psi_rc - psi_ev, period=np.pi)
        out["resnet_vs_pet"]["ep_angle"] = {
            **_res_summary(dpsi),
            "mean_cos2_dpsi": float(np.mean(np.cos(2.0 * dpsi))),
        }

    m = s.mask
    if "eta" in s.part_names and "eta_rel" in s.part_names and "eta_jet" in reco:
        eta = s.parts[..., s.part_names.index("eta")].astype(np.float64)
        eta_rel = s.parts[..., s.part_names.index("eta_rel")].astype(np.float64)
        res = (eta - reco["eta_jet"][:, None]) - eta_rel
        out["abs_vs_rel"]["eta_rel"] = _res_summary(res[m])
    if "pT" in s.part_names and "pT_rel" in s.part_names and "e_pT" in reco:
        pt = s.parts[..., s.part_names.index("pT")].astype(np.float64)
        pt_rel = s.parts[..., s.part_names.index("pT_rel")].astype(np.float64)
        valid = m & (pt > 0) & (reco["e_pT"][:, None] > 0)
        res = np.log(np.clip(pt, 1e-6, None) / np.clip(reco["e_pT"][:, None], 1e-6, None)) - pt_rel
        out["abs_vs_rel"]["pT_rel"] = _res_summary(res[valid])
    if "phi" in s.part_names and "phi_rel" in s.part_names and "e_phi" in reco:
        phi = s.parts[..., s.part_names.index("phi")].astype(np.float64)
        phi_rel = s.parts[..., s.part_names.index("phi_rel")].astype(np.float64)
        res = wrap_angle(wrap_angle(phi - reco["e_phi"][:, None]) - phi_rel)
        out["abs_vs_rel"]["phi_rel"] = _res_summary(res[m])
    return out


def boundary_leakage(s, ref_truth=None, pt_min=1.0, eta_max=0.9, min_particles=2):
    """Fractions of particles / events violating physical or preprocessing cuts."""
    m = s.mask
    mult = m.sum(axis=1)
    out = {
        "event": {
            "mult_eq_0": float((mult == 0).mean()),
            "mult_eq_1": float((mult == 1).mean()),
            f"mult_lt_{min_particles}": float((mult < min_particles).mean()),
        },
        "particle": {},
    }
    for col, op in (("b", "lt0"), ("n_coll", "le0"), ("n_part", "le0"), ("n_particles", "lt_min")):
        if col in s.evt_names:
            v = s.evt[:, s.evt_names.index(col)]
            if op == "lt0":
                out["event"][f"{col}_lt_0"] = float((v < 0).mean())
            elif op == "le0":
                out["event"][f"{col}_le_0"] = float((v <= 0).mean())
            else:
                out["event"][f"{col}_lt_{min_particles}"] = float((v < min_particles).mean())

    if "pT" in s.part_names:
        pt = s.parts[..., s.part_names.index("pT")][m]
        out["particle"]["pT_le_0"] = float((pt <= 0).mean())
        out["particle"][f"pT_lt_{pt_min}"] = float((pt < pt_min).mean())
    if "eta" in s.part_names:
        eta = s.parts[..., s.part_names.index("eta")][m]
        out["particle"][f"abs_eta_gt_{eta_max}"] = float((np.abs(eta) > eta_max).mean())
    if "phi" in s.part_names:
        phi = s.parts[..., s.part_names.index("phi")][m]
        if ref_truth is not None and "phi" in ref_truth.part_names:
            pt_ref = ref_truth.parts[..., ref_truth.part_names.index("phi")][ref_truth.mask]
            lo, hi = float(pt_ref.min()) - 1e-3, float(pt_ref.max()) + 1e-3
            out["particle"]["phi_outside_truth_range"] = float(((phi < lo) | (phi > hi)).mean())
    return out


def corr_matrix_data(ctx, features=CORR_FEATURES):
    """Compute Pearson correlation matrices for truth A, gen, and truth B."""
    names = ctx["obs_names"]
    used = [f for f in features if f in names and np.std(ctx["obs"]["A"][:, names.index(f)]) > 1e-8]
    idx = [names.index(f) for f in used]
    mats = {k: np.corrcoef(ctx["obs"][k][:, idx], rowvar=False) for k in ("A", "gen", "B")}
    return used, mats


def corr_matrix_metrics(ctx):
    used, mats = corr_matrix_data(ctx)
    n = len(used)
    off = ~np.eye(n, dtype=bool)
    dg = np.abs(mats["gen"] - mats["A"])[off]
    dn = np.abs(mats["B"] - mats["A"])[off]
    return {
        "features": used,
        "mean_abs_diff": {"gen": float(dg.mean()), "null": float(dn.mean())},
        "max_abs_diff": {"gen": float(dg.max()), "null": float(dn.max())},
        "frobenius": {
            "gen": float(np.linalg.norm(mats["gen"] - mats["A"])),
            "null": float(np.linalg.norm(mats["B"] - mats["A"])),
        },
    }


def compute_2d_ratio(x_ref, y_ref, x_cmp, y_cmp, nbins=30, min_count=10):
    """2D Gen/Truth density ratio map with 95% truth quantile box and (mean, median)."""
    xlo, xhi = np.quantile(x_ref, [0.005, 0.995])
    ylo, yhi = np.quantile(y_ref, [0.005, 0.995])
    if xhi <= xlo:
        xhi = xlo + 1.0
    if yhi <= ylo:
        yhi = ylo + 1.0
    xedges = np.linspace(xlo, xhi, nbins + 1)
    yedges = np.linspace(ylo, yhi, nbins + 1)

    h_ref, _, _ = np.histogram2d(x_ref, y_ref, bins=[xedges, yedges])
    h_cmp, _, _ = np.histogram2d(x_cmp, y_cmp, bins=[xedges, yedges])

    n_ref = max(h_ref.sum(), 1.0)
    n_cmp = max(h_cmp.sum(), 1.0)
    p_ref = h_ref / n_ref
    p_cmp = h_cmp / n_cmp

    valid = h_ref >= min_count
    ratio = np.full_like(p_ref, np.nan, dtype=np.float64)
    ratio[valid] = p_cmp[valid] / p_ref[valid]

    vals = ratio[valid]
    stats_out = {
        "mean_ratio": float(np.mean(vals)) if len(vals) else None,
        "median_ratio": float(np.median(vals)) if len(vals) else None,
        "n_valid_bins": int(valid.sum()),
        "q95_x": [float(v) for v in np.quantile(x_ref, [0.025, 0.975])],
        "q95_y": [float(v) for v in np.quantile(y_ref, [0.025, 0.975])],
    }
    return ratio, xedges, yedges, stats_out


def ratio_2d_metrics(ctx):
    """Summary (mean_r, median_r) of 2D ratio maps for gen-vs-A and null B-vs-A."""
    out = {"event": {}, "particle": {}}
    names = ctx["obs_names"]
    for fx, fy in PAIRS_2D_EVENT:
        if fx in names and fy in names:
            ix, iy = names.index(fx), names.index(fy)
            _, _, _, sg = compute_2d_ratio(
                ctx["obs"]["A"][:, ix], ctx["obs"]["A"][:, iy],
                ctx["obs"]["gen"][:, ix], ctx["obs"]["gen"][:, iy],
            )
            _, _, _, sn = compute_2d_ratio(
                ctx["obs"]["A"][:, ix], ctx["obs"]["A"][:, iy],
                ctx["obs"]["B"][:, ix], ctx["obs"]["B"][:, iy],
            )
            out["event"][f"{fx}_vs_{fy}"] = {
                "gen_mean": sg["mean_ratio"], "gen_median": sg["median_ratio"],
                "null_mean": sn["mean_ratio"], "null_median": sn["median_ratio"],
            }
    A, gen, B = ctx["A"], ctx["gen"], ctx["B"]
    for fx, fy in PAIRS_2D_PARTICLE:
        if fx in A.part_names and fy in A.part_names:
            ix, iy = A.part_names.index(fx), A.part_names.index(fy)
            _, _, _, sg = compute_2d_ratio(
                A.parts[..., ix][A.mask], A.parts[..., iy][A.mask],
                gen.parts[..., ix][gen.mask], gen.parts[..., iy][gen.mask],
            )
            _, _, _, sn = compute_2d_ratio(
                A.parts[..., ix][A.mask], A.parts[..., iy][A.mask],
                B.parts[..., ix][B.mask], B.parts[..., iy][B.mask],
            )
            out["particle"][f"{fx}_vs_{fy}"] = {
                "gen_mean": sg["mean_ratio"], "gen_median": sg["median_ratio"],
                "null_mean": sn["mean_ratio"], "null_median": sn["median_ratio"],
            }
    return out


# ------------------------------------------------------------ FPD / KPD
def _phys_matrix(ctx, sel=None, max_r2=0.999):
    """Event physics vector standardised with truth A. Features are added greedily;
    a feature is dropped if R^2 > max_r2 when regressed on the already chosen ones
    (e.g. mult = sum of species counts, sum_pT duplicated). Constant features dropped.
    'mult' is considered last, so species counts are kept in preference."""
    names = ctx['obs_names']
    M = {k: ctx['obs'][k] for k in ('A', 'gen', 'B')}
    if sel is not None:
        M = {k: v[sel[k]] for k, v in M.items()}
    mu, sd = M['A'].mean(axis=0), M['A'].std(axis=0)
    Z = (M['A'] - mu) / np.where(sd > 1e-8, sd, 1.0)
    order = [j for j, n in enumerate(names) if n != 'mult' and sd[j] > 1e-8]
    if 'mult' in names and sd[names.index('mult')] > 1e-8:
        order.append(names.index('mult'))
    chosen = []
    for j in order:
        if chosen:
            X = Z[:, chosen]
            coef, *_ = np.linalg.lstsq(X, Z[:, j], rcond=None)
            if 1.0 - np.var(Z[:, j] - X @ coef) / np.var(Z[:, j]) > max_r2:
                continue
        chosen.append(j)
    M = {k: (v[:, chosen] - mu[chosen]) / sd[chosen] for k, v in M.items()}
    return M, [names[j] for j in chosen]

def _fgd(a, b):
    mu1, mu2 = a.mean(axis=0), b.mean(axis=0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2.0 * covmean.real))


def fpd_local(real, gen, min_samples, max_samples, num_batches=20, num_points=10, seed=42):
    """FGD_inf as in Kansal et al.: linear fit of <FGD>(N) vs 1/N, intercept."""
    rng = np.random.default_rng(seed)
    ns = np.unique(np.linspace(min_samples, max_samples, num_points).astype(int))
    vals = []
    for n in ns:
        vals.append(np.mean([_fgd(real[rng.choice(len(real), n, replace=False)],
                                  gen[rng.choice(len(gen), n, replace=False)])
                             for _ in range(num_batches)]))
    fit = stats.linregress(1.0 / ns, vals)
    return float(fit.intercept), float(fit.intercept_stderr)


def _mmd_poly(x, y, degree=4):
    d = x.shape[1]
    kxx = (x @ x.T / d + 1.0) ** degree
    kyy = (y @ y.T / d + 1.0) ** degree
    kxy = (x @ y.T / d + 1.0) ** degree
    n, m = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2.0 * kxy.mean())


def kpd_local(real, gen, num_batches=10, batch_size=5000, seed=42):
    """Unbiased MMD^2, 4th order polynomial kernel; median and half 16-84% range."""
    rng = np.random.default_rng(seed)
    vals = [_mmd_poly(real[rng.choice(len(real), batch_size, replace=False)],
                      gen[rng.choice(len(gen), batch_size, replace=False)])
            for _ in range(num_batches)]
    return float(np.median(vals)), float((np.percentile(vals, 84) - np.percentile(vals, 16)) / 2)


def compute_fpd(real, gen, backend="local", seed=42):
    n = min(len(real), len(gen))
    min_s, max_s = max(500, n // 4), n
    if backend == 'jetnet':
        try:
            from jetnet.evaluation import fpd as jn_fpd
            v, e = jn_fpd(real, gen, min_samples=min_s, max_samples=max_s,
                          num_batches=20, num_points=10, normalise=False, seed=seed)
            return float(v), float(e), 'jetnet'
        except Exception as err:
            warnings.warn(f'[ext] jetnet fpd failed ({err}), using local implementation')
    v, e = fpd_local(real, gen, min_s, max_s, seed=seed)
    return v, e, 'local'


def compute_kpd(real, gen, backend="local", seed=42):
    bs = min(5000, min(len(real), len(gen)) // 2)
    if backend == 'jetnet':
        try:
            from jetnet.evaluation import kpd as jn_kpd
            v, e = jn_kpd(real, gen, num_batches=10, batch_size=bs, normalise=False, seed=seed)
            return float(v), float(e), 'jetnet'
        except Exception as err:
            warnings.warn(f'[ext] jetnet kpd failed ({err}), using local implementation')
    v, e = kpd_local(real, gen, batch_size=bs, seed=seed)
    return v, e, 'local'


def fpd_kpd(ctx, sel=None, backend="local", seed=42, do_fpd=True):
    M, used = _phys_matrix(ctx, sel)
    out = {'features': used, 'n': len(M['A'])}
    if len(M['A']) < 500:
        return out
    for metric, fn in (('fpd', compute_fpd), ('kpd', compute_kpd)):
        if metric == 'fpd' and not do_fpd:
            continue
        g = fn(M['A'], M['gen'], backend, seed)
        b = fn(M['A'], M['B'], backend, seed)
        den = np.hypot(g[1], b[1])
        out[metric] = {'gen': g[0], 'gen_err': g[1], 'null': b[0], 'null_err': b[1],
                       'signif': (g[0] - b[0]) / den if den > 0 else float('nan'),
                       'backend': g[2]}
    return out


# --------------------------------------------------------------- driver
def _fmt(d):
    return (f"gen {d['gen']:.4g} ± {d['gen_err']:.2g} | "
            f"null {d['null']:.4g} ± {d['null_err']:.2g} | {d['signif']:+.1f} sigma")


def _rename_dfrac(block, sp):
    return {('dfrac_' + sp[int(k[6:])]) if k.startswith('dfrac_') else k: v
            for k, v in block.items()}


def run_metrics(ctx, out_json, n_boot=20, fpd_backend="local", min_species=200,
                n_pt_bins=6, pt_min=1.0, eta_max=0.9, min_particles=2, seed=0):
    rng = np.random.default_rng(seed)
    gen, A, B = ctx['gen'], ctx['A'], ctx['B']
    obs, names, cent = ctx['obs'], ctx['obs_names'], ctx['cent']
    sp = species_names(A.pid_names)
    res = {'n_events': len(A), 'paired': ctx['paired'], 'n_boot': n_boot,
           'copied_event_features': ctx['copied'], 'cent_var': ctx['cent_var'],
           'event': {}, 'particle': {}, 'pid': {}, 'cent_counts': {}, 'fpd_kpd': {}}
    ev_names = [n for n in names if n not in ctx['copied']]
    classes = []
    if cent is not None:
        e = ctx['cent_edges']
        classes = [(c, f'{e[c]}-{e[c + 1]}%') for c in range(len(e) - 1)]

    # --- event-level 1D metrics, global and per centrality class
    def ev_block(sel=None):
        block = {}
        for nm in ev_names:
            c = names.index(nm)
            v = {k: obs[k][:, c] if sel is None else obs[k][sel[k], c] for k in ('A', 'gen', 'B')}
            if min(len(x) for x in v.values()) < 100:
                continue
            block[nm] = compare_feature(_event_view(v['A']), _event_view(v['gen']),
                                        _event_view(v['B']), n_boot, rng)
        return block

    print('[ext] event-level metrics ...')
    res['event']['all'] = ev_block()
    for c, lab in classes:
        sel = {k: cent[k] == c for k in cent}
        res['cent_counts'][lab] = {k: int(v.sum()) for k, v in sel.items()}
        res['event'][lab] = ev_block(sel)

    # --- particle-level 1D metrics, all species and per species
    print('[ext] particle-level metrics ...')
    for j in A.cont_idx:
        block = {'all': compare_feature(_particle_view(A, j), _particle_view(gen, j),
                                        _particle_view(B, j), n_boot, rng)}
        for k, spn in enumerate(sp):
            if (A.species == k).sum() < min_species:
                continue
            block[spn] = compare_feature(_particle_view(A, j, A.species == k),
                                         _particle_view(gen, j, gen.species == k),
                                         _particle_view(B, j, B.species == k), n_boot, rng)
        res['particle'][A.part_names[j]] = block

    # --- PID fractions: global, pT bins, centrality classes
    print("[ext] PID fractions & raw PID sharpness ...")
    ncat = len(sp)

    def pid_cmp(fn=None):
        views = [_particle_view(s, None, None if fn is None else fn(s)) for s in (A, gen, B)]
        if min(len(v[0]) for v in views) < 100:
            return None
        return _rename_dfrac(compare_feature(*views, n_boot, rng, n_cat=ncat), sp)

    if ncat > 0:
        res["pid"]["all"] = pid_cmp()
        if ctx["pt_name"] is not None:
            ipt = A.part_names.index(ctx["pt_name"])
            edges = np.quantile(A.parts[..., ipt][A.mask], np.linspace(0, 1, n_pt_bins + 1))
            for b in range(n_pt_bins):
                lo = -np.inf if b == 0 else edges[b]
                hi = np.inf if b == n_pt_bins - 1 else edges[b + 1]
                r = pid_cmp(lambda s, lo=lo, hi=hi: (s.parts[..., ipt] >= lo) & (s.parts[..., ipt] < hi))
                if r is not None:
                    res["pid"][f"pt_{edges[b]:.3g}_{edges[b + 1]:.3g}"] = r
        for c, lab in classes:
            lut = {id(A): cent["A"], id(gen): cent["gen"], id(B): cent["B"]}
            r = pid_cmp(lambda s, c=c: np.repeat((lut[id(s)] == c)[:, None], s.parts.shape[1], axis=1))
            if r is not None:
                res["pid"][f"cent_{lab}"] = r
    res["soft_pid"] = {
        "gen": soft_pid_stats(gen, ctx.get("gen_raw_pid"), ctx.get("raw_pid_names")),
        "truth": soft_pid_stats(A),
    }

    # --- FPD / KPD
    print('[ext] FPD / KPD ...')
    res['fpd_kpd']['all'] = fpd_kpd(ctx, backend=fpd_backend)
    for c, lab in classes:
        sel = {k: cent[k] == c for k in cent}
        n = min(int(v.sum()) for v in sel.values())
        res['fpd_kpd'][lab] = fpd_kpd(ctx, sel, fpd_backend, do_fpd=n >= 5000)

    print("[ext] consistency, leakage, correlations & 2D ratios ...")
    res["consistency"] = {"gen": consistency_metrics(gen), "truth": consistency_metrics(A)}
    res["boundary_leakage"] = {
        "gen": boundary_leakage(gen, A, pt_min=pt_min, eta_max=eta_max, min_particles=min_particles),
        "truth": boundary_leakage(A, A, pt_min=pt_min, eta_max=eta_max, min_particles=min_particles),
    }
    res["corr_matrix"] = corr_matrix_metrics(ctx)
    res["ratio_2d"] = ratio_2d_metrics(ctx)

    # --- printout
    print('[ext] ===== event-level (all events) =====')
    for nm, d in res['event']['all'].items():
        print(f'  {nm:>16s}  W1       {_fmt(d["w1"])}')
        print(f'  {"":>16s}  KL       {_fmt(d["kl"])}')
        print(f'  {"":>16s}  chi2/ndf {_fmt(d["chi2_ndf"])}  '
              f'p_gen = {d["chi2_p"]["gen"]:.3g}, p_null = {d["chi2_p"]["null"]:.3g}')
    print('[ext] ===== particle-level (all species) =====')
    for nm, b in res['particle'].items():
        d = b['all']
        print(f'  {nm:>16s}  W1 {_fmt(d["w1"])}')
        print(f'  {"":>16s}  KL {_fmt(d["kl"])}')
    if res["pid"].get("all") is not None:
        print('[ext] ===== PID fractions (gen - truth) =====')
        for spn in sp:
            d = res['pid']['all'][f'dfrac_{spn}']
            print(f'  {spn:>16s}  {d["gen"]:+.4f} ± {d["gen_err"]:.4f} ({d["signif"]:+.1f} sigma)')
    print('[ext] ===== FPD / KPD (all events) =====')
    for met in ('fpd', 'kpd'):
        if met in res['fpd_kpd']['all']:
            print(f'  {met.upper()}  {_fmt(res["fpd_kpd"]["all"][met])}')
    print("[ext] ===== Q-vector & consistency (gen) =====")
    cg = res["consistency"]["gen"]["resnet_vs_pet"]
    for q in ("Qx", "Qy"):
        if q in cg:
            print(f"  {q}: rho={cg[q].get('pearson_r', float('nan')):.4f}, mu={cg[q]['mean']:+.3f}, sigma={cg[q]['std']:.3f}")
    if "ep_angle" in cg:
        print(f"  <cos(2 dPsi2)> = {cg['ep_angle']['mean_cos2_dpsi']:.4f}")
    print(f"[ext] corr_matrix mean|dR|: gen={res['corr_matrix']['mean_abs_diff']['gen']:.4f}, "
          f"null={res['corr_matrix']['mean_abs_diff']['null']:.4f}")

    with open(out_json, 'w') as f:
        json.dump(_jsonable(res), f, indent=2)
    print(f'[ext] metrics written to {out_json}')
    return res
