"""
metrics_lhcHI.py

Extended validation metrics for the lhcHI (O-O) generator.

  * truth split into A (paired with the generated sample, if possible) and
    B (independent null sample), equal N for gen, A and B,
  * event-level bootstrap: particles are always resampled together with
    their event (they are correlated within an event),
  * 1D metrics per feature: W1 / std(truth), KL(truth || x) with equiprobable
    bins from truth, two-sample Pearson chi2,
  * PID fractions globally, in pT bins and in centrality classes,
  * FPD (Frechet distance extrapolated to N -> inf) and KPD (MMD with a
    4th order polynomial kernel) on an event-level physics feature vector,
  * centrality classes defined by quantiles of truth A.

Every metric is evaluated for gen-vs-A and for the null B-vs-A.
Inputs must be in the same (physical) representation as used for plots.
"""

import json
import os
import warnings

import numpy as np
from scipy import linalg, stats

DEFAULT_PID_NAMES = ['is_pion', 'is_kaon', 'is_proton',
                     'is_electron', 'is_muon', 'is_other']
PT_CANDIDATES = ['pt', 'part_pt']
PT_LOGREL_CANDIDATES = ['pt_rel', 'part_pt_rel', 'ptrel']
ETA_CANDIDATES = ['eta', 'part_eta', 'etarel', 'part_etarel']
PHI_CANDIDATES = ['phi', 'part_phi', 'phirel', 'part_phirel']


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
        species = np.argmax(self.parts[..., self.pid_idx], axis=-1)
        self.species = np.where(self.mask, species, -1).astype(np.int8)

    def __len__(self):
        return len(self.parts)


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
                    cent_var, cent_edges, central_is_high):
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
    return dict(gen=gen, A=A, B=B, paired=paired, obs=obs, obs_names=obs_names,
                copied=copied, cent=cent, cent_var=cent_var, cent_edges=list(cent_edges),
                central_is_high=central_is_high, pt_log_rel=pt_log_rel,
                pt_name=pt_name, eta_name=eta_name, phi_name=phi_name)


def build_context(truth_parts, truth_evt, gen_parts, gen_evt, part_names, evt_names,
                  truth_mask=None, gen_mask=None, pid_names=DEFAULT_PID_NAMES,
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
    pt_log_rel = False
    pt_found = _find_name(part_names, PT_CANDIDATES, pt_name)
    if pt_found is None:
        pt_found = _find_name(part_names, PT_LOGREL_CANDIDATES)
        pt_log_rel = pt_found is not None
    eta_name = _find_name(part_names, ETA_CANDIDATES, eta_name)
    phi_name = _find_name(part_names, PHI_CANDIDATES, phi_name)
    return _finish_context(gen, A, B, paired, pt_found, eta_name, phi_name, pt_log_rel,
                           cent_var, cent_edges, central_is_high)


def save_context_npz(ctx, path):
    """Dump gen/A/B so that classifier_lhcHI.py can be rerun standalone."""
    d = {}
    for k in ('gen', 'A', 'B'):
        s = ctx[k]
        d[f'{k}_parts'], d[f'{k}_evt'], d[f'{k}_mask'] = s.parts, s.evt, s.mask
    s = ctx['A']
    d['part_names'] = np.array(s.part_names)
    d['evt_names'] = np.array(s.evt_names)
    d['pid_names'] = np.array(s.pid_names)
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
    return _finish_context(smp['gen'], smp['A'], smp['B'], st['paired'], st['pt_name'],
                           st['eta_name'], st['phi_name'], st.get('pt_log_rel', False),
                           st['cent_var'], st['cent_edges'], st['central_is_high'])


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


def soft_pid_stats(s):
    """How 'decided' the raw PID columns are (before argmax)."""
    raw = s.parts[..., s.pid_idx][s.mask].astype(np.float64)
    if len(raw) == 0:
        return {}
    onehot = np.all((raw == 0) | (raw == 1), axis=1) & (raw.sum(axis=1) == 1)
    return {'frac_max_below_0p5': float((raw.max(axis=1) < 0.5).mean()),
            'mean_abs_sum_minus_1': float(np.abs(raw.sum(axis=1) - 1).mean()),
            'frac_exact_onehot': float(onehot.mean())}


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


def compute_fpd(real, gen, backend='jetnet', seed=42):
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


def compute_kpd(real, gen, backend='jetnet', seed=42):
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


def fpd_kpd(ctx, sel=None, backend='jetnet', seed=42, do_fpd=True):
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


def plot_summary(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    blocks = [('Event-level observables (all events)', res['event'].get('all', {})),
              ('Particle features (all species)',
               {f: b['all'] for f, b in res['particle'].items()})]
    with PdfPages(path) as pdf:
        for title, block in blocks:
            if not block:
                continue
            feats = list(block)
            fig, axes = plt.subplots(1, 3, figsize=(13, 0.35 * len(feats) + 2), sharey=True)
            for ax, met in zip(axes, ('w1', 'kl', 'chi2_ndf')):
                sig = [block[f][met]['signif'] for f in feats]
                ax.barh(feats, sig, color=['tab:red' if abs(x) > 2 else 'tab:blue' for x in sig])
                for x0 in (-2, 2):
                    ax.axvline(x0, ls='--', c='k', lw=0.8)
                ax.set_title(met)
                ax.set_xlabel('(gen - null) / sigma')
            fig.suptitle(title)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def run_metrics(ctx, out_json, plot_folder=None, prefix='', n_boot=20,
                fpd_backend='jetnet', min_species=200, n_pt_bins=6, seed=0):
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
    print('[ext] PID fractions ...')
    ncat = len(sp)

    def pid_cmp(fn=None):
        views = [_particle_view(s, None, None if fn is None else fn(s)) for s in (A, gen, B)]
        if min(len(v[0]) for v in views) < 100:
            return None
        return _rename_dfrac(compare_feature(*views, n_boot, rng, n_cat=ncat), sp)

    res['pid']['all'] = pid_cmp()
    if ctx['pt_name'] is not None:
        ipt = A.part_names.index(ctx['pt_name'])
        edges = np.quantile(A.parts[..., ipt][A.mask], np.linspace(0, 1, n_pt_bins + 1))
        for b in range(n_pt_bins):
            lo = -np.inf if b == 0 else edges[b]
            hi = np.inf if b == n_pt_bins - 1 else edges[b + 1]
            r = pid_cmp(lambda s, lo=lo, hi=hi: (s.parts[..., ipt] >= lo) & (s.parts[..., ipt] < hi))
            if r is not None:
                res['pid'][f'pt_{edges[b]:.3g}_{edges[b + 1]:.3g}'] = r
    for c, lab in classes:
        lut = {id(A): cent['A'], id(gen): cent['gen'], id(B): cent['B']}
        r = pid_cmp(lambda s, c=c: np.repeat((lut[id(s)] == c)[:, None], s.parts.shape[1], axis=1))
        if r is not None:
            res['pid'][f'cent_{lab}'] = r
    res['soft_pid'] = {'gen': soft_pid_stats(gen), 'truth': soft_pid_stats(A)}

    # --- FPD / KPD
    print('[ext] FPD / KPD ...')
    res['fpd_kpd']['all'] = fpd_kpd(ctx, backend=fpd_backend)
    for c, lab in classes:
        sel = {k: cent[k] == c for k in cent}
        n = min(int(v.sum()) for v in sel.values())
        res['fpd_kpd'][lab] = fpd_kpd(ctx, sel, fpd_backend, do_fpd=n >= 5000)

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
    if res['pid']['all'] is not None:
        print('[ext] ===== PID fractions (gen - truth) =====')
        for spn in sp:
            d = res['pid']['all'][f'dfrac_{spn}']
            print(f'  {spn:>16s}  {d["gen"]:+.4f} ± {d["gen_err"]:.4f} ({d["signif"]:+.1f} sigma)')
    print('[ext] ===== FPD / KPD (all events) =====')
    for met in ('fpd', 'kpd'):
        if met in res['fpd_kpd']['all']:
            print(f'  {met.upper()}  {_fmt(res["fpd_kpd"]["all"][met])}')

    with open(out_json, 'w') as f:
        json.dump(_jsonable(res), f, indent=2)
    print(f'[ext] metrics written to {out_json}')
    if plot_folder is not None:
        path = os.path.join(plot_folder, f'{prefix}_ext_metrics_summary.pdf')
        plot_summary(res, path)
        print(f'[ext] summary plot: {path}')
    return res
