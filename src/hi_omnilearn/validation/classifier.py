"""
classifier_lhcHI.py

Classifier two-sample test for the lhcHI generator:
  * LLF: permutation-invariant masked transformer on particles (+ event features),
  * HLF: MLP on the event-level physics vector (same as FPD/KPD),
  * AUC with analytic null width (Mann-Whitney), ROC curve,
  * weights w = C/(1-C) = p_truth/p_gen (classes balanced), regions
    w < 0.5 / 0.5-2 / > 2 with observables per region, closure test,
  * truth-vs-truth baseline (B vs A) and several seeds.

Called from hi_omnilearn.validation.plots (run_classifier_test) or standalone:
    python -m hi_omnilearn.validation.classifier --npz <name>_valctx.npz --plot_folder ... --name ...
Label convention: truth = 1, other (gen or truth B) = 0.
"""

import argparse
import json
import os

import numpy as np
from scipy import stats
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import metrics as ml


# ------------------------------------------------------------------ model
class MaskedAttentionBlock(layers.Layer):
    def __init__(self, dim, heads, dropout=0.1, **kw):
        super().__init__(**kw)
        self.mha = layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)
        self.n1 = layers.LayerNormalization()
        self.n2 = layers.LayerNormalization()
        self.ff1 = layers.Dense(2 * dim, activation='gelu')
        self.ff2 = layers.Dense(dim)
        self.drop = layers.Dropout(dropout)

    def call(self, inputs, training=False):
        x, m = inputs
        mb = m > 0.5
        att = tf.logical_and(mb[:, :, None], mb[:, None, :])
        # padded rows attend to themselves only (avoids fully masked softmax rows)
        att = tf.logical_or(att, tf.eye(tf.shape(m)[1], dtype=tf.bool)[None])
        h = self.n1(x)
        h = self.mha(h, h, attention_mask=att, training=training)
        x = x + self.drop(h, training=training)
        h = self.ff2(self.ff1(self.n2(x)))
        x = x + self.drop(h, training=training)
        return x * m[..., None]


class MaskedPool(layers.Layer):
    def call(self, inputs):
        x, m = inputs
        m3 = m[..., None]
        s = tf.reduce_sum(x * m3, axis=1)
        n = tf.maximum(tf.reduce_sum(m3, axis=1), 1.0)
        return tf.concat([s / n, s / tf.cast(tf.shape(m)[1], x.dtype)], axis=-1)


def build_llf(n_part, n_pfeat, n_efeat, dim=64, heads=4, n_blocks=2, dropout=0.1):
    p_in = keras.Input((n_part, n_pfeat), name='parts')
    m_in = keras.Input((n_part,), name='mask')
    inputs = [p_in, m_in]
    x = layers.Dense(dim, activation='gelu')(p_in)
    x = layers.Dense(dim)(x)
    for _ in range(n_blocks):
        x = MaskedAttentionBlock(dim, heads, dropout)([x, m_in])
    h = MaskedPool()([x, m_in])
    if n_efeat > 0:
        e_in = keras.Input((n_efeat,), name='event')
        inputs.append(e_in)
        h = layers.Concatenate()([h, layers.Dense(dim, activation='gelu')(e_in)])
    h = layers.Dense(dim, activation='gelu')(h)
    h = layers.Dropout(dropout)(h)
    return keras.Model(inputs, layers.Dense(1, activation='sigmoid')(h))


def build_hlf(n_feat, dim=64, dropout=0.1):
    inp = keras.Input((n_feat,), name='hlf')
    h = inp
    for _ in range(3):
        h = layers.Dense(dim, activation='gelu')(h)
        h = layers.Dropout(dropout)(h)
    return keras.Model(inp, layers.Dense(1, activation='sigmoid')(h))


# ------------------------------------------------------------- inputs
def llf_stats(ref):
    """Standardisation from truth A (valid particles only)."""
    ci = ref.cont_idx
    vals = ref.parts[..., ci][ref.mask]
    st = {'ci': ci, 'mu': vals.mean(axis=0), 'sd': vals.std(axis=0) + 1e-6}
    if ref.evt.shape[1]:
        st['emu'], st['esd'] = ref.evt.mean(axis=0), ref.evt.std(axis=0) + 1e-6
    return st


def llf_inputs(s, st):
    X = s.parts.astype(np.float32).copy()
    ci = st['ci']
    X[..., ci] = (X[..., ci] - st['mu']) / st['sd']
    X[~s.mask] = 0.0
    out = [X, s.mask.astype(np.float32)]
    if 'emu' in st:
        out.append(((s.evt - st['emu']) / st['esd']).astype(np.float32))
    return out


# --------------------------------------------------------- statistics
def auc_mw(y, s):
    r = stats.rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_null_sigma(n1, n0):
    """Width of AUC under H0 (Mann-Whitney U) for an independent test set."""
    return float(np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0)))


def roc(y, s):
    o = np.argsort(-s)
    yo = y[o]
    tpr = np.concatenate([[0.0], np.cumsum(yo) / yo.sum()])
    fpr = np.concatenate([[0.0], np.cumsum(1 - yo) / (1 - yo).sum()])
    return fpr, tpr


def to_weights(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return p / (1.0 - p)


def _wfrac(w):
    return {'frac_lt_0p5': float((w < 0.5).mean()),
            'frac_0p5_2': float(((w >= 0.5) & (w <= 2)).mean()),
            'frac_gt_2': float((w > 2).mean()),
            'median': float(np.median(w)),
            'std_log10': float(np.std(np.log10(w)))}


# ------------------------------------------------------------ training
def _split(n, rng, fr=(0.6, 0.15)):
    perm = rng.permutation(n)
    a, b = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    return perm[:a], perm[a:b], perm[b:]


def train_and_eval(build_fn, in_truth, in_other, paired, seed, epochs=50,
                   batch_size=256, lr=1e-3, verbose=2):
    """Paired samples (gen generated from truth A conditions) share the split,
    so partners always land in the same train/val/test subset."""
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    n = min(len(in_truth[0]), len(in_other[0]))
    st = _split(n, rng)
    so = st if paired else _split(n, rng)

    def cat(i):
        xs = [np.concatenate([a[st[i]], b[so[i]]]) for a, b in zip(in_truth, in_other)]
        y = np.concatenate([np.ones(len(st[i])), np.zeros(len(so[i]))]).astype(np.float32)
        return (xs if len(xs) > 1 else xs[0]), y

    (xtr, ytr), (xva, yva), (xte, yte) = cat(0), cat(1), cat(2)
    model = build_fn()
    model.compile(optimizer=keras.optimizers.Adam(lr), loss='binary_crossentropy')
    cbs = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)]
    hist = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=epochs,
                     batch_size=batch_size, shuffle=True, callbacks=cbs, verbose=verbose)
    p = model.predict(xte, batch_size=1024, verbose=0).ravel()
    return {'y': yte, 'p': p, 'idx_truth': st[2], 'idx_other': so[2],
            'history': {k: [float(v) for v in vals] for k, vals in hist.history.items()}}


def summarise(run, obs_t, obs_o, obs_names, skip, cent_t=None, cent_o=None, cent_edges=None):
    y, p = run['y'], run['p']
    n1 = int(y.sum())
    n0 = len(y) - n1
    w = to_weights(p)
    wt, wo = w[y == 1], w[y == 0]
    out = {'auc': auc_mw(y, p), 'auc_null_sigma': auc_null_sigma(n1, n0),
           'n_test_truth': n1, 'n_test_other': n0,
           'w_truth': _wfrac(wt), 'w_other': _wfrac(wo),
           'epochs_trained': len(run['history'].get('loss', []))}
    out['auc_signif'] = (out['auc'] - 0.5) / out['auc_null_sigma']
    if cent_t is not None:
        ct, co = cent_t[run['idx_truth']], cent_o[run['idx_other']]
        out['auc_cent'] = {}
        for c in range(len(cent_edges) - 1):
            st, so = ct == c, co == c
            if st.sum() >= 50 and so.sum() >= 50:
                yy = np.concatenate([np.ones(st.sum()), np.zeros(so.sum())])
                pp = np.concatenate([p[y == 1][st], p[y == 0][so]])
                out['auc_cent'][f'{cent_edges[c]}-{cent_edges[c + 1]}%'] = {
                    'auc': auc_mw(yy, pp), 'auc_null_sigma': auc_null_sigma(int(st.sum()), int(so.sum()))}
    # closure: reweighting the other sample by w should reproduce truth
    ot, oo = obs_t[run['idx_truth']], obs_o[run['idx_other']]
    clo = {}
    for j, nm in enumerate(obs_names):
        if nm in skip:
            continue
        sd = ot[:, j].std() or 1.0
        clo[nm] = {'w1_before': stats.wasserstein_distance(ot[:, j], oo[:, j]) / sd,
                   'w1_after': stats.wasserstein_distance(ot[:, j], oo[:, j], None, wo / wo.mean()) / sd}
    out['closure'] = clo
    return out


# --------------------------------------------------------------- plots
def plot_run(run, summ, obs_t, obs_o, obs_names, skip, path, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    y, p = run['y'], run['p']
    w = to_weights(p)
    wt, wo = w[y == 1], w[y == 0]
    ot, oo = obs_t[run['idx_truth']], obs_o[run['idx_other']]
    with PdfPages(path) as pdf:
        fpr, tpr = roc(y, p)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, label=f"AUC = {summ['auc']:.3f} (null sigma {summ['auc_null_sigma']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        ax.set_xlabel('false positive rate (other)')
        ax.set_ylabel('true positive rate (truth)')
        ax.set_title(label)
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        bins = np.linspace(0, 1, 51)
        ax.hist(p[y == 1], bins, histtype='step', density=True, label='truth')
        ax.hist(p[y == 0], bins, histtype='step', density=True, label='other')
        ax.set_yscale('log')
        ax.set_xlabel('classifier output C(x)')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        bins = np.logspace(-2, 2, 61)
        ax.hist(np.clip(wt, 1e-2, 1e2), bins, histtype='step', density=True, label='truth')
        ax.hist(np.clip(wo, 1e-2, 1e2), bins, histtype='step', density=True, label='other')
        for x0 in (0.5, 2.0):
            ax.axvline(x0, ls='--', c='k', lw=0.8)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('w = C/(1-C) = p_truth / p_other')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        # observables in regions w < 0.5 and w > 2 (cf. Birk et al., Fig. 8)
        feats = [n for n in obs_names if n not in skip][:9]
        fig, axes = plt.subplots(3, 3, figsize=(13, 11))
        for ax, nm in zip(axes.ravel(), feats):
            j = obs_names.index(nm)
            lo, hi = np.percentile(ot[:, j], [1, 99])
            if hi <= lo:
                ax.set_visible(False)
                continue
            bins = np.linspace(lo, hi, 40)
            for data, ww, lab, ls in ((ot, wt, 'truth', '-'), (oo, wo, 'other', '--')):
                for sel, reg, col in ((ww < 0.5, 'w<0.5', 'tab:red'), (ww > 2, 'w>2', 'tab:purple')):
                    if sel.sum() >= 50:
                        ax.hist(data[sel, j], bins, histtype='step', density=True,
                                ls=ls, color=col, label=f'{lab} {reg}')
            ax.set_xlabel(nm)
        axes.ravel()[0].legend(fontsize=7)
        fig.suptitle(f'{label}: observables in classifier regions')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(3, 3, figsize=(13, 11))
        for ax, nm in zip(axes.ravel(), feats):
            j = obs_names.index(nm)
            lo, hi = np.percentile(ot[:, j], [1, 99])
            if hi <= lo:
                ax.set_visible(False)
                continue
            bins = np.linspace(lo, hi, 40)
            ax.hist(ot[:, j], bins, histtype='stepfilled', alpha=0.3, density=True, label='truth')
            ax.hist(oo[:, j], bins, histtype='step', density=True, label='other')
            ax.hist(oo[:, j], bins, weights=wo, histtype='step', ls='--', density=True,
                    label='other x w')
            ax.set_xlabel(nm)
        axes.ravel()[0].legend(fontsize=7)
        fig.suptitle(f'{label}: closure test (other reweighted by w)')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------- driver
def run_classifier_test(ctx, plot_folder, prefix, out_json, seeds=(0,), baseline=True,
                        epochs=50, batch_size=256, dim=64, verbose=2):
    gen, A, B = ctx['gen'], ctx['A'], ctx['B']
    obs, names, cent, edges = ctx['obs'], ctx['obs_names'], ctx['cent'], ctx['cent_edges']
    M, used = ml._phys_matrix(ctx)
    st = llf_stats(A)
    inp = {'A': llf_inputs(A, st), 'gen': llf_inputs(gen, st)}
    jobs = [('gen', ctx['paired'], ctx['copied'])]
    if baseline:
        inp['B'] = llf_inputs(B, st)
        jobs.append(('B', False, []))
    n_part, n_pfeat = A.parts.shape[1], A.parts.shape[2]
    n_efeat = A.evt.shape[1]
    builders = {'llf': lambda: build_llf(n_part, n_pfeat, n_efeat, dim=dim),
                'hlf': lambda: build_hlf(len(used), dim=dim)}
    res = {'hlf_features': used, 'seeds': list(seeds)}
    for other, paired, skip in jobs:
        for kind in ('llf', 'hlf'):
            in_t = inp['A'] if kind == 'llf' else [M['A']]
            in_o = inp[other] if kind == 'llf' else [M[other]]
            aucs = []
            for i, seed in enumerate(seeds):
                tag = f'{kind}_{other}_vs_A_seed{seed}'
                print(f'[clf] training {tag} ...')
                run = train_and_eval(builders[kind], in_t, in_o, paired, seed,
                                     epochs, batch_size, verbose=verbose)
                summ = summarise(run, obs['A'], obs[other], names, skip,
                                 None if cent is None else cent['A'],
                                 None if cent is None else cent[other], edges)
                res[tag] = summ
                aucs.append(summ['auc'])
                print(f"[clf] {tag}: AUC = {summ['auc']:.4f} "
                      f"(null sigma {summ['auc_null_sigma']:.4f}, {summ['auc_signif']:+.1f} sigma), "
                      f"w_other in [0.5,2]: {summ['w_other']['frac_0p5_2']:.3f}")
                if i == 0:
                    plot_run(run, summ, obs['A'], obs[other], names, skip,
                             os.path.join(plot_folder, f'{prefix}_classifier_{kind}_{other}_vs_A.pdf'),
                             f'{kind.upper()}: {other} vs truth A')
            res[f'{kind}_{other}_vs_A'] = {'auc_mean': float(np.mean(aucs)),
                                          'auc_std_seeds': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None}
    with open(out_json, 'w') as f:
        json.dump(ml._jsonable(res), f, indent=2)
    print(f'[clf] results written to {out_json}')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True, help='<name>_valctx.npz from validate')
    ap.add_argument('--plot_folder', default='../data/OO_data/plots')
    ap.add_argument('--name', default='PET_lhcHI')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--no_baseline', action='store_true', default=False)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=256)
    args = ap.parse_args()
    ctx = ml.load_context_npz(args.npz)
    run_classifier_test(ctx, args.plot_folder, args.name,
                        os.path.join(args.plot_folder, f'{args.name}_classifier.json'),
                        seeds=args.seeds, baseline=not args.no_baseline,
                        epochs=args.epochs, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
