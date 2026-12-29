"""Check that the hi_omnilearn package computes exactly what the old scripts did.

Runs the old code (scripts/*_lhcHI.py on main) and the new package on the same
fixed inputs with the same checkpoint, then compares the outputs: preprocessing,
its inverse, the particle and event networks, and the EMA networks used for
generation. Old and new run in separate processes, so Keras layer names cannot
clash.

On Perlmutter, from the repo root on the package-restructure branch:

    git worktree add ../OmniLearn-main main      # old code, once
    pip install -e .                             # new code, once

    python tools/check_equivalence.py --impl old --old ../OmniLearn-main/scripts \
        --folder /path/to/OO_data --out old.npz --local --layer_scale
    python tools/check_equivalence.py --impl new \
        --folder /path/to/OO_data --out new.npz --local --layer_scale
    python tools/check_equivalence.py --compare old.npz new.npz

Use the same architecture flags as for training. Delete this file (and the
worktree: git worktree remove ../OmniLearn-main) once the check has passed.
"""
import argparse
import os
import sys

import numpy as np


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("OLD_NPZ", "NEW_NPZ"))
    ap.add_argument("--impl", choices=["old", "new"])
    ap.add_argument("--old", help="scripts/ folder of the old code (main branch)")
    ap.add_argument("--folder", help="data folder, as --folder for training")
    ap.add_argument("--out", help="output .npz")
    ap.add_argument("--checkpoint", default="", help="weights file; default: name used by training")
    ap.add_argument("--nevts", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=8)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--layer_scale", action="store_true")
    ap.add_argument("--simple", action="store_true")
    ap.add_argument("--talking_head", action="store_true")
    ap.add_argument("--fine_tune", action="store_true")
    ap.add_argument("--mode", default="generator")
    flags = ap.parse_args()
    flags.dataset = "lhcHI"
    if not flags.compare and not (flags.impl and flags.folder and flags.out):
        ap.error("give --compare OLD NEW, or --impl, --folder and --out")
    if flags.impl == "old" and not flags.old:
        ap.error("--impl old needs --old <path to old scripts/>")
    return flags


def run(flags):
    if flags.impl == "old":
        sys.path.insert(0, os.path.abspath(flags.old))
        import utils
        from PET_lhcHI import PET_lhcHI
        Loader, get_model_name = utils.lhcHIDataLoader, utils.get_model_name
    else:
        from hi_omnilearn.data.loader import lhcHIDataLoader as Loader
        from hi_omnilearn.model.pet_hi import PET_lhcHI
        from hi_omnilearn._upstream.utils import get_model_name

    loader = Loader(os.path.join(flags.folder, "lhcHI", "val_lhcHI.h5"))
    model = PET_lhcHI(
        num_feat=loader.num_feat, num_jet=loader.num_jet, num_classes=loader.num_classes,
        num_part=loader.num_part, local=flags.local, num_layers=flags.num_layers,
        simple=flags.simple, layer_scale=flags.layer_scale,
        talking_head=flags.talking_head, mode=flags.mode,
    )
    ckpt = flags.checkpoint or os.path.join(
        flags.folder, "checkpoints", get_model_name(flags, flags.fine_tune))
    model.load_weights(ckpt, skip_mismatch=True)  # as in evaluate

    n = flags.nevts
    mask = loader.mask[:n]
    m3 = mask[..., None].astype(np.float32)
    X = loader.preprocess(loader.X[:n], mask).astype(np.float32)
    jet = loader.preprocess_jet(loader.jet[:n]).astype(np.float32)

    rng = np.random.RandomState(0)  # identical inputs in both processes
    t = rng.uniform(0.05, 0.95, (n, 1)).astype(np.float32)
    xt = ((X + rng.normal(size=X.shape)) * m3).astype(np.float32)
    jt = (jet + rng.normal(size=jet.shape)).astype(np.float32)
    y = np.zeros((n, 1), np.float32)

    out = {
        "X": X,
        "jet": jet,
        "X_reverted": loader.revert_preprocess(X.copy(), mask),
        "jet_reverted": loader.revert_preprocess_jet(jet.copy()),
        "part_net": model.model_part([xt, xt[:, :, :2], m3, jet, t, y], training=False).numpy(),
        "jet_net": model.model_jet([jt, t, y], training=False).numpy(),
        "ema_part_net": model.evaluate_models(
            model.ema_head, model.ema_body, xt, jet, m3, t, y).numpy(),
        "ema_jet_net": model.ema_jet([jt, t, y], training=False).numpy(),
    }
    np.savez(flags.out, **out)
    print(f"[{flags.impl}] wrote {flags.out} from checkpoint {ckpt}")


def compare(old_path, new_path):
    old, new = np.load(old_path), np.load(new_path)
    ok = set(old.files) == set(new.files)
    for k in sorted(old.files):
        if k not in new.files:
            print(f"{k:14s} MISSING in new")
            continue
        a, b = old[k], new[k]
        same = a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-6)
        diff = np.max(np.abs(a - b)) if a.shape == b.shape else float("nan")
        print(f"{k:14s} {'OK  ' if same else 'DIFF'} shape {a.shape}  max |old-new| = {diff:.3g}")
        ok &= same
    print("PASS: identical within float tolerance" if ok else "FAIL: outputs differ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    f = parse()
    compare(*f.compare) if f.compare else run(f)
