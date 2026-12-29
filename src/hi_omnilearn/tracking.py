"""Weights & Biases logging for training and validation (optional, --wandb).

Only Horovod rank 0 talks to wandb: the other ranks never import it. Training
(hi_omnilearn.train) creates the run and logs one row per epoch; validation
(hi_omnilearn.evaluate) reopens the same run and adds the sample-quality
metrics, plots and result files. The run id is kept in
<run folder>/checkpoints/<checkpoint name>_wandb_id.txt, so a training job that
is resubmitted with --resume, and the later validation job, continue the same
run. Under a sweep, `wandb agent` sets WANDB_RUN_ID, which then takes precedence.

The helpers that turn validation results into flat metrics are plain Python and
need neither wandb nor TensorFlow.

Provenance: thesis team.
"""
import glob
import math
import os


# ------------------------------------------------------------------ arguments
def add_wandb_arguments(parser):
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases (rank 0 only)")
    parser.add_argument(
        "--wandb_project",
        default=os.environ.get("WANDB_PROJECT", "hi-omnilearn"),
        help="wandb project (default: $WANDB_PROJECT or hi-omnilearn)",
    )
    parser.add_argument(
        "--wandb_entity",
        default=os.environ.get("WANDB_ENTITY"),
        help="wandb user or team (default: $WANDB_ENTITY or your default entity)",
    )


def run_id_file(out_dir, checkpoint_name):
    return os.path.join(out_dir, "checkpoints", checkpoint_name.replace(".weights.h5", "_wandb_id.txt"))


# ------------------------------------------------------------------ runs
def start_run(flags, id_file, reuse_id, job_type, config=None, tags=None):
    """wandb.init on rank 0. Reuses the run id from WANDB_RUN_ID (sweep agent) or,
    if reuse_id, from id_file; otherwise wandb creates a new run. Writes the id to id_file."""
    import wandb

    run_id = os.environ.get("WANDB_RUN_ID")
    if run_id is None and reuse_id and os.path.exists(id_file):
        with open(id_file) as f:
            run_id = f.read().strip() or None
    run = wandb.init(
        project=flags.wandb_project,
        entity=flags.wandb_entity,
        id=run_id,
        resume="allow",
        job_type=job_type,
        config=config,
        tags=tags,
        dir=os.path.dirname(os.path.dirname(id_file)),  # the run folder
    )
    os.makedirs(os.path.dirname(id_file), exist_ok=True)
    with open(id_file, "w") as f:
        f.write(run.id)
    return run


def define_epoch_metrics(run):
    """Plot everything against the epoch, keep the minimum of the validation losses."""
    run.define_metric("epoch")
    run.define_metric("*", step_metric="epoch")
    for name in ("val/loss", "val/diff", "val/part", "val/jet", "val/loss_psi"):
        run.define_metric(name, step_metric="epoch", summary="min")


def epoch_row(logs):
    """Keras epoch logs -> wandb keys: train/<name> and val/<name>, scalars only."""
    row = {}
    for key, value in (logs or {}).items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if key.startswith("val_"):
            row["val/" + key[4:]] = value
        elif key in ("lr", "learning_rate"):
            continue  # logged per optimizer instead
        else:
            row["train/" + key] = value
    return row


def current_lr(optimizer):
    """Current learning rate of a (Horovod-wrapped) Keras optimizer, or None."""
    try:
        lr = optimizer.learning_rate
        # Keras 3 returns the current value; older Keras may return the schedule object
        if callable(lr) and not hasattr(lr, "numpy"):
            lr = lr(optimizer.iterations)
        return float(lr)
    except Exception:
        return None


# ------------------------------------------------------------------ validation results
def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _key(label):
    return str(label).replace("%", "pct").replace(" ", "_")


def _w1_block(out, prefix, block):
    """Per-feature W1 (gen, null, significance) plus means over the features."""
    gen, null, sig = [], [], []
    for feat, d in block.items():
        w1 = d.get("w1")
        if not w1:
            continue
        for k in ("gen", "null", "signif"):
            out[f"{prefix}/{_key(feat)}/w1_{k}"] = w1.get(k)
        gen.append(_num(w1.get("gen")))
        null.append(_num(w1.get("null")))
        sig.append(_num(w1.get("signif")))
    gen = [g for g in gen if g is not None]
    null = [n for n in null if n is not None]
    sig = [abs(s) for s in sig if s is not None]
    if gen:
        out[f"{prefix}/w1_gen_mean"] = sum(gen) / len(gen)
    if null:
        out[f"{prefix}/w1_null_mean"] = sum(null) / len(null)
    if sig:
        out[f"{prefix}/w1_signif_max_abs"] = max(sig)


def validation_summary(ext=None, clf=None):
    """Flatten the results of validation.metrics.run_metrics (ext) and
    validation.classifier.run_classifier_test (clf) into {wandb key: float}.

    'gen' is the generated sample vs truth A, 'null' is truth B vs truth A (the size of
    the metric from statistics alone), 'signif' = (gen - null) / combined error.
    Headline numbers without a prefix: fpd, kpd, clf_auc_llf, clf_auc_hlf."""
    out = {}
    if ext:
        for scope, d in (ext.get("fpd_kpd") or {}).items():
            for met in ("fpd", "kpd"):
                if met in d:
                    for k in ("gen", "gen_err", "null", "signif"):
                        out[f"metrics/{met}/{_key(scope)}/{k}"] = d[met].get(k)
        all_fk = (ext.get("fpd_kpd") or {}).get("all", {})
        for met in ("fpd", "kpd"):
            if met in all_fk:
                out[met] = all_fk[met].get("gen")

        _w1_block(out, "metrics/event", (ext.get("event") or {}).get("all", {}))
        _w1_block(out, "metrics/particle",
                  {f: b["all"] for f, b in (ext.get("particle") or {}).items() if "all" in b})

        pid = (ext.get("pid") or {}).get("all") or {}
        for k, d in pid.items():
            if k.startswith("dfrac_"):
                out[f"metrics/pid/{k[6:]}/dfrac"] = d.get("gen")
                out[f"metrics/pid/{k[6:]}/signif"] = d.get("signif")
    if clf:
        for kind in ("llf", "hlf"):
            for other in ("gen", "B"):
                d = clf.get(f"{kind}_{other}_vs_A")
                if d:
                    out[f"classifier/{kind}_{other}_vs_A/auc"] = d.get("auc_mean")
            d = clf.get(f"{kind}_gen_vs_A")
            if d:
                out[f"clf_auc_{kind}"] = d.get("auc_mean")
    return {k: v for k, v in ((k, _num(v)) for k, v in out.items()) if v is not None}


def log_validation(run, flags, ext=None, clf=None, json_files=()):
    """Write the validation summary to the run, upload the PNG plots and result files."""
    import wandb

    summary = validation_summary(ext, clf)
    summary["eval/nevts"] = flags.nevts
    run.summary.update(summary)

    images = {}
    for path in sorted(glob.glob(os.path.join(flags.plot_folder, "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        images["plots/" + name.replace("lhcHI_", "", 1)] = wandb.Image(path)
    if images:
        run.log(images)
    for path in json_files:
        if os.path.exists(path):
            run.save(path, base_path=os.path.dirname(path), policy="now")
    return summary
