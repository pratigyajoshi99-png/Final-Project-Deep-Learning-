"""Evaluation protocol: nested group k-fold CV, SMOGN placement, held-out tests.

Protocol fixed after the review (comment 1):
  * outer k-fold cross-validation (default 5) gives the test folds;
  * early stopping uses an *inner* split of the training folds only;
  * everything is repeated over several seeds (fold assignment AND network
    initialisation change with the seed); we report mean +- std over all
    fold x seed runs and the pooled out-of-fold score per seed.

Folds are formed over *groups*, never over rows:
  * ``group_by="pvs"``: the PC and mobile rating of one PVS stay together
    (matters for the stacked PC+Mobile setting and for cross-device);
  * ``group_by="hrc"``: all PVSs sharing an HRC stay together. The (Q,D,S)
    input depends only on the HRC, so PVSs with the same HRC but different
    source content have *identical* inputs. Grouping by HRC measures
    generalisation to unseen streaming conditions.

SMOGN placement (review comment 2):
  * ``none``   no augmentation;
  * ``inside`` augmentation of the inner training part only (no leakage);
  * ``before`` augmentation of the whole dataset before splitting - synthetic
               interpolations of test sequences can land in training (leak).
               Test metrics are computed on original test samples
               (``rmse``) and on all test samples incl. synthetic ones
               (``rmse_all``).
The ``paper`` protocol is our best guess of what the paper did: SMOGN before
the split, 5-fold CV, early stopping on the same fold that is reported.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .data import Dataset
from .models import make_model
from .smogn import smogn_oversample


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return dict(rmse=np.nan, pcc=np.nan, scc=np.nan, n=len(y))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    if np.std(p) < 1e-9 or np.std(y) < 1e-9:
        return dict(rmse=rmse, pcc=np.nan, scc=np.nan, n=len(y))
    return dict(rmse=rmse, pcc=float(pearsonr(y, p)[0]), scc=float(spearmanr(y, p)[0]), n=len(y))


# --------------------------------------------------------------------------
# Group splits
# --------------------------------------------------------------------------
def set_groups(ds: Dataset, group_by: str) -> Dataset:
    ds.meta["group"] = ds.meta["pvs_id"] if group_by == "pvs" else ds.meta["hrc"]
    return ds


def group_kfold(groups, n_folds: int, seed: int):
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n_folds)]


def group_holdout(groups, idx, frac: float, seed: int):
    """Split ``idx`` into (fit, val) with ~frac of the groups in val."""
    idx = np.asarray(idx)
    g = np.asarray(groups)[idx]
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(frac * len(uniq))))
    val_groups = set(uniq[:n_val])
    m = np.array([x in val_groups for x in g])
    return idx[~m], idx[m]


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def run_cv(ds: Dataset, model_names, cfgs, seeds=(0, 1, 2), n_folds=5, group_by="pvs",
           smogn_mode="inside", smogn_kwargs=None, inner_frac=0.2, protocol="nested",
           setting=None, log=print):
    """Returns (rows, oof): per (seed, fold, model) metrics and per-sample predictions."""
    smogn_kwargs = smogn_kwargs or {}
    setting = setting or {}
    ds = set_groups(ds, group_by)
    if protocol == "paper":
        smogn_mode = "before"
    rows, oof = [], []

    for seed in seeds:
        base = ds
        if smogn_mode == "before":
            base = smogn_oversample(ds, seed=seed, **smogn_kwargs)
        folds = group_kfold(base.meta["group"], n_folds, seed)
        for k, (tr, te) in enumerate(folds):
            if protocol == "paper":
                fit_idx, val_idx = tr, te           # early stopping on the reported fold
            else:
                fit_idx, val_idx = group_holdout(base.meta["group"], tr, inner_frac, seed * 100 + k)
            fit_ds, val_ds, te_ds = base.subset(fit_idx), base.subset(val_idx), base.subset(te)
            if smogn_mode == "inside":
                fit_ds = smogn_oversample(fit_ds, seed=seed * 100 + k, **smogn_kwargs)
            orig = ~te_ds.meta["synthetic"].to_numpy()

            for name in model_names:
                t0 = time.time()
                model = make_model(name, cfgs)
                # under the paper protocol val_ds IS the test fold: only models that
                # use it for early stopping may see it, never as training data
                uses_es = name in ("transformer", "gru", "lstm")
                model.fit(fit_ds, val_ds if (protocol != "paper" or uses_es) else None,
                          seed=seed * 100 + k)
                pred = model.predict(te_ds)
                m = metrics(te_ds.y_eval[orig], pred[orig])
                m_all = metrics(te_ds.y_eval, pred)
                row = dict(setting, model=name, seed=seed, fold=k, protocol=protocol,
                           smogn=smogn_mode, group_by=group_by, n_train=len(fit_ds),
                           n_val=len(val_ds), n_test=int(orig.sum()),
                           best_epoch=model.best_epoch, secs=round(time.time() - t0, 1),
                           **m, rmse_all=m_all["rmse"], pcc_all=m_all["pcc"],
                           scc_all=m_all["scc"])
                rows.append(row)
                for i in np.flatnonzero(orig):
                    oof.append(dict(setting, model=name, seed=seed, fold=k,
                                    pvs_id=te_ds.meta.pvs_id[i],
                                    context=te_ds.meta.context_eval[i],
                                    y=float(te_ds.y_eval[i]), pred=float(pred[i])))
                log(f"  {name:11s} seed={seed} fold={k} rmse={m['rmse']:.4f} "
                    f"pcc={m['pcc']:.4f} scc={m['scc']:.4f} ep={model.best_epoch} "
                    f"({row['secs']}s)")
    return pd.DataFrame(rows), pd.DataFrame(oof)


def run_cross_device_full(train_ds: Dataset, model_names, cfgs, seeds=(0, 1, 2),
                          group_by="pvs", smogn_mode="inside", smogn_kwargs=None,
                          inner_frac=0.2, setting=None, log=print):
    """Paper-style cross-device: train on all PVSs (device A), test on all (device B).

    Note the test inputs are the *same* sequences as in training - only the
    labels differ - so this measures label transfer, not generalisation.
    """
    smogn_kwargs = smogn_kwargs or {}
    setting = setting or {}
    ds = set_groups(train_ds, group_by)
    rows, oof = [], []
    for seed in seeds:
        fit_idx, val_idx = group_holdout(ds.meta["group"], np.arange(len(ds)), inner_frac, seed)
        fit_ds, val_ds = ds.subset(fit_idx), ds.subset(val_idx)
        if smogn_mode == "inside":
            fit_ds = smogn_oversample(fit_ds, seed=seed, **smogn_kwargs)
        for name in model_names:
            model = make_model(name, cfgs)
            model.fit(fit_ds, val_ds, seed=seed)
            pred = model.predict(ds)
            m = metrics(ds.y_eval, pred)
            rows.append(dict(setting, model=name, seed=seed, fold=-1, protocol="full",
                             smogn=smogn_mode, group_by=group_by, best_epoch=model.best_epoch,
                             n_train=len(fit_ds), n_test=len(ds), **m))
            log(f"  {name:11s} seed={seed} rmse={m['rmse']:.4f} pcc={m['pcc']:.4f}")
    return pd.DataFrame(rows), pd.DataFrame(oof)


# --------------------------------------------------------------------------
# Held-out databases
# --------------------------------------------------------------------------
def run_holdout(train_ds: Dataset, test_sets: dict, model_names, cfgs, seeds=(0, 1, 2),
                group_by="pvs", smogn_mode="inside", smogn_kwargs=None, inner_frac=0.2,
                setting=None, log=print):
    """Train on the full training databases, test on untouched databases."""
    smogn_kwargs = smogn_kwargs or {}
    setting = setting or {}
    ds = set_groups(train_ds, group_by)
    rows, preds = [], []
    for seed in seeds:
        fit_idx, val_idx = group_holdout(ds.meta["group"], np.arange(len(ds)), inner_frac, seed)
        fit_ds, val_ds = ds.subset(fit_idx), ds.subset(val_idx)
        if smogn_mode == "inside":
            fit_ds = smogn_oversample(fit_ds, seed=seed, **smogn_kwargs)
        for name in model_names:
            model = make_model(name, cfgs)
            model.fit(fit_ds, val_ds, seed=seed)
            for tname, tds in test_sets.items():
                p = model.predict(tds)
                m = metrics(tds.y_eval, p)
                rows.append(dict(setting, model=name, seed=seed, test_set=tname,
                                 best_epoch=model.best_epoch, **m))
                for i in range(len(tds)):
                    preds.append(dict(setting, model=name, seed=seed, test_set=tname,
                                      pvs_id=tds.meta.pvs_id[i], context=tds.meta.context_eval[i],
                                      y=float(tds.y_eval[i]), pred=float(p[i])))
                log(f"  {name:11s} seed={seed} test={tname:10s} rmse={m['rmse']:.4f} "
                    f"pcc={m['pcc']:.4f} scc={m['scc']:.4f}")
    return pd.DataFrame(rows), pd.DataFrame(preds)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def summarize(rows: pd.DataFrame, oof: pd.DataFrame | None, keys) -> pd.DataFrame:
    """mean/std over fold x seed runs, plus pooled out-of-fold metrics per seed."""
    keys = [k for k in keys if k in rows.columns]
    agg = rows.groupby(keys, dropna=False).agg(
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        pcc_mean=("pcc", "mean"), pcc_std=("pcc", "std"),
        scc_mean=("scc", "mean"), scc_std=("scc", "std"),
        runs=("rmse", "size"),
    ).reset_index()
    if "rmse_all" in rows and rows["rmse_all"].notna().any():
        extra = rows.groupby(keys, dropna=False).rmse_all.mean().rename("rmse_all_mean")
        agg = agg.merge(extra.reset_index(), on=keys)
    if oof is not None and len(oof):
        okeys = [k for k in keys if k in oof.columns]
        pooled = []
        for kv, g in oof.groupby(okeys + ["seed"], dropna=False):
            m = metrics(g.y, g.pred)
            pooled.append(dict(zip(okeys + ["seed"], kv), **m))
        pooled = pd.DataFrame(pooled).groupby(okeys, dropna=False).agg(
            pooled_rmse=("rmse", "mean"), pooled_rmse_std=("rmse", "std"),
            pooled_pcc=("pcc", "mean"), pooled_scc=("scc", "mean")).reset_index()
        agg = agg.merge(pooled, on=okeys, how="left")
    return agg


def fmt_pm(mean, std, nd=4):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if not pd.isna(std) else f"{mean:.{nd}f}"
