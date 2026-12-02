"""SMOGN-style oversampling for imbalanced regression.

Follows Branco, Torgo & Ribeiro (2017), "SMOGN: a pre-processing approach for
imbalanced regression": for each synthetic sample a seed and one of its k
nearest neighbours (from the same target bin) are drawn.

* If the neighbour is within the seed's "safe" distance (half the median
  distance from the seed to its k neighbours), SmoteR interpolation is used:
  features are interpolated with a random gap per attribute and the target is
  the distance-weighted average of the two targets.
* Otherwise Gaussian noise is added to the seed (features and target).

The paper says SMOGN was used so that the "input labelled data [is] uniformly
distributed between the complete MOS range from 1 to 5" and that tripling the
dataset worked best. We therefore set *uniform* per-bin targets over [1, 5]
and oversample until the dataset is ``ratio`` times its original size. No
original sample is removed. (The reference SMOGN uses a relevance function and
under-samples "normal" bins; with 82 sequences that would remove real data, so
we keep the uniform-target variant and document it.)

Features are the flattened padded (L x 3) sequences, as the paper gives no
other representation.
"""
from __future__ import annotations

import numpy as np

from .data import Dataset


def _bin_index(y, n_bins, lo=1.0, hi=5.0):
    edges = np.linspace(lo, hi, n_bins + 1)
    return np.clip(np.digitize(y, edges[1:-1]), 0, n_bins - 1)


def smogn_oversample(ds: Dataset, ratio: float = 3.0, n_bins: int = 4, k: int = 5,
                     pert: float = 0.02, seed: int = 0) -> Dataset:
    """Return a new Dataset with originals + synthetic samples (len ~= ratio*N)."""
    rng = np.random.default_rng(seed)
    n, L, F = ds.X.shape
    n_target = int(round(ratio * n))
    n_new = n_target - n
    if n_new <= 0:
        return ds

    Xf = ds.X.reshape(n, -1).astype(np.float64)
    col_std = Xf.std(0)
    col_std[col_std == 0] = 1.0
    Z = Xf / col_std                              # distances on standardised features
    col_min, col_max = Xf.min(0), Xf.max(0)
    y, y_eval = ds.y.astype(np.float64), ds.y_eval.astype(np.float64)
    # real length of every sequence (index after the last non-padding second)
    valid = np.abs(ds.X).sum(-1) > 0
    lengths = np.where(valid.any(1), L - np.argmax(valid[:, ::-1], axis=1), 0)
    y_std = y.std() if y.std() > 0 else 1.0

    bins = _bin_index(y, n_bins)
    counts = np.bincount(bins, minlength=n_bins)
    nonempty = np.flatnonzero(counts)
    # uniform target per non-empty bin; distribute the budget over deficits
    per_bin = n_target / len(nonempty)
    deficit = np.array([max(per_bin - counts[b], 0.0) for b in nonempty])
    if deficit.sum() == 0:
        deficit = np.ones(len(nonempty))
    alloc = np.floor(deficit / deficit.sum() * n_new).astype(int)
    alloc[np.argsort(-deficit)[: n_new - alloc.sum()]] += 1

    new_X, new_y, new_ye, new_src = [], [], [], []
    for b, n_b in zip(nonempty, alloc):
        members = np.flatnonzero(bins == b)
        if n_b == 0:
            continue
        if len(members) > 1:
            Dm = np.linalg.norm(Z[members, None, :] - Z[None, members, :], axis=-1)
        for _ in range(n_b):
            i_local = rng.integers(len(members))
            i = members[i_local]
            use_noise, p = True, pert          # single-member bin -> noise only
            if len(members) > 1:
                d_row = Dm[i_local].copy()
                d_row[i_local] = np.inf
                kk = min(k, len(members) - 1)
                nn_local = np.argsort(d_row)[:kk]
                safe = np.median(d_row[nn_local]) / 2.0     # SMOGN "maxD"
                j_local = rng.choice(nn_local)
                j = members[j_local]
                # identical inputs (same HRC) have distance 0 -> interpolate targets only
                use_noise = safe > 0 and d_row[j_local] >= safe
                if safe > 0:
                    p = min(pert, safe)
            if use_noise:
                x_new = Xf[i] + rng.normal(0, p * col_std)
                new_len = lengths[i]
                y_new = y[i] + rng.normal(0, p * y_std)
                ye_new = y_eval[i] + (y_new - y[i])
            else:  # SmoteR interpolation
                gap = rng.random(Xf.shape[1])
                x_new = Xf[i] + gap * (Xf[j] - Xf[i])
                new_len = int(round(lengths[i] + rng.random() * (lengths[j] - lengths[i])))
                z_new = x_new / col_std
                d1, d2 = np.linalg.norm(z_new - Z[i]), np.linalg.norm(z_new - Z[j])
                w = d2 / (d1 + d2) if d1 + d2 > 0 else 0.5
                y_new = w * y[i] + (1 - w) * y[j]
                ye_new = w * y_eval[i] + (1 - w) * y_eval[j]
            # keep padding exactly zero after the synthetic sequence's length,
            # so padding stays right-aligned (needed for masks, and no fake seconds)
            x_new = np.clip(x_new, col_min, col_max).reshape(L, F)
            x_new[new_len:] = 0.0
            new_X.append(x_new.ravel())
            new_y.append(np.clip(y_new, 1.0, 5.0))
            new_ye.append(np.clip(ye_new, 1.0, 5.0))
            new_src.append(i)

    new_X = np.asarray(new_X, np.float32).reshape(-1, L, F)
    meta_new = ds.meta.iloc[new_src].copy().reset_index(drop=True)
    meta_new["synthetic"] = True
    meta_new["pvs_id"] = [f"syn{seed}_{t}_from_{p}" for t, p in enumerate(meta_new.pvs_id)]
    if "group" in meta_new:
        # synthetic samples form their own groups -> a split made AFTER
        # augmentation can put them on the other side of their seed (leak)
        meta_new["group"] = [f"syn{seed}_{t}" for t in range(len(meta_new))]

    import pandas as pd
    return Dataset(
        np.concatenate([ds.X, new_X]),
        np.concatenate([ds.y, np.asarray(new_y, np.float32)]),
        np.concatenate([ds.y_eval, np.asarray(new_ye, np.float32)]),
        pd.concat([ds.meta, meta_new], ignore_index=True),
        ds.name + f"+smogn{ratio:g}",
    )
