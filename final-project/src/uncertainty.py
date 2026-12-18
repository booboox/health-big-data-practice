"""Paired bootstrap with fixed fits, chemical component blocks and model refitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .data import SEED
from .models import arrays, fit_pair, rank_order, tie_keys, MODELS

QUANTITIES = ("f1", "precision", "recall", "ap", "brier", "hits20", "precision20")


def _fast_sample(y, p, tie):
    # Average precision is the sum of precision times recall increments at distinct scores.
    order = rank_order(p, tie)
    pred = p >= 0.50
    tp = pred @ y
    pos = y.sum()
    k = len(y)//5
    cumtp = y[order].cumsum()
    stops = np.r_[np.flatnonzero(np.diff(p[order])), len(y)-1]
    ap = np.sum(cumtp[stops]/(stops+1) * np.diff(np.r_[0, cumtp[stops]]))/pos
    return np.array([2*tp/(pred.sum()+pos), tp/max(1,pred.sum()), tp/pos, ap,
                     ((p-y)**2).mean(), cumtp[k-1], cumtp[k-1]/k])


def paired(y, p, tie):
    a = _fast_sample(y, p[:, 0], tie)
    b = _fast_sample(y, p[:, 1], tie)
    return np.stack([a, b, b-a])


def _resample_blocks(rng, groups):
    count = groups.max()+1
    multiplicity = np.bincount(rng.integers(count, size=count), minlength=count)
    return np.repeat(np.arange(len(groups)), multiplicity[groups])


def fixed(y, scores, tie, nboot, groups=None):
    out = np.empty((nboot, 3, len(QUANTITIES)))
    rng = np.random.default_rng(SEED + (401 if groups is None else 402))
    for i in range(nboot):
        ids = (rng.integers(len(y), size=len(y)) if groups is None
               else _resample_blocks(rng, groups))
        out[i] = paired(y[ids], scores[ids], tie[ids])
    return out


def refit_once(i, x, y, g, xt, yt, tie):
    rng = np.random.default_rng([SEED, 403, i])
    a = _resample_blocks(rng, g)
    b = rng.integers(len(yt), size=len(yt))
    scores = fit_pair(x[a], y[a], xt[b])
    return paired(yt[b], scores, tie[b])


def resample_fits(cohorts, n, jobs):
    x, y = arrays(cohorts.dev)
    xt, yt = arrays(cohorts.clean)
    tie = tie_keys(len(yt))
    g = cohorts.dev.group.to_numpy()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        ans = Parallel(n_jobs=jobs, verbose=5)(
            delayed(refit_once)(i, x, y, g, xt, yt, tie) for i in range(n))
    return np.array(ans)


def intervals(dist, point, method):
    rows = []
    for j, model in enumerate([*MODELS, "RF-LR"]):
        for idx, metric in enumerate(QUANTITIES):
            if method == "cluster" and metric == "hits20":
                # Resampling whole clusters changes sample size. Compare rates instead.
                continue
            values = dist[:, j, idx]
            lo, hi = np.quantile(values, [0.025, 0.975])
            rows.append(dict(method=method, B=len(values), model=model, metric=metric,
                             estimate=point[j, idx], low=lo, high=hi, median=np.median(values)))
    return pd.DataFrame(rows)
