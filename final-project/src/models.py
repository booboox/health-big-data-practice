"""Shared splits, fixed models, binary metrics and a label-free tie breaker."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer

from .data import SEED, FEATURES

MODELS = ("LR", "RF")


def arrays(frame):
    return frame[FEATURES].to_numpy(float), frame.y.to_numpy(int)


def make_models():
    return (
        # Keep the standardised values unchanged. CSR avoids spurious BLAS
        # matmul warnings on some macOS Accelerate/NumPy combinations.
        make_pipeline(StandardScaler(), FunctionTransformer(csr_matrix), LogisticRegression(
            C=1.0, penalty="l2", solver="lbfgs", tol=1e-8, max_iter=5000)),
        RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                               bootstrap=True, n_jobs=1, random_state=SEED)
    )


def fit_pair(x, y, test):
    return np.column_stack([model.fit(x, y).predict_proba(test)[:, 1] for model in make_models()])


def folds_for(frame, seed=SEED, by_structure=False):
    y = frame.y.to_numpy()
    group = frame.group.to_numpy()
    folds = np.zeros(len(frame), dtype=int)
    if by_structure:
        # Randomise component IDs for deterministic tie-breaking in the greedy assignment.
        cluster = frame.cluster.to_numpy()
        labels = np.random.default_rng(seed).permutation(np.unique(cluster))[cluster]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=False)
        for fold, (_, valid) in enumerate(splitter.split(y, y, labels), 1):
            folds[valid] = fold
    else:
        # Stratify independent descriptor groups (all labels agree within each group).
        _, reps, ix = np.unique(group, return_index=True, return_inverse=True)
        if not np.array_equal(y[reps][ix], y):
            raise ValueError("Heterogeneous groups need a grouped splitter.")
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (_, valid) in enumerate(splitter.split(reps, y[reps]), 1):
            folds[np.isin(ix, valid)] = fold
    assert set(folds) == {1, 2, 3, 4, 5}
    for i in range(1, 6):
        assert not set(group[folds == i]) & set(group[folds != i])
        if by_structure:
            assert not set(cluster[folds == i]) & set(cluster[folds != i])
    return folds


def cross_fit(x, y, folds):
    oof = np.full((len(y), 2), np.nan)
    for f in range(1, 6):
        valid = folds == f
        oof[valid] = fit_pair(x[~valid], y[~valid], x[valid])
    assert np.isfinite(oof).all()
    return oof


def threshold_on_dev(y, score):
    grid = np.arange(10, 91) / 100
    pred = score[None, :] >= grid[:, None]
    f1s = 2 * (pred @ y) / (pred.sum(axis=1) + y.sum())
    return float(grid[np.flatnonzero(f1s == f1s.max())[-1]])


def confusion(y, score, threshold=0.50):
    pred = score >= threshold
    tp = int(pred @ y)
    fp = int(pred.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return tp, fp, fn, tn


def measures(y, score, threshold=0.50):
    y = np.asarray(y, dtype=int)
    tp, fp, fn, tn = confusion(y, score, threshold)
    two = 0 < y.sum() < len(y)
    return dict(n=len(y), positives=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(fp+tn) if fp+tn else np.nan,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
                accuracy=(tp+tn)/len(y),
                ap=average_precision_score(y, score) if two else np.nan,
                auc=roc_auc_score(y, score) if two else np.nan,
                brier=np.mean((y-score)**2), mean_score=score.mean())


def tie_keys(n):
    """Do not use file order for ties. The source is partially sorted on the target."""
    return np.random.default_rng(SEED + 301).permutation(n)


def rank_order(score, tie):
    return np.lexsort((tie, -score))


def ranking(y, score, tie, k):
    order = rank_order(score, tie)
    hits = int(y[order[:k]].sum())
    cutoff = score[order[k-1]]
    above = score > cutoff
    tied = score == cutoff
    slots = k-int(above.sum())
    base = int(y[above].sum())
    good = int(y[tied].sum())
    bad = int(tied.sum())-good
    return dict(n=len(y), k=k, hits=hits, missed=int(y.sum())-hits, precision=hits/k,
                recall=hits/y.sum(), lift=hits/k/y.mean(), random_mean=k*y.mean(),
                cutoff=cutoff, boundary_size=int(tied.sum()), boundary_slots=slots,
                hits_low=base+max(0, slots-bad), hits_high=base+min(good, slots))
