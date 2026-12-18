"""Execute the frozen comparisons and write row-level evidence plus summary tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import hypergeom
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .data import ROOT, SEED, FEATURES, load
from .models import (MODELS, arrays, cross_fit, fit_pair, folds_for, make_models,
                     measures, rank_order, ranking, threshold_on_dev, tie_keys)
from .uncertainty import QUANTITIES, fixed, intervals, paired, resample_fits


def write(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False, lineterminator="\n")


def audit(c, dest):
    d, e, ex = c.dev, c.ext, c.clean
    info = dict(
        development=len(d), development_rb=int(d.y.sum()), development_groups=d.group.nunique(),
        development_clusters=d.cluster.nunique(), external=len(e), external_rb=int(e.y.sum()),
        feature_cells=int(d[FEATURES].size), equal_development_labels=len(d),
        descriptor_missing=int(d[FEATURES].isna().sum().sum()+e[FEATURES].isna().sum().sum()),
        unique_numeric_patterns=int(pd.concat([d, e]).group.nunique()),
        same_vector=int(e.same_vector.sum()), same_structure=int(e.same_structure.sum()),
        same_cas=int(e.same_cas.sum()), both=int((e.same_structure & e.same_cas).sum()),
        external_missing_cas=int((e.cas == "-").sum()),
        external_invalid_other_cas=int((~e.valid_cas & (e.cas != "-")).sum()),
        cross_matches=int(e.cross_match.sum()), discordant=int(e.discordant_label.sum()),
        within_external_after_match=int(e.repeat_after_match.sum()),
        clean_n=len(ex), clean_rb=int(ex.y.sum()), clean_clusters=ex.cluster.nunique(),
        largest_clean_cluster=int(ex.cluster.value_counts().max()),
        clean_outside_range=int(ex.outside_range.sum()), clean_sim_median=float(ex.max_similarity.median()),
        original_split_group_overlap=int((d.groupby("group").Status.nunique()>1).sum()))
    (dest / "audit.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    keepcols = ["id","cas","valid_cas","group","connectivity","Class","same_vector","same_structure",
                "same_cas","cross_match","matching_dev_id","discordant_label","repeat_after_match",
                "structure_only","keep","cluster","max_similarity","nearest_dev_id","outside_range"]
    write(dest / "external_audit.csv", e[keepcols])
    write(dest / "development_duplicates.csv", d.loc[d.group.duplicated(False),
          ["id", "Status","group","cas","connectivity","Class"]].sort_values(["group", "id"]))
    desc = []
    for cohort, frame in [("dev", d), ("external_clean", ex)]:
        for idx, name in enumerate(FEATURES, 1):
            s = frame[name]
            desc.append(dict(cohort=cohort, column=idx, name=name, unique=s.nunique(), missing=s.isna().sum(),
                             minimum=s.min(), q25=s.quantile(.25), median=s.median(), q75=s.quantile(.75),
                             maximum=s.max(), median_RB=s[frame.y == 1].median(),
                             median_NRB=s[frame.y == 0].median(), zeros=(s==0).sum()))
    write(dest / "descriptors.csv", desc)
    counts = []
    for cohort, data in [("dev",d),("external_raw",e),("external_clean",ex)]:
        for subgroup, frame in [("all",data),("nX=0",data[data.nX==0]),("nX>0",data[data.nX>0])]:
            counts.append(dict(dataset=cohort, subgroup=subgroup, n=len(frame), rb=frame.y.sum(),
                               nrb=len(frame)-frame.y.sum(), prev=frame.y.mean()))
    write(dest / "counts.csv", counts)


def internal_run(x, y, folds):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return cross_fit(x, y, folds)


def metric_rows(scenario, y, scores, cutoffs=(.5, .5)):
    return [dict(scenario=scenario, model=model, threshold=cutoffs[j],
                 **measures(y, scores[:, j], cutoffs[j])) for j, model in enumerate(MODELS)]


def predictions(frame, scores, thresholds):
    out = frame[["id", "group", "cluster", "y", "nX"]].copy()
    for j, model in enumerate(MODELS):
        out[model] = scores[:, j]
        out[f"{model}_call"] = (scores[:, j] >= .50).astype(int)
        if thresholds is not None:
            out[f"{model}_dev_cut_call"] = (scores[:, j] >= thresholds[j]).astype(int)
    return out


def internal(c, dest, jobs):
    d = c.dev
    x, y = arrays(d)
    folds = [folds_for(d, SEED+i) for i in range(20)]
    structural = folds_for(d, by_structure=True)
    unique = ~d.group.duplicated().to_numpy()
    # Preserve row order across repeated runs, and do not parallelise individual trees.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        outputs = Parallel(n_jobs=jobs, verbose=5)(
            delayed(internal_run)(x, y, f) for f in folds + [structural])
    primary, stress = outputs[0], outputs[-1]
    dedup = internal_run(x[unique], y[unique], folds[0][unique])
    oof = predictions(d, primary, None)
    oof["fold"] = folds[0]
    oof["structural_fold"] = structural
    for j, model in enumerate(MODELS):
        oof[model+"_structural"] = stress[:, j]
        oof.loc[unique, model+"_dedup"] = dedup[:, j]
    write(dest / "oof.csv", oof)
    repeat_rows, split_rows = [], []
    for i, f in enumerate(folds):
        repeat_rows.extend([dict(repeat=i+1, split_seed=SEED+i, **r)
                            for r in metric_rows("oof", y, outputs[i])])
    for tag, f, ps in [("oof", folds[0], primary), ("structure_oof", structural, stress)]:
        for k in range(1, 6):
            v = f == k
            mx = c.dev_sim[np.ix_(v, ~v)].max(axis=1)
            for row in metric_rows(tag, y[v], ps[v]):
                split_rows.append(dict(fold=k, highest_similarity=mx.max(), ge70=int((mx>=.7).sum()),
                                       n_groups=d.loc[v,"group"].nunique(), **row))
            if tag == "structure_oof":
                assert (mx < .70).all()
    write(dest / "folds.csv", split_rows)
    write(dest / "repeat_metrics.csv", repeat_rows)
    # Per-row predictions let readers audit all 20 paired comparisons independently.
    long = pd.concat([pd.DataFrame(dict(repeat=i+1, id=d.id, fold=f,
                                        LR=outputs[i][:,0], RF=outputs[i][:,1]))
                      for i, f in enumerate(folds)], ignore_index=True)
    long.to_csv(dest/"repeat_scores.csv.gz", index=False, lineterminator="\n",
                compression={"method":"gzip","compresslevel":6,"mtime":0})
    rows = (metric_rows("oof", y, primary) + metric_rows("structure_oof", y, stress) +
            metric_rows("dedup_oof", y[unique], dedup))
    # A constant score uses only the training-fold prior, so every call is NRB.
    constant = np.full_like(y, 0., dtype=float)
    for k in range(1, 6):
        constant[folds[0] == k] = y[folds[0] != k].mean()
    rows.append(dict(scenario="oof", model="majority", threshold=.5, **measures(y,constant)))
    thresholds = [threshold_on_dev(y, primary[:, j]) for j in range(2)]
    return rows, thresholds


def error_tables(ex, p, dest):
    y = ex.y.to_numpy()
    rows = []
    groups = [("nX=0",ex.nX==0), ("nX>0",ex.nX>0),
              ("similarity<0.50",ex.max_similarity<.50),
              ("similarity>=0.50",ex.max_similarity>=.50),
              ("outside_range",ex.outside_range), ("within_range",~ex.outside_range),
              ("similarity>=0.70",ex.max_similarity>=.70),
              ("similarity<0.70",ex.max_similarity<.70)]
    for label, take in groups:
        rows.extend(metric_rows(label, y[take], p[take]))
    write(dest / "subgroups.csv", rows)
    # Mutually exclusive cell counts stratified by true label.
    counts = []
    for lab in [1,0]:
        for a in [1,0]:
            for b in [1,0]:
                ix = (y==lab) & ((p[:,0]>=.5)==a) & ((p[:,1]>=.5)==b)
                counts.append(dict(y=lab, LR=a, RF=b, n=int(ix.sum())))
    write(dest / "joint_calls.csv", counts)
    calibration = []
    for j, model in enumerate(MODELS):
        bins = np.searchsorted([.2,.4,.6,.8],p[:,j],side="right")
        for i in range(5):
            select = bins==i
            if select.any():
                calibration.append(dict(model=model, lower=i/5, upper=(i+1)/5,
                                        n=int(select.sum()), positives=int(y[select].sum()),
                                        mean_score=p[select,j].mean(), observed=y[select].mean()))
    write(dest / "calibration.csv", calibration)


def external(c, dest, rows, thresholds):
    x, y = arrays(c.dev)
    xe, ye = arrays(c.ext)
    unique = ~c.dev.group.duplicated().to_numpy()
    fitted = make_models()
    scores = np.column_stack([m.fit(x,y).predict_proba(xe)[:,1] for m in fitted])
    subset_scores = fit_pair(x[unique], y[unique], xe)
    lr, rf = fitted
    weights = lr[-1].coef_[0]
    # Cross-check the logit by elementwise summation (independent of sparse matmul).
    from scipy.special import expit
    manual = expit((lr[0].transform(xe)*weights).sum(axis=1)+lr[-1].intercept_[0])
    np.testing.assert_allclose(scores[:,0], manual, atol=1e-12, rtol=0)
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    write(dest/"fitted_features.csv", pd.DataFrame(dict(
        name=FEATURES, dev_mean=lr[0].mean_, dev_scale=lr[0].scale_, lr_standardized_coef=weights,
        rf_impurity_importance=rf.feature_importances_)))
    (dest/"fit.json").write_text(json.dumps(dict(
        lr_intercept=float(lr[-1].intercept_[0]), lr_iterations=int(lr[-1].n_iter_[0]),
        seed=SEED, trees=rf.n_estimators, threshold_LR=thresholds[0], threshold_RF=thresholds[1],
        max_manual_score_error=float(abs(manual-scores[:,0]).max())),indent=2)+"\n", encoding="utf-8")
    k = c.ext.keep.to_numpy()
    so = c.ext.structure_only.to_numpy()
    p, yt = scores[k], ye[k]
    rows += metric_rows("external_raw", ye, scores)
    rows += metric_rows("external_structure_only", ye[so], scores[so])
    rows += metric_rows("external_clean", yt, p)
    rows += metric_rows("external_dev_threshold", yt, p, thresholds)
    rows += metric_rows("external_dedup_train", yt, subset_scores[k])
    rows.append(dict(scenario="external_clean", model="majority", threshold=.5,
                     **measures(yt, np.full(len(yt), y.mean()))))
    write(dest/"metrics.csv", rows)
    write(dest/"external_scores_all.csv", predictions(c.ext, scores, thresholds).assign(
        keep=c.ext.keep, LR_dedup=subset_scores[:,0], RF_dedup=subset_scores[:,1]))
    ex = c.clean
    individual = predictions(ex, p, thresholds)
    tie = tie_keys(len(ex))
    individual["tie_key"] = tie
    individual["max_similarity"] = ex.max_similarity
    individual["outside_range"] = ex.outside_range
    budgets, cum = [], pd.DataFrame({"k":np.arange(1,len(ex)+1)})
    cum["expected_random"] = cum.k*yt.mean()
    for j, model in enumerate(MODELS):
        order = rank_order(p[:,j],tie)
        individual[model+"_rank"] = np.argsort(order)+1
        cum[model] = np.cumsum(yt[order])
        for pct in [10,20,30,50]:
            slots = len(ex)*pct//100
            rand_low, rand_high = hypergeom.ppf([.025,.975],len(ex),yt.sum(),slots)
            budgets.append(dict(model=model, budget_pct=pct,
                                random_low=int(rand_low), random_high=int(rand_high),
                                **ranking(yt, p[:,j], tie, slots)))
    write(dest/"budget.csv", budgets)
    write(dest/"cumulative.csv", cum)
    write(dest/"external_clean.csv",individual)
    error_tables(ex, p, dest)
    return yt, p, tie


def evaluate(dest, n_jobs, refit_file):
    dest.mkdir(parents=True,exist_ok=True)
    c = load()
    audit(c,dest)
    rows, cuts = internal(c,dest,n_jobs)
    yt, p, tie = external(c,dest,rows,cuts)
    point = paired(yt,p,tie)
    ci1 = intervals(fixed(yt,p,tie,10000),point,"fixed")
    ci2 = intervals(fixed(yt,p,tie,10000,c.clean.cluster.to_numpy()),point,"cluster")
    if refit_file is None:
        dist = resample_fits(c,1000,n_jobs)
    else:
        dist = np.load(refit_file,allow_pickle=False)
    assert dist.shape == (1000,3,len(QUANTITIES)) and np.isfinite(dist).all()
    ci3 = intervals(dist,point,"refit")
    write(dest/"intervals.csv",pd.concat([ci1,ci2,ci3],ignore_index=True))
    # Retain the replicate summaries, not untrusted model pickles.
    boot = pd.DataFrame({m+"_"+metric:dist[:,j,k] for j,m in enumerate([*MODELS,"diff"])
                         for k,metric in enumerate(QUANTITIES)})
    boot.insert(0,"replicate",np.arange(1,len(boot)+1))
    write(dest/"refit_replicates.csv",boot)
    print("Validation rows:",len(yt),"RB:",yt.sum(),"development thresholds:",cuts)
    print(pd.DataFrame(rows)[["scenario","model","tp","fp","fn","tn","f1","ap"]].to_string(index=False))
    print("Done. See",dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=2,help="parallel fits, each using one thread")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--refit-file",type=Path,default=None,
                        help="optional 1000-replicate file from src.refit under this exact protocol")
    args = parser.parse_args()
    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("error",ConvergenceWarning)
        warnings.simplefilter("error",RuntimeWarning)
        evaluate(args.out,args.jobs,args.refit_file)


if __name__=="__main__":
    main()
