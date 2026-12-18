"""Audit both fixed-fit bootstrap schemes from the saved predictions, without training.

This implementation uses multiplicity weights, sorted once per model. It does
not import src.analysis, src.uncertainty, scikit-learn, or fitted estimators.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261218
METRICS = ["f1", "precision", "recall", "ap", "brier", "hits20", "precision20"]


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(folder):
    rows = read(folder / "external_clean.csv")
    published = read(folder / "intervals.csv")
    y = np.array([int(row["y"]) for row in rows])
    tie = np.array([int(row["tie_key"]) for row in rows])
    groups = np.array([int(row["cluster"]) for row in rows])
    models = {}
    for label in ["LR", "RF"]:
        score = np.array([float(row[label]) for row in rows])
        order = np.lexsort((tie, -score))
        sorted_scores = score[order]
        ends = np.append(np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(y)-1)
        models[label] = (order, y[order], sorted_scores, ends)

    for method, key, seed in (("fixed", np.arange(len(rows)), SEED+401),
                              ("cluster", groups, SEED+402)):
        rng = np.random.default_rng(seed)
        units = len(np.unique(key))
        assert np.array_equal(np.unique(key), np.arange(units))
        dist = {"LR": [], "RF": []}
        for _ in range(10000):
            w = np.bincount(rng.integers(0, units, size=units), minlength=units)[key]
            size = w.sum()
            k = size//5
            for model, (order, obs, score, ends) in models.items():
                counts = w[order]
                scanned = counts.cumsum()
                found = (counts*obs).cumsum()
                total = found[-1]
                predicted = score >= .50
                num = counts[predicted].sum()
                tp = (counts[predicted]*obs[predicted]).sum()
                precision = tp/num
                recall = tp/total
                f1 = 2*precision*recall/(precision+recall)
                # Skip absent score groups. A score tie contributes one precision value.
                keep = ends[scanned[ends] > 0]
                positive_mass = np.diff(found[keep], prepend=0)
                ap = ((found[keep]/scanned[keep])*positive_mass).sum()/total
                brier = np.average((score-obs)**2, weights=counts)
                edge = np.searchsorted(scanned, k)
                hits = found[edge]-(scanned[edge]-k)*obs[edge]
                dist[model].append((f1,precision,recall,ap,brier,hits,hits/k))
        dist = {k:np.array(v) for k,v in dist.items()}
        dist["RF-LR"] = dist["RF"] - dist["LR"]
        checked = 0
        for r in published:
            if r["method"] != method:
                continue
            sample = dist[r["model"]][:, METRICS.index(r["metric"])]
            reported = [float(r[f]) for f in ("low","median","high")]
            np.testing.assert_allclose(np.percentile(sample,[2.5,50,97.5]), reported,
                                       rtol=0, atol=1e-12,
                                       err_msg=f"{method}/{r['model']}/{r['metric']}")
            checked += 1
        assert checked == (21 if method == "fixed" else 18)
        print(f"PASS  {method}: {units} units, 10,000 draws, {checked} intervals and medians.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    run(parser.parse_args().results)
