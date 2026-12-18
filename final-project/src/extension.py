"""Five-model follow-up. Execute only on a Linux compute server."""
import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, rankdata
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import DMatrix, XGBClassifier

from .data import FEATURES, SEED, load
from .models import arrays, folds_for, make_models, measures, ranking, rank_order, tie_keys

NAMES = ['LR', 'DT', 'SVM', 'RF', 'XGB']


def association(x, y):
    """Absolute rank-biserial coefficient. Integer numerator avoids roundoff in ties."""
    n = int(y.sum())
    u2 = 2*rankdata(x, axis=0)[y == 1].sum(axis=0) - n*(n+1)
    pairs = n*(len(y)-n)
    return np.abs(u2-pairs)/pairs


def keep(x, y, k):
    # SelectKBest retains the last tied column. Decreasing rank encodes original order.
    order = np.argsort(-association(x, y), kind='stable')
    return np.sort(order[:k])


def ranks(x, y):
    return x.shape[1]-np.argsort(np.argsort(-association(x, y), kind='stable'))


def estimators(df, k):
    lr, rf = make_models()
    inner = folds_for(df)
    cv = [(np.where(inner != i)[0], np.where(inner == i)[0]) for i in range(1, 6)]
    def with_selection(estimator):
        if k == 41:
            return estimator
        return make_pipeline(SelectKBest(ranks, k=k), estimator)
    svm = with_selection(make_pipeline(StandardScaler(), SVC(C=1, kernel='rbf', gamma='scale')))
    return [with_selection(lr), with_selection(DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED)),
            CalibratedClassifierCV(svm, cv=cv, method='sigmoid', ensemble=False, n_jobs=1),
            with_selection(rf), with_selection(XGBClassifier(n_estimators=200, max_depth=3,
                learning_rate=.05, tree_method='hist', n_jobs=1, random_state=SEED))]


def save(out, name, data):
    pd.DataFrame(data).to_csv(out/(name+'.csv'), index=False, lineterminator='\n')


def describe(d, out):
    d = d.drop_duplicates('group')
    x, y = arrays(d)
    a, b = x[y == 1], x[y == 0]
    test = mannwhitneyu(a, b, alternative='two-sided', method='asymptotic', axis=0)
    summary = dict(feature=FEATURES, effect=2*test.statistic/(len(a)*len(b))-1,
                   p=test.pvalue, q=false_discovery_control(test.pvalue, method='bh'))
    for label, values in [('RB', a), ('NRB', b)]:
        for p in [25, 50, 75]:
            summary[f'{label}_{p}'] = np.percentile(values, p, axis=0)
    save(out, 'statistics', summary)
    save(out, 'correlations', d[FEATURES].corr(method='spearman').rename_axis('feature').reset_index())
    save(out, 'halogens', d.groupby(d.nX.gt(0).rename('has_X')).y.agg(['size','sum','mean']).reset_index())
    print('Unique groups:', len(d), len(a), len(b))


def explain(model, x, ex, out):
    engine = model.get_booster()
    inputs = DMatrix(x, nthread=1)
    shap = engine.predict(inputs, pred_contribs=True, approx_contribs=False).astype(float)
    margin = engine.predict(inputs, output_margin=True)
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=2e-5)
    np.testing.assert_allclose(expit(margin), model.predict_proba(x)[:,1], atol=1e-6)
    contributions = pd.DataFrame(shap, columns=FEATURES+['base'])
    contributions.insert(0, 'id', ex.id.to_numpy())
    contributions['margin'] = margin
    save(out, 'shap', contributions)
    save(out, 'external_features', ex[['id']+FEATURES])
    save(out, 'importance', pd.DataFrame(dict(feature=FEATURES,
         mean_abs=np.abs(shap[:,:-1]).mean(axis=0))).sort_values('mean_abs', ascending=False))
    print('Max TreeSHAP residual:', np.abs(shap.sum(axis=1)-margin).max())


def intervals(y, scores):
    rng = np.random.default_rng(SEED+42)
    pred = (scores >= .5).astype(float)
    f = lambda w: 2*(w @ (pred*y[:,None]))/((w @ pred)+(w @ y)[:,None])
    base = f(np.ones((1,len(y))))[0]
    sample = np.vstack([f(rng.multinomial(len(y),np.full(len(y),1/len(y)),500)) for _ in range(20)])
    lo, hi = np.quantile(sample-sample[:,0:1], [.025,.975], axis=0)
    return dict(model=NAMES, delta=base-base[0], low=lo, high=hi)


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    c = load()
    d, ex = c.dev, c.clean
    describe(d, out)
    folds = folds_for(d)
    xe, ye = arrays(ex)
    tie = tie_keys(len(ex))
    selection, summary, budget, pred = [], [], [], []
    for k in (41, 5, 10, 20):
        oof = np.full((len(d),5),np.nan)
        for fold in [1,2,3,4,5,0]:
            train = d.loc[folds != fold]
            x, y = arrays(train)
            test = arrays(d.loc[folds == fold])[0] if fold else xe
            cols = keep(x,y,k)
            selection.append(dict(k=k, fold=fold, features='|'.join(FEATURES[i] for i in cols)))
            fitted = [m.fit(x,y) for m in estimators(train,k)]
            scores = np.column_stack([m.predict_proba(test)[:,1] for m in fitted])
            if k != 41:
                for i, m in enumerate(fitted):
                    pipeline = m.calibrated_classifiers_[0].estimator if i == 2 else m
                    np.testing.assert_array_equal(pipeline[0].get_support(indices=True), cols)
            if fold:
                oof[folds == fold] = scores
            elif k == 41:
                explain(fitted[-1], xe, ex, out)
        assert np.isfinite(oof).all() and np.isfinite(scores).all()
        for stage, frame, probs in [('oof',d,oof),('external',ex,scores)]:
            result = frame[['id','y','nX']].copy()
            result['fold'] = folds if stage=='oof' else 0
            result['k'] = k
            for name, v in zip(NAMES, probs.T):
                result[name] = v
                summary.append(dict(stage=stage, model=name, k=k, **measures(frame.y.to_numpy(), v)))
            pred.append(result)
        if k == 41:
            save(out,'intervals',intervals(ye,scores))
            for name,v in zip(NAMES,scores.T):
                order = rank_order(v,tie)
                for n in (64,129,194,323):
                    selected = order[:n]
                    budget.append(dict(model=name, halogen_hits=int(ye[selected] @
                       (ex.nX.to_numpy()[selected]>0)), **ranking(ye,v,tie,n)))
        print('Completed five models with', k, 'features')
    save(out,'predictions',pd.concat(pred,ignore_index=True))
    save(out,'metrics',summary)
    save(out,'budget',budget)
    save(out,'selection',selection)
    print('Complete')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-fit', action='store_true', required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if platform.system()!='Linux':
        parser.error('Use a Linux compute server for fitting.')
    run(args.out)
