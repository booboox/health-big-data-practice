"""Independently reproduce E1–E7 and the E4 k=5 sensitivity analysis."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from models import GiniTree, SEED, auc, logistic_scores, stratified_folds


DEPTHS = (1, 2, 3, 5, 10, None)
TRAIN_SIZES = (40, 100, 200, 398)
NOISE_FEATURES = 300
BUDGETS = (1, 5, 20, 100, 200)


def write_csv(output, name, rows, columns):
    path = output / name
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    print(f'{path} ({len(rows)} rows)')


def load_wdbc(data):
    records = pd.read_csv(data / 'wdbc.csv')
    train = records['split'].eq('train').to_numpy()
    labels = records['malignant'].to_numpy()
    features = records.drop(columns=['sample_id', 'malignant', 'split']).to_numpy(float)
    assert (train.sum(), (~train).sum(), features.shape[1]) == (398, 171, 30)
    return features, labels, train


def e1(data, output):
    features, labels, train = load_wdbc(data)
    x_train, x_val, y_train, y_val = features[train], features[~train], labels[train], labels[~train]
    depth_rows = []
    for depth in DEPTHS:
        tree = GiniTree(x_train, y_train, max_depth=depth)
        p_train = tree.predict_probability(x_train)
        p_val = tree.predict_probability(x_val)
        depth_rows.append((
            depth if depth is not None else 'unlimited',
            auc(y_train, p_train), auc(y_val, p_val),
            ((p_train > 0.5) == y_train).mean(), ((p_val > 0.5) == y_val).mean(),
        ))
    write_csv(output, 'E1-complexity-recomputed.csv', depth_rows,
              ['depth', 'train_auc', 'validation_auc', 'train_accuracy', 'validation_accuracy'])

    learning_rows = []
    for repeat in range(10):
        rng = np.random.default_rng(SEED + repeat)
        order = rng.permutation(len(x_train))
        noise_train = rng.normal(size=(len(x_train), NOISE_FEATURES))
        noise_val = rng.normal(size=(len(x_val), NOISE_FEATURES))
        for n in TRAIN_SIZES:
            selected = order[:n]
            for k in (0, NOISE_FEATURES):
                a = np.column_stack((x_train, noise_train[:, :k]))[selected]
                b = np.column_stack((x_val, noise_val[:, :k]))
                y = y_train[selected]
                scores = logistic_scores(a, y, np.vstack([a, b]))
                learning_rows.append((repeat, n, k, auc(y, scores[:n]), auc(y_val, scores[n:])))
    write_csv(output, 'E1-sample-features-recomputed.csv', learning_rows,
              ['repeat', 'n', 'noise_features', 'train_auc', 'validation_auc'])


def e2(data, output):
    features, labels, train = load_wdbc(data)
    x_train, x_val, y_train, y_val = features[train], features[~train], labels[train], labels[~train]
    cv_rows = []
    for repeat in range(5):
        assignments = stratified_folds(y_train, SEED + repeat)
        for fold in range(5):
            valid = assignments == fold
            a, b = x_train[~valid], x_train[valid]
            ya, yb = y_train[~valid], y_train[valid]
            cv_rows.append((repeat, fold, 'tree', auc(yb, GiniTree(a, ya).predict_probability(b))))
            cv_rows.append((repeat, fold, 'logistic', auc(yb, logistic_scores(a, ya, b))))
    write_csv(output, 'E2-cv-recomputed.csv', cv_rows, ['repeat', 'fold', 'model', 'auc'])

    base_probs = GiniTree(x_train, y_train).predict_probability(x_val)
    base_auc = auc(y_val, base_probs)
    deletion_rows = []
    for i in range(len(y_train)):
        keep = np.arange(len(y_train)) != i
        probs = GiniTree(x_train[keep], y_train[keep]).predict_probability(x_val)
        deletion_rows.append((i, np.abs(probs - base_probs).mean(), auc(y_val, probs), base_auc))
    write_csv(output, 'E2-case-deletion-recomputed.csv', deletion_rows,
              ['removed_train_index', 'mean_absolute_probability_change', 'validation_auc', 'baseline_auc'])


def e3(data, output):
    features, labels, train = load_wdbc(data)
    rows = []
    for name, fit_features in [('all_X_leaky', features), ('training_only', features[train])]:
        scores = logistic_scores(features[train], labels[train], features[~train],
                                 c=.1, scaler_data=fit_features)
        rows.append((name, auc(labels[~train], scores), fit_features[:, 0].mean(), len(fit_features)))
    write_csv(output, 'E3-scaling-recomputed.csv', rows, ['scaler_fit', 'auc', 'first_feature_mean', 'n_seen'])


def select_by_anova(features, labels, k):
    center = features.mean(axis=0)
    total = ((features - center) ** 2).sum(axis=0)
    between = np.zeros(features.shape[1])
    for label in (0, 1):
        group = features[labels == label]
        between += len(group) * (group.mean(axis=0) - center) ** 2
    within = total - between
    assert np.all(within > 0)
    statistics = (len(labels) - 2) * between / within
    return np.sort(np.argsort(statistics, kind='stable')[-k:])


def e4(data, output):
    records = pd.read_csv(data / 'null-omics.csv')
    features = records.filter(like='gene_').to_numpy(float)
    labels = records['y'].to_numpy()
    assert features.shape == (180, 1000)
    for k, filename in [(20, 'E4-feature-selection-recomputed.csv'),
                        (5, 'E4-feature-selection-k5-recomputed.csv')]:
        rows = []
        for repeat in range(20):
            seed = SEED + repeat
            y = np.random.default_rng(seed).permutation(labels)
            assigned = stratified_folds(y, seed)
            selected_global = select_by_anova(features, y, k)
            for fold in range(5):
                valid = assigned == fold
                train = ~valid
                selected_fold = select_by_anova(features[train], y[train], k)
                for method, selected in [('global_selection_leaky', selected_global),
                                         ('fold_pipeline', selected_fold)]:
                    scores = logistic_scores(features[train][:, selected], y[train], features[valid][:, selected])
                    rows.append((repeat, fold, method, auc(y[valid], scores)))
        write_csv(output, filename, rows, ['repeat', 'fold', 'method', 'auc'])


def e5(data, output):
    records = pd.read_csv(data / 'repeated-patients.csv')
    features = records.filter(like='marker_').to_numpy(float)
    labels = records['y'].to_numpy()
    patients, groups = np.unique(records['patient_id'].to_numpy(), return_inverse=True)
    assert features.shape == (400, 40) and len(patients) == 100
    assert np.all(np.bincount(groups) == 4)
    class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
    assert all(len(indices) == 200 for indices in class_indices)
    assert records.groupby('patient_id')['y'].nunique().eq(1).all()

    rows = []
    for repeat in range(10):
        seed = SEED + repeat
        rng = np.random.RandomState(seed)
        shuffled = [indices[rng.permutation(len(indices))] for indices in class_indices]
        row_train = rng.permutation(np.concatenate([indices[:140] for indices in shuffled]))
        row_val = rng.permutation(np.concatenate([indices[140:] for indices in shuffled]))

        patient_order = np.random.RandomState(seed).permutation(len(patients))
        group_val_mask = np.isin(groups, patient_order[:30])
        group_train, group_val = np.flatnonzero(~group_val_mask), np.flatnonzero(group_val_mask)
        for method, a, b in [('row_split_leaky', row_train, row_val), ('group_split', group_train, group_val)]:
            assert len(a) == 280 and len(b) == 120 and np.intersect1d(a, b).size == 0
            distances = ((features[b, None, :] - features[None, a, :]) ** 2).sum(axis=2)
            nearest = a[np.argmin(distances, axis=1)]
            overlap = len(np.intersect1d(groups[a], groups[b]))
            same_patient = np.count_nonzero(groups[nearest] == groups[b])
            rows.append((repeat, method, overlap, auc(labels[b], labels[nearest]), same_patient))
    write_csv(output, 'E5-patient-split-recomputed.csv', rows,
              ['repeat', 'method', 'overlap_patients', 'auc', 'same_patient_neighbors'])


def trapezoidal_auc(y, scores):
    """Preserve the floating-point ranking of E6 candidates with tied AUCs."""
    order = np.argsort(scores, kind='stable')[::-1]
    ranked = scores[order]
    thresholds = np.r_[np.flatnonzero(np.diff(ranked)), len(y) - 1]
    tp = np.cumsum(y[order])[thresholds]
    fp = thresholds + 1 - tp
    if len(tp) > 2:
        corners = np.r_[True, (np.diff(fp, n=2) != 0) | (np.diff(tp, n=2) != 0), True]
        tp, fp = tp[corners], fp[corners]
    return float(np.trapezoid(np.r_[0, tp] / tp[-1], np.r_[0, fp] / fp[-1]))


def e6(_data, output):
    rows = []
    for repeat in range(100):
        rng = np.random.default_rng(SEED + repeat)
        reused_labels = rng.permutation(np.tile([0, 1], 40))
        fresh_labels = rng.permutation(np.tile([0, 1], 200))
        reused_scores = rng.normal(size=(200, len(reused_labels)))
        fresh_scores = rng.normal(size=(200, len(fresh_labels)))
        reused_auc = np.array([trapezoidal_auc(reused_labels, scores) for scores in reused_scores])
        for budget in BUDGETS:
            winner = int(np.argmax(reused_auc[:budget]))
            rows.append((repeat, budget, winner, reused_auc[winner],
                         trapezoidal_auc(fresh_labels, fresh_scores[winner])))
    write_csv(output, 'E6-repeated-selection-recomputed.csv', rows,
              ['repeat', 'candidates', 'selected', 'reused_holdout_auc', 'fresh_audit_auc'])


def e7(_data, output):
    rng = np.random.default_rng(SEED)

    def cohort(n, *, flip=False):
        labels = rng.integers(0, 2, n)
        disease = labels + rng.normal(0, 1.2, n)
        proxy = (1 - labels if flip else labels) + rng.normal(0, .2, n)
        return np.column_stack([disease, proxy]), labels

    train, train_labels = cohort(400)
    internal, internal_labels = cohort(200)
    external, external_labels = cohort(200, flip=True)
    rows = []
    for model, cols in [('both_markers', [0, 1]), ('biological_only', [0])]:
        evaluation = np.vstack([internal[:, cols], external[:, cols]])
        scores = logistic_scores(train[:, cols], train_labels, evaluation)
        rows.extend([
            (model, 'internal', auc(internal_labels, scores[:len(internal)])),
            (model, 'shifted_simulated_site', auc(external_labels, scores[len(internal):])),
        ])
    write_csv(output, 'E7-domain-shift-recomputed.csv', rows, ['model', 'cohort', 'auc'])


def main():
    experiments = {'E1': e1, 'E2': e2, 'E3': e3, 'E4': e4, 'E5': e5, 'E6': e6, 'E7': e7}
    required_inputs = {
        'E1': 'wdbc.csv', 'E2': 'wdbc.csv', 'E3': 'wdbc.csv',
        'E4': 'null-omics.csv', 'E5': 'repeated-patients.csv',
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['all', *experiments], default='all')
    parser.add_argument('--data-dir', type=Path, help='data folder of the Over-fitting course package')
    parser.add_argument('--output-dir', type=Path, default=Path('generated-results'))
    args = parser.parse_args()
    selected = list(experiments) if args.experiment == 'all' else [args.experiment]
    for experiment in selected:
        filename = required_inputs.get(experiment)
        if filename and (args.data_dir is None or not (args.data_dir / filename).is_file()):
            parser.error(f'{experiment} requires {filename}; set --data-dir to the course data folder')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for experiment in selected:
        experiments[experiment](args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
