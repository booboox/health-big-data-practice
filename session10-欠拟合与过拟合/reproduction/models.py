"""Numerical helpers used by the worksheet experiments."""

import numpy as np


SEED = 1111


class GiniTree:
    """Binary Gini tree for the dense, complete WDBC feature matrix."""

    def __init__(self, features, labels, *, max_depth=None):
        self.features = features.astype(np.float32)
        self.labels = labels
        self.max_depth = max_depth
        self.feature_order = list(range(features.shape[1]))
        self.state = int(np.random.RandomState(SEED).randint(0, 2**31 - 1))
        self.root = self.grow(np.arange(len(labels)), [], 0)

    def random_index(self, low, high):
        self.state = self.state or 1
        self.state ^= (self.state << 13) & 0xffffffff
        self.state ^= self.state >> 17
        self.state ^= (self.state << 5) & 0xffffffff
        return low + (self.state & 0x7fffffff) % (high - low)

    def grow(self, indices, constants, depth):
        count = len(indices)
        positives = int(self.labels[indices].sum())
        if depth == self.max_depth or positives in (0, count):
            return positives / count

        known = len(constants)
        found = drawn = 0
        remaining = len(self.feature_order)
        best_score = -np.inf
        best = None
        tolerance = np.float32(1e-7)
        while remaining > known + found:
            j = self.random_index(drawn, remaining - found)
            if j < known:
                self.feature_order[drawn], self.feature_order[j] = self.feature_order[j], self.feature_order[drawn]
                drawn += 1
                continue
            j += found
            feature = self.feature_order[j]
            values = self.features[indices, feature]
            order = np.argsort(values)
            ordered = values[order]
            if ordered[-1] <= ordered[0] + tolerance:
                i = known + found
                self.feature_order[j], self.feature_order[i] = self.feature_order[i], self.feature_order[j]
                found += 1
                continue
            remaining -= 1
            self.feature_order[j], self.feature_order[remaining] = self.feature_order[remaining], self.feature_order[j]
            splits = np.flatnonzero(ordered[1:] > ordered[:-1] + tolerance)
            if not len(splits):
                continue
            left_p = np.cumsum(self.labels[indices[order]])[splits].astype(float)
            left_n = (splits + 1).astype(float)
            right_p, right_n = positives - left_p, count - left_n
            left_gini = 1 - ((left_n - left_p)**2 + left_p**2) / left_n**2
            right_gini = 1 - ((right_n - right_p)**2 + right_p**2) / right_n**2
            scores = -right_n * right_gini - left_n * left_gini
            k = int(np.argmax(scores))
            if scores[k] > best_score:
                best_score = scores[k]
                p = splits[k]
                threshold = (float(ordered[p]) + float(ordered[p + 1])) / 2
                best = feature, threshold

        self.feature_order[:known] = constants
        if best is None:
            return positives / count
        inherited = self.feature_order[:known + found]
        feature, threshold = best
        left = self.features[indices, feature].astype(float) <= threshold
        return (
            feature,
            threshold,
            self.grow(indices[left], inherited, depth + 1),
            self.grow(indices[~left], inherited, depth + 1),
        )

    def predict_probability(self, X):
        probabilities = []
        for row in X.astype(np.float32):
            node = self.root
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if float(row[feature]) <= threshold else right
            probabilities.append(node)
        return np.asarray(probabilities)


def logistic_scores(train, target, val, *, c=1.0, scaler_data=None):
    if scaler_data is None:
        scaler_data = train
    center, scale = scaler_data.mean(axis=0), scaler_data.std(axis=0)
    scale[scale == 0] = 1
    train = np.column_stack(((train - center) / scale, np.ones(len(train))))
    val = np.column_stack(((val - center) / scale, np.ones(len(val))))
    coefficients = np.zeros(train.shape[1])
    penalty = np.full(train.shape[1], 1.0 / c)
    penalty[-1] = 0

    def loss(beta):
        logits = train @ beta
        return np.logaddexp(0, logits).sum() - target @ logits + (penalty * beta) @ beta / 2

    for _ in range(60):
        p = np.exp(-np.logaddexp(0, -(train @ coefficients)))
        gradient = train.T @ (p - target) + penalty * coefficients
        if np.max(np.abs(gradient)) < 1e-7:
            return val @ coefficients
        hessian = train.T @ (train * (p * (1 - p))[:, None]) + np.diag(penalty)
        direction = np.linalg.solve(hessian, gradient)
        old = loss(coefficients)
        step = 1.0
        while loss(coefficients - step * direction) > old + 1e-11:
            step *= 0.5
            if step < 1e-10:
                raise RuntimeError('Newton line search did not converge')
        coefficients -= step * direction
    raise RuntimeError('Logistic coefficients did not converge')


def auc(labels, scores):
    differences = scores[labels == 1, None] - scores[labels == 0]
    return float(((differences > 0) + 0.5 * (differences == 0)).mean())


def stratified_folds(y, seed):
    _, first, inverse = np.unique(y, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    encoded = order[inverse]
    labels_in_order = np.sort(encoded)
    rng = np.random.RandomState(seed)
    assigned = np.empty(len(y), dtype=int)
    counts = np.array([np.bincount(labels_in_order[i::5], minlength=2) for i in range(5)])
    for cls in (0, 1):
        fold_numbers = np.arange(5).repeat(counts[:, cls])
        rng.shuffle(fold_numbers)
        assigned[encoded == cls] = fold_numbers
    return assigned
