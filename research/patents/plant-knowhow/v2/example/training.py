import numpy as np

def encode(names, blocks, target):
    matrices = [np.array([r[2] for r in block]) for block in blocks]
    discovery = np.concatenate(matrices[:3])
    encoded = [[] for _ in matrices]
    for index, name in enumerate(names):
        if name == target:
            continue
        col = discovery[:, index]
        finite = col[np.isfinite(col)]
        unique = np.unique(finite)
        if unique.size < 2:
            continue
        is_category = ("minutes since" not in name
                       and ("PHASE" in name or ".SWM " in name))
        if is_category:
            for value in unique[:24]:
                for matrix, fields in zip(matrices, encoded):
                    fields.append((matrix[:, index] == value).astype(np.uint8))
        else:
            quantiles = np.unique(np.quantile(finite, np.arange(1, 16)/16))
            for matrix, fields in zip(matrices, encoded):
                values = matrix[:, index]
                fields.append(np.where(np.isfinite(values),
                                       np.searchsorted(quantiles, values) + 1, 0))
    return [np.array(items, dtype=np.uint8).T for items in encoded]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -25, 25)))


def grow(x, gradient, hessian, rows, depth):
    g_total = gradient[rows].sum()
    h_total = hessian[rows].sum()
    leaf = float(g_total / (h_total + 1))
    if depth == 0 or len(rows) < 40:
        return leaf
    best = (0, None, None)
    for feature in range(x.shape[1]):
        values = x[rows, feature]
        count = np.bincount(values).cumsum()[:-1]
        if not len(count):
            continue
        gg = np.bincount(values, weights=gradient[rows]).cumsum()[:-1]
        hh = np.bincount(values, weights=hessian[rows]).cumsum()[:-1]
        gain = gg**2/(hh+1) + (g_total-gg)**2/(h_total-hh+1) - g_total**2/(h_total+1)
        gain[(count < 20) | (len(rows)-count < 20)] = -np.inf
        threshold = int(np.argmax(gain))
        if gain[threshold] > best[0]:
            best = float(gain[threshold]), feature, threshold
    _, feature, threshold = best
    if feature is None:
        return leaf
    left = x[rows, feature] <= threshold
    return (feature, threshold, grow(x, gradient, hessian, rows[left], depth-1),
            grow(x, gradient, hessian, rows[~left], depth-1))


def predict(tree, x):
    if isinstance(tree, float):
        return np.full(len(x), tree)
    feature, threshold, left, right = tree
    mask = x[:, feature] <= threshold
    output = np.empty(len(x))
    output[mask] = predict(left, x[mask])
    output[~mask] = predict(right, x[~mask])
    return output



