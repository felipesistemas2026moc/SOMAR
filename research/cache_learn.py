"""Small CPU cost model, fitted and evaluated on disjoint row counts.
No network, user content, or language model training. All input times in ms.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

NAMES = ("ggml", "nibble", "grid")


def read(paths):
    X, Y, keys = [], [], []
    for host, path in enumerate(paths):
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                row = json.loads(line)
                if "times" not in row:
                    continue
                n, t = row["rows"], row["threads"]
                if row["model"] != "32" or min(n, t) < 1:
                    raise ValueError("shape")
                key = (host, n, t)
                if key in keys:
                    raise ValueError("duplicate configuration")
                keys.append(key)
                # Width, number of compute threads and CPU identity are known before dispatch.
                X.append([host * 2 - 1, (math.log2(n) - 11) / 4, (t - 3) / 4])
                costs = []
                for method in NAMES:
                    obs = row["times"][method]
                    if (
                        len(obs) < 3
                        or row["matches"][method] != len(obs) + 1
                        or row["errors"][method] != 0
                    ):
                        raise ValueError("non-equivalent or insufficient samples")
                    costs.append(np.median(obs))
                Y.append(costs)
    if not X or not np.isfinite(Y).all() or np.min(Y) <= 0:
        raise ValueError("invalid timing")
    return np.array(X), np.array(Y), keys


def fit(x, costs):
    """One hidden layer. Predict log costs relative to the native GGML path."""
    y = np.log(costs / costs[:, 0:1])
    rng = np.random.default_rng(873)
    params = [
        rng.normal(size=(3, 12)) * 0.4,
        np.zeros(12),
        rng.normal(size=(12, 3)) * 0.1,
        np.zeros(3),
    ]
    m = [np.zeros_like(t) for t in params]
    v = [np.zeros_like(t) for t in params]
    for step in range(1, 801):
        w, b, u, d = params
        h = np.tanh(x @ w + b)
        # Robust clipped residual limits the influence of OS scheduling stalls.
        e = np.clip(h @ u + d - y, -0.35, 0.35) / len(y)
        dz = (e @ u.T) * (1 - h * h)
        for i, g in enumerate([x.T @ dz, dz.sum(axis=0), h.T @ e, e.sum(axis=0)]):
            g += 0.0005 * params[i]
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= (
                0.012 * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
            )
    return params


def score(train, test, output=None):
    x, y, keys = read(train)
    xt, yt, kt = read(test)
    if {k[1] for k in keys} & {k[1] for k in kt}:
        raise ValueError("width leakage")
    params = fit(x, y)
    if output:
        np.savez(output, **dict(zip(("w", "b", "u", "d"), params)))
        with np.load(output, allow_pickle=False) as f:
            params = [f[key] for key in ("w", "b", "u", "d")]
    w, b, u, d = params
    estimate = np.tanh(xt @ w + b) @ u + d
    # A change must clear a 5% predicted margin.
    pred = np.where(estimate.min(axis=1) < math.log(0.95), estimate.argmin(axis=1), 0)
    static = []
    nearest = []
    for host, n, t in kt:
        ids = [i for i, k in enumerate(keys) if k[0] == host]
        static.append(y[ids].sum(axis=0).argmin())
        near = min((i for i in ids if keys[i][2] == t), key=lambda i: abs(math.log(keys[i][1] / n)))
        nearest.append(y[near].argmin())
    for name, policy in [
        ("ggml", np.zeros(len(kt), int)),
        ("fixed_cpu", static),
        ("nearest", nearest),
        ("mlp", pred),
        ("oracle", yt.argmin(axis=1)),
    ]:
        selected = yt[np.arange(len(kt)), policy]
        print(
            json.dumps(
                {
                    "method": name,
                    "train": len(keys),
                    "test": len(kt),
                    "ms": selected.sum(),
                    "by_cpu": [float(selected[xt[:, 0] == host].sum()) for host in (-1, 1)],
                    "best": int(sum(np.array(policy) == yt.argmin(axis=1))),
                    "slower_than_ggml": int(sum(selected > yt[:, 0] * 1.05)),
                }
            )
        )
    return pred


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, nargs=2, required=True)
    p.add_argument("--test", type=Path, nargs=2, required=True)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    score(a.train, a.test, a.save)
