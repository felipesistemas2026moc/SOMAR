"""Held-out single-token FFN test: one, two or four partial replies per worker."""

import itertools
import json
import random
import struct
from statistics import median

from matrix import D, Projection, clock, load, ms, pin, reduce_parts, spans, split
from matrix_lab import err, log, options, path_for, session


def schedule(n, cuts, parts):
    if (
        not cuts
        or cuts[0][0]
        or cuts[-1][1] != n
        or any(x[1] != y[0] for x, y in itertools.pairwise(cuts))
    ):
        raise ValueError("coverage")
    return [[(l + i, l + j) for i, j in split(r - l, [1] * parts)] for l, r in cuts]


def stream(a, m, peers, cool):
    hist = json.loads(a.replay.read_text())
    for label in a.labels:
        weights = load(m, path_for(a, label), label, verify=False, mapped=True)
        profile = hist[label]["ffn"]
        for p, cpu in zip(peers, profile["cpu"][1:]):
            p.pin(*cpu)
        pin(m, *profile["cpu"][0])
        cuts = profile["cuts"]["mix34_48" if label == "32" else "LWS"]
        n = spans("ffn", label)
        ref = Projection(weights, "ffn", 0, n)
        for peer, (lo, hi) in zip(peers, cuts[1:]):
            peer.upload(0, weights, "ffn", label, lo, hi)
        graphs = {}
        levels = (1, 2, 4)
        for parts in levels:
            ranges = schedule(n, cuts, parts)
            graphs[parts] = [Projection(weights, "ffn", l, h) for l, h in ranges[0]]
            for peer, intervals in zip(peers, ranges[1:]):
                for i, (l, h) in enumerate(intervals):
                    peer.plan(parts * 10 + i, 0, l, h)
        stats = {k: [] for k in levels}
        diffs = {k: 0.0 for k in levels}
        for j in range(a.trials + 1):
            rng = random.Random(747 + j)
            x = struct.pack(f"<{D}f", *(rng.uniform(-1, 1) for _ in range(D)))
            cool.check()
            exact = ref(x)
            for parts in rng.sample(levels, len(levels)):
                cool.check()
                t = clock()
                for peer in peers:
                    peer.start(parts * 10, x)
                last = None
                for i, segment in enumerate(graphs[parts]):
                    # Keep one piece in flight during computation and reduction.
                    if i + 1 < parts:
                        for peer in peers:
                            peer.start(parts * 10 + i + 1, x)
                    local = segment(x)
                    partials = [local] + [p.finish()[0] for p in peers]
                    y = reduce_parts(m, "ffn", partials)
                    last = y if last is None else reduce_parts(m, "ffn", [last, y])
                dt = ms(t)
                if j:
                    stats[parts].append(dt)
                diffs[parts] = max(diffs[parts], err("ffn", last, exact))
                if diffs[parts] > 1e-4:
                    raise ArithmeticError("partial vector")
        log(stream=label, ms={k: median(v) for k, v in stats.items()}, error=diffs, trials=a.trials)
        ref.close()
        for group in graphs.values():
            for g in group:
                g.close()
        for p in peers:
            p.clear()
        weights.close()


if __name__ == "__main__":
    a = options().parse_args()
    if not a.replay or a.trials < 3:
        raise ValueError("calibration required")
    session(a, stream)
