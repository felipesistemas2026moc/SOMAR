"""Compare CPU projection kernels inside the actual GGML graph, including quantization."""

import argparse
import ctypes as c
import math
import os
import random
from pathlib import Path
from statistics import median

from cache_lab import GATES, Kernel, gate, log, rel, vector
from matrix import (
    D,
    Graph,
    I,
    Motor,
    N,
    P,
    Weights,
    clock,
    ms,
    pin,
    topology,
)
from matrix_lab import Cooling


class Task(c.Structure):
    _fields_ = [
        ("quant", P),
        ("weights", P),
        ("x", P),
        ("out", P),
        ("rows", I),
        ("nb", I),
        ("mode", I),
    ]


def custom(g, k, x, addr, rows, mode):
    if mode not in (3, 6) or rows < 1 or rows > 27648:
        raise ValueError("shape")
    task = Task(c.cast(k.quant, P), addr, g.m.ptr(x), None, rows, D // 256, mode)
    out = g.op(
        "custom_4d",
        [I, N, N, N, N, c.POINTER(P), I, P, I, P],
        0,
        rows,
        1,
        1,
        1,
        (P * 1)(x),
        1,
        c.cast(k.lib.sm_custom, P),
        -1,
        c.byref(task),
    )
    task.out = g.m.ptr(out)
    if not hasattr(g, "tasks"):
        g.tasks = []
    g.tasks.append(task)
    return out


class Gate(Graph):
    def __init__(self, m, k, t, rows, mode=0, addr=None, n=1):
        super().__init__(m, (2 << 20) + 4 * rows * n)
        self.x = self.buf(0, D, n)
        self.ptr = m.ptr(self.x)
        self.n = n
        if mode:
            if n != 1 or t.kind != 16 or not addr:
                raise ValueError("mode")
            y = custom(self, k, self.x, addr, rows, mode)
        else:
            w = self.op(
                "view_2d", [P, N, N, c.c_size_t, c.c_size_t], t.data, D, rows, m.row(t.kind, D), 0
            )
            y = self.linear(w, self.x)
        self.finish(y)
        self.size = 4 * rows * n

    def __call__(self, b):
        if len(b) != self.n * 4 * D:
            raise ValueError("data")
        c.memmove(self.ptr, b, len(b))
        self.go()
        return c.string_at(self.y, self.size)


def setup(a, m, k, label):
    typ, rows, _ = GATES[label]
    raw = gate(a.folder / ("gate" + label + ".bin"), label)
    w = Weights(m, len(raw))
    t = w.put("gate", typ, D, rows)
    addr = m.ptr(t.data)
    c.memmove(addr, raw, len(raw))
    if label == "14":
        return w, t, {}, None
    dst, dt = k.convert(raw, rows, D // 256, 3, False)
    log(prep_ms=dt, packed=len(dst), source=len(raw))
    return w, t, {"nibble": (3, c.addressof(dst)), "grid": (6, addr)}, dst


def run(a):
    m = Motor(a.motor, 1, "haswell")
    k = Kernel(m, a.lib)
    cool = Cooling(71, 56) if os.name == "posix" else None
    cores = topology()
    logical = [i for core in cores for i in core]
    for label in a.labels:
        w, t, extra, storage = setup(a, m, k, label)
        rows_max = GATES[label][1]
        for rows in a.rows or [rows_max]:
            if rows > rows_max or rows < 1:
                raise ValueError("rows")
            graphs = {"ggml": Gate(m, k, t, rows)}
            graphs.update({name: Gate(m, k, t, rows, *args) for name, args in extra.items()})
            if a.batch:
                for n in (2, 4, 8):
                    graphs[f"batch{n}"] = Gate(m, k, t, rows, n=n)
            for nt in a.threads:
                ids = [r[0] for r in cores] if nt <= len(cores) else logical
                if nt < 1 or nt > len(ids) + 1:
                    raise ValueError("threads")
                pin(m, ids[:nt], nt)
                costs = {key: [] for key in graphs}
                errors = {key: 0 for key in graphs}
                matches = {key: 0 for key in graphs}
                for i in range(a.trials + 1):
                    rng = random.Random(1587 + a.seed + i)
                    vecs = [vector(1124 + a.seed + i * 8 + j) for j in range(8 if a.batch else 1)]
                    if a.batch:
                        if cool:
                            cool.check()
                        # Independent columns, validation outside the stopwatch.
                        expected = b"".join(graphs["ggml"](v) for v in vecs)
                    values = {}
                    for key in rng.sample(list(graphs), len(graphs)):
                        if cool:
                            cool.check()
                        g = graphs[key]
                        inp = b"".join(vecs[: g.n])
                        start = clock()
                        values[key] = g(inp)
                        dt = ms(start)
                        if i:
                            costs[key].append(dt / g.n)
                    for key, y in values.items():
                        base = expected[: len(y)] if a.batch else values["ggml"]
                        same = base == y
                        matches[key] += int(same)
                        d = 0 if same else rel(y, base)
                        if not math.isfinite(d) or d > 1e-5:
                            raise ArithmeticError((key, d))
                        errors[key] = max(d, errors[key])
                log(
                    model=label,
                    rows=rows,
                    threads=nt,
                    times=costs,
                    errors=errors,
                    matches=matches,
                    ms={key: median(v) for key, v in costs.items()},
                    peak=cool.peak if cool else None,
                )
            for g in graphs.values():
                g.close()
        w.close()
        del storage


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--labels", nargs="+", default=["32"], choices=["14", "32"])
    p.add_argument("--rows", nargs="+", type=int)
    p.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", action="store_true")
    return p


if __name__ == "__main__":
    a = options().parse_args()
    if a.trials < 1:
        raise ValueError("trials")
    run(a)
