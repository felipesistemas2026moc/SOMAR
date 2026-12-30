"""Local FFN controls on full real layers, with no changes to GGUF files."""

import argparse
import ctypes as c
import math
import random
from pathlib import Path
from statistics import median

from cache_decode import Packed
from cache_lab import Kernel, log, rel, vector
from matrix import (
    D,
    Graph,
    Motor,
    N,
    P,
    Projection,
    S,
    clock,
    load,
    ms,
    pin,
    spans,
    topology,
)
from matrix_lab import Cooling, path_for


class Banded(Graph):
    def __init__(self, w, layer, blocks, width, fused=True):
        super().__init__(w.m, 6 << 20)
        x = self.buf(0, D)
        self.x = self.m.ptr(x)
        total = None
        for start in range(0, blocks, width):
            gate, up, down = [
                self.op("view_2d", [P, N, N, S, S], t.data, n, r, row, off)
                for t, n, r, row, off in w.chunk("ffn", start, min(blocks, start + width), layer)
            ]
            a, b = self.linear(gate, x), self.linear(up, x)
            if fused:
                h = self.op("swiglu_split", [P, P], a, b)
            else:
                h = self.op("mul", [P, P], self.op("silu", [P], a), b)
            y = self.linear(down, h)
            total = y if total is None else self.add(total, y)
        self.finish(total)


def experiment(a, m, k, cool, label):
    n = spans("ffn", label)
    w = load(m, path_for(a, label), label, verify=False, mapped=True)
    for layer in a.layers:
        if not 0 <= layer < (48 if label == "14" else 64):
            raise ValueError("layer")
        # Same input and output memory on both sides of the copy control.
        base = Projection(w, "ffn", 0, n, layer)
        graphs = {"native": base, "copy": base, "separate": Banded(w, layer, n, n, False)}
        for width in (6, 12, 24, 54):
            if width < n:
                graphs[f"band{width}"] = Banded(w, layer, n, width)
        if label == "32":
            graphs["packed"] = Packed(k, w, 0, n, layer)
        times = {key: [] for key in graphs}
        errors = dict.fromkeys(graphs, 0.0)
        for i in range(a.trials + 1):
            x = vector(31762 + i)
            values = {}
            for name in random.Random(1925 + i).sample(list(graphs), len(graphs)):
                cool.check()
                g = graphs[name]
                if name == "copy":
                    t = clock()
                    y = g(x)
                    dt = ms(t)
                else:
                    c.memmove(g.x, x, len(x))
                    t = clock()
                    g.go()
                    dt = ms(t)
                    y = c.string_at(g.y, len(x))
                values[name] = y
                if i:
                    times[name].append(dt)
            for name, y in values.items():
                if y == values["native"]:
                    continue
                d = rel(y, values["native"])
                if not math.isfinite(d) or name in ("copy", "packed"):
                    raise ArithmeticError((name, d))
                errors[name] = max(errors[name], d)
        log(
            model=label,
            layer=layer,
            down=w.items[f"blk.{layer}.ffn_down.weight"].kind,
            trials=a.trials,
            ms={k: median(t) for k, t in times.items()},
            errors=errors,
            peak=cool.peak,
            pauses=cool.total,
        )
        for g in set(graphs.values()):
            g.close()
        del graphs, g
    w.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["motor", "models", "lib", "verified"]:
        p.add_argument("--" + name, type=Path, required=name != "verified")
    p.add_argument("--labels", nargs="+", choices=["14", "32"], default=["14", "32"])
    p.add_argument("--layers", nargs="+", type=int, default=[0, 1, 16])
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    cores = topology()
    if not 1 <= a.threads <= len(cores) or a.trials < 1:
        p.error("threads or trials")
    m = Motor(a.motor, a.threads, "haswell")
    pin(m, [i[0] for i in cores[: a.threads]], a.threads)
    lib = Kernel(m, a.lib)
    cool = Cooling(71, 56)
    for label in a.labels:
        experiment(a, m, lib, cool, label)
