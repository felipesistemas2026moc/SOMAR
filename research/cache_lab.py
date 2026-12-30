"""CPU-only cache laboratory. Pinned b13801, x86-64 AVX2/FMA/F16C only.
Use verified catalog projections or export them from a checked GGUF.
"""

import argparse
import ctypes as c
import hashlib
import json
import math
import os
import random
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

from matrix import D, I, Motor, N, P, api, load, ms, pin, topology, view
from matrix_lab import Cooling, path_for

# isort: split
from laboratorio_ffn import Traits, rel

GATES = {
    "14": (12, 13824, "21e80d5670e5424d3d46ce33ff56ca85ac641fed924b124e357304dc9001ca9d"),
    "32": (16, 27648, "8316f71e6873ae05aa00fa3d563dd22692ba1e6f046f1f4fa27fdfb279c03795"),
}


def log(**d):
    print(json.dumps(d, allow_nan=False), flush=True)


def vector(seed):
    rng = random.Random(seed)
    return struct.pack(f"<{D}f", *(rng.uniform(-1, 1) for _ in range(D)))


def gate(path, label):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != GATES[label][2]:
        raise ValueError("unexpected projection")
    return b


def export(a, m):
    for label in ("14", "32"):
        p = path_for(a, label)
        w = load(m, p, label, verify=False, mapped=True)
        t = w.items["blk.0.ffn_gate.weight"]
        data = view(m.ptr(t.data), t.size(m))
        if hashlib.sha256(data).hexdigest() != GATES[label][2]:
            raise ValueError("catalog projection")
        with (a.export / ("gate" + label + ".bin")).open("xb") as out:
            out.write(data)
        del data
        w.close()


class Cpu(c.Structure):
    _fields_ = [("quant", P), ("dot", P), ("kind", I), ("rows", N)]


def tables(m):
    """Ask GGML to decode artificial blocks with unit scale to recover its codebook."""
    traits = api(m.b, "ggml_get_type_traits", c.POINTER(Traits), I)(16).contents
    if traits.name != b"iq2_xxs" or traits.size != 66 or traits.block != 256:
        raise ValueError("ABI IQ2_XXS")
    fn = c.CFUNCTYPE(None, P, P, N)(traits.to_float)
    result = (c.c_float * 256)()
    grid, signs = bytearray(), bytearray()
    for i in range(256):
        data = struct.pack("<eII", 8, i, 0) + bytes(56)
        fn(data, result, 256)
        grid.extend(int(v) for v in result[:8])
        if i < 128:
            data = struct.pack("<eII", 8, 0, i) + bytes(56)
            fn(data, result, 256)
            signs.append(sum((v < 0) << j for j, v in enumerate(result[:8])))
    if set(grid) != {8, 25, 43} or len(set(signs)) != 128:
        raise ValueError("unsupported grid")
    return bytes(grid), bytes(signs)


class Kernel:
    def __init__(self, m, lib):
        self.lib = c.CDLL(str(lib.resolve()))
        cpu = api(m.cpu, "ggml_get_type_traits_cpu", c.POINTER(Cpu), I)
        t = cpu(16).contents
        if (
            t.kind != 15
            or t.rows != 1
            or m.row(15, 256) != 292
            or not cpu(15).contents.quant
            or not t.dot
        ):
            raise ValueError("CPU ABI mismatch")
        self.dot = t.dot
        self.quant = c.CFUNCTYPE(None, P, P, N)(cpu(15).contents.quant)
        self.pack = api(self.lib, "sm_pack", I, P, P, P, P, I, I, I, I)
        self.run = api(self.lib, "sm_run", I, P, P, P, P, *([I] * 8))
        self.grid, self.signs = tables(m)
        if api(self.lib, "sm_init", I, P, P)(self.grid, self.signs):
            raise ValueError("grid")

    def convert(self, src, rows, nb, fmt, col):
        if len(src) != rows * nb * 66 or fmt not in (1, 3):
            raise ValueError("invalid weights")
        dst = c.create_string_buffer(rows * nb * 138)
        start = clock()
        addr = c.addressof(c.c_char.from_buffer(src)) if isinstance(src, memoryview) else src
        if self.pack(addr, dst, self.grid, self.signs, rows, nb, fmt, col):
            raise ValueError("prepack")
        return dst, ms(start)


def summarize(samples):
    if not samples or any(v <= 0 or not math.isfinite(v) for v in samples):
        raise ValueError("timing")
    return round(median(samples), 5)


def schedule(n, quick=False):
    cases = {
        "ggml": (0, 128, 0, 0),
        "pairs18": (1, 256, 0, 1),
        "pairs36": (2, 256, 0, 1),
        "nibble": (3, 128, 0, 0),
        "hot6": (4, 256, 0, 1),
        "direct": (5, 256, 0, 1),
    }
    cases["grid"] = (6, 128, 0, 0)
    if not quick:
        for t in (8, 32, 64, 128, 256):
            cases[f"col{t}"] = (3, t, 0, 1)
        for h in (2, 4, 8):
            cases[f"pre{h}"] = (3, 128, h, 0)
        cases["pair_rows"] = (1, 256, 0, 0)
        cases["ggml_pre"] = (0, 128, 1, 0)
    return cases


def bench(a, m, cool):
    cores = topology()
    lib = Kernel(m, a.lib)
    raw = gate(a.gate, "32")
    rows = a.rows
    nb = D // 256
    raw = raw[: rows * nb * 66]
    cases = schedule(rows, a.quick)
    store = {(0, 0): raw}
    for mode, _, _, col in cases.values():
        fmt = 3 if mode == 3 else 1
        if mode not in (0, 6) and (fmt, col) not in store:
            b, t = lib.convert(raw, rows, nb, fmt, col)
            store[fmt, col] = b
            log(format=fmt, column=col, pack_ms=t, bytes=len(b))
    # First 256 rows of the original row-major stream, including all 20 blocks.
    sample = store.get((1, 0))
    if sample is None:
        sample, _ = lib.convert(raw[: min(rows, 256) * nb * 66], min(rows, 256), nb, 1, 0)
    freq = Counter(
        v % 18 for k in range(min(rows, 256) * nb) for v in sample[138 * k + 10 : 138 * k + 138]
    )
    log(
        pattern_counts=[freq[i] for i in range(18)],
        hot6=sum(freq[i] for i in range(6)) / sum(freq.values()),
        cores=cores,
    )
    x = c.create_string_buffer(nb * 292)
    y = c.create_string_buffer(rows * 4)
    for nt in a.threads:
        ids = [k[0] for k in cores] if nt <= len(cores) else [i for k in cores for i in k]
        if nt > len(ids) + 1:
            raise ValueError("threads")
        pin(m, ids[:nt], nt)
        costs = {key: [] for key in cases}
        worst = {key: 0.0 for key in cases}
        exact = {key: 0 for key in cases}
        with ThreadPoolExecutor(nt) as pool:
            for i in range(a.trials + 1):
                data = vector(4103 + i)
                rng = random.Random(i + 221)
                result = {}
                for name in rng.sample(list(cases), len(cases)):
                    if cool:
                        cool.check()
                    mode, tile, pre, col = cases[name]
                    mem = store[3 if mode == 3 else (0 if mode in (0, 6) else 1), col]

                    def call(j, mem=mem, mode=mode, tile=tile, pre=pre, col=col, nt=nt):
                        return lib.run(
                            lib.dot,
                            mem,
                            x,
                            y,
                            rows,
                            nb,
                            rows * j // nt,
                            rows * (j + 1) // nt,
                            mode,
                            tile,
                            pre,
                            col,
                        )

                    start = clock()
                    lib.quant(data, x, D)
                    if nt == 1:
                        err = call(0)
                    else:
                        err = sum(pool.map(call, range(nt)))
                    dt = ms(start)
                    if err:
                        raise ArithmeticError("kernel")
                    if i:
                        costs[name].append(dt)
                    result[name] = y.raw
                for name, b in result.items():
                    same = b == result["ggml"]
                    if same:
                        exact[name] += 1
                    diff = 0 if same else rel(b, result["ggml"])
                    if not math.isfinite(diff) or diff > 1e-5:
                        raise ArithmeticError((name, diff))
                    worst[name] = max(worst[name], diff)
            log(
                threads=nt,
                rows=rows,
                ms={k: summarize(v) for k, v in costs.items()},
                exact=exact,
                worst=worst,
                times=costs,
                peak=cool.peak if cool else None,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--lib", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--verified", type=Path)
    p.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    p.add_argument("--rows", type=int, default=27648)
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if not 1 <= a.rows <= 27648 or a.trials < 1 or min(a.threads) < 1:
        p.error("range")
    m = Motor(a.motor, 1, "haswell")
    if a.export:
        export(a, m)
    else:
        bench(a, m, Cooling(71, 56) if os.name == "posix" else None)
