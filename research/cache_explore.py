"""Controls for copying weights, core specialization and low-rank approximation."""

import ctypes as c
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from cache_graph import options
from cache_lab import GATES, Kernel, gate, log, vector
from matrix import D, I, Motor, clock, ms, pin, topology
from matrix_lab import Cooling

# isort: split
from laboratorio_ffn import Traits, api


def bind(ids):
    if os.name == "nt":
        k = c.WinDLL("kernel32")
        if not k.SetThreadAffinityMask(c.c_void_p(-2), c.c_size_t(sum(1 << i for i in ids))):
            raise OSError("affinity")
    else:
        os.sched_setaffinity(0, ids)


def stream(a, m):
    cores = [g[0] for g in topology()]
    if len(cores) < 2:
        raise RuntimeError("need two physical cores")
    pin(m, cores, 1)
    cool = Cooling(71, 56) if os.name == "posix" else None
    k = Kernel(m, a.lib)
    raw = gate(a.folder / "gate32.bin", "32")
    base = c.cast(c.c_char_p(raw), c.c_void_p).value
    rows = GATES["32"][1]
    nb = D // 256
    stride = nb * 66
    buf = [c.create_string_buffer(stride * max(a.rows)) for _ in range(2)]
    x = c.create_string_buffer(nb * 292)
    out = c.create_string_buffer(rows * 4)

    def copy(i, start, n):
        c.memmove(buf[i], base + start * stride, n * stride)

    with (
        ThreadPoolExecutor(len(cores), initializer=bind, initargs=(cores,)) as full,
        ThreadPoolExecutor(len(cores) - 1, initializer=bind, initargs=(cores[:-1],)) as reduced,
        ThreadPoolExecutor(1, initializer=bind, initargs=([cores[-1]],)) as producer,
    ):
        for tile in a.rows:

            def run(mode, tile=tile, k=k):
                nt = len(cores) - int(mode != "all")
                pool = full if mode == "all" else reduced

                def compute(data, first, n):
                    def task(part):
                        return k.run(
                            k.dot,
                            data,
                            x,
                            c.addressof(out) + first * 4,
                            n,
                            nb,
                            n * part // nt,
                            n * (part + 1) // nt,
                            0,
                            128,
                            0,
                            0,
                        )

                    if sum(pool.map(task, range(nt))):
                        raise ValueError("compute")

                if mode in ("all", "reserved"):
                    compute(base, 0, rows)
                elif mode == "tiles":
                    for start in range(0, rows, tile):
                        compute(base + start * stride, start, min(tile, rows - start))
                else:
                    if mode == "double":
                        nextcopy = producer.submit(copy, 0, 0, tile)
                    for i, start in enumerate(range(0, rows, tile)):
                        n = min(tile, rows - start)
                        if mode == "double":
                            nextcopy.result()
                            if start + tile < rows:
                                nextcopy = producer.submit(
                                    copy, (i + 1) % 2, start + tile, min(tile, rows - start - tile)
                                )
                        else:
                            copy(i % 2, start, n)
                        compute(buf[i % 2], start, n)

            times = {mode: [] for mode in ("all", "reserved", "tiles", "serial", "double")}
            for trial in range(a.trials + 1):
                k.quant(vector(trial + 3372), x, D)
                values = {}
                for mode in random.Random(893 + trial).sample(list(times), len(times)):
                    if cool:
                        cool.check()
                    t = clock()
                    run(mode)
                    dt = ms(t)
                    if trial:
                        times[mode].append(dt)
                    values[mode] = out.raw
                if len(set(values.values())) != 1:
                    raise ArithmeticError("buffer mismatch")
            log(
                rows=tile,
                cores=cores,
                trials=a.trials,
                ms={k: median(v) for k, v in times.items()},
                exact=True,
            )


def low_rank(a, m):
    import numpy as np

    for label in a.labels:
        ty, _, _ = GATES[label]
        src = gate(a.folder / f"gate{label}.bin", label)
        t = api(m.b, "ggml_get_type_traits", c.POINTER(Traits), I)(ty).contents
        fn = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)(t.to_float)
        w = np.empty((512, D), np.float32)
        fn(src, w.ctypes.data, w.size)
        start = clock()
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        prep = ms(start)
        g = np.random.default_rng(699)
        vecs = g.normal(size=(D, 64)).astype(np.float32)
        y = w @ vecs
        for r in (16, 64, 128, 256, 384):
            left = np.ascontiguousarray(u[:, :r] * s[:r])
            right = np.ascontiguousarray(vt[:r])
            prediction = left @ (right @ vecs)
            error = float(np.linalg.norm(prediction - y) / np.linalg.norm(y))
            log(
                model=label,
                rank=r,
                svd_ms=prep,
                rows=len(w),
                cols=D,
                ratio_float=r * (D + len(w)) / w.size,
                bytes_vs_original=(left.nbytes + right.nbytes) / (m.row(ty, D) * len(w)),
                error=error,
                weight_error=math.sqrt(float((s[r:] ** 2).sum() / (s**2).sum())),
            )


if __name__ == "__main__":
    p = options()
    p.add_argument("--svd", action="store_true")
    a = p.parse_args()
    a.rows = a.rows or [256, 1024, 4096]
    if a.trials < 1 or any(n < 32 or n > 27648 or (27648 % n and 27648 % n < 32) for n in a.rows):
        p.error("tile")
    m = Motor(a.motor, 1, "haswell")
    (low_rank if a.svd else stream)(a, m)
