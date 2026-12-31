"""Isolated Wan A14B projection benchmark for the Windows AVX2 sd.cpp 75c49f8 lab.

Use --engine-dir with the trusted CPU runtime and --model with the low-noise
Q4_0 file. Only two verified tensor ranges are read. Inputs are synthetic.
Run in a separate process. No affinity changes are made to other processes.
"""

import argparse
import array
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
from threading import Barrier
from time import perf_counter


# (GGUF data position, output channels, SHA-256 of the selected Q4_0 tensor).
# GGUF contains a 5D patch embedding and is not accepted by a plain 4D reader.
RANGES = {
    "attention": (172823936, 5120,
                  "8941c4d3150eff1d0b2d7a80d9143b2e8ea52d6959259935761079fe4bf42e1c"),
    "ffn": (59139456, 13824,
            "2386a7eec9f95478c4b9b87157d6e9ed4a2f220970b30629186245be85027457"),
}
WIDTH = 5120
P, I, N, S = c.c_void_p, c.c_int, c.c_int64, c.c_size_t


class Context(c.Structure):
    _fields_ = [("size", S), ("memory", P), ("no_alloc", c.c_bool)]


def api(lib, name, result, *types):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, types
    return fn


def weights(model, projection):
    offset, rows, digest = RANGES[projection]
    with model.open("rb") as stream:
        stream.seek(offset)
        data = stream.read(rows * WIDTH // 32 * 18)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Expected the verified Wan2.2 T2V A14B LowNoise Q4_0 projection")
    return data, rows


def limit_to_one_cpu():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    current, system = S(), S()
    if not api(kernel, "GetProcessAffinityMask", I, P, P, P)(
            -1, c.byref(current), c.byref(system)):
        raise c.WinError(c.get_last_error())
    first = current.value & -current.value
    if not first or not api(kernel, "SetProcessAffinityMask", I, P, S)(-1, first):
        raise c.WinError(c.get_last_error())


def scenarios(cores, total, weight_tiles=False):
    # (native threads per graph, number of executors, number of work items).
    cases = [(1, 1, 1), (cores, 1, 1)]
    chunks = (16, 64, 256) if weight_tiles else (total // 16, total)
    cases.extend((1, cores, jobs) for jobs in chunks)
    cases.append((1, chunks[-1], chunks[-1]))
    return list(dict.fromkeys(cases))


class Projection:
    def __init__(self, folder, model, name, tokens, weight_tiles):
        self.directory = os.add_dll_directory(str(folder))
        b = c.CDLL(str(folder / "ggml-base.dll"))
        cpu = c.CDLL(str(folder / "ggml-cpu-haswell.dll"))
        self.b, self.cpu = b, cpu
        self.init = api(cpu, "ggml_backend_cpu_init", P)
        self.set_threads = api(cpu, "ggml_backend_cpu_set_n_threads", None, P, I)
        self.free = api(b, "ggml_backend_free", None, P)
        self.run = api(b, "ggml_backend_graph_compute", I, P, P)
        data, rows = weights(model, name)
        self.count, self.rows = tokens, rows
        self.devices = []
        # Allocate once. Each graph has its own activations and output. The
        # quantized weight tensor is read-only and shared by all graph calls.
        size = (16 << 20) + len(data) + (5 if weight_tiles else 3) * tokens * (WIDTH + rows) * 4
        ctx = api(b, "ggml_init", P, Context)(Context(size, None, False))
        if not ctx:
            raise MemoryError("ggml arena")
        self.ctx = ctx
        tensor = api(b, "ggml_new_tensor_2d", P, P, I, N, N)
        ptr = api(b, "ggml_get_data", P, P)
        mul = api(b, "ggml_mul_mat", P, P, P, P)
        graph = api(b, "ggml_new_graph_custom", P, P, S, c.c_bool)
        expand = api(b, "ggml_build_forward_expand", None, P, P)
        w = tensor(ctx, 2, WIDTH, rows)
        if api(b, "ggml_nbytes", S, P)(w) != len(data):
            raise ValueError("GGML Q4_0 size mismatch")
        c.memmove(ptr(w), data, len(data))
        rng = random.Random(321)
        x = array.array("f", (rng.uniform(-1, 1) for _ in range(tokens * WIDTH)))
        self.out = c.create_string_buffer(tokens * rows * 4)
        self.tasks = {}
        if weight_tiles:
            view = api(b, "ggml_view_2d", P, P, P, N, N, S, S)
            copy = api(b, "ggml_cpy", P, P, P, P)
            a = tensor(ctx, 0, WIDTH, tokens)
            c.memmove(ptr(a), x.buffer_info()[0], WIDTH * tokens * 4)
            out = tensor(ctx, 0, rows, tokens)
            self.out = (c.c_ubyte * (tokens * rows * 4)).from_address(ptr(out))
            stride = len(data) // rows
            for jobs in (1, 16, 64, 256):
                if rows % jobs:
                    raise ValueError("Output channels must divide evenly")
                span = rows // jobs
                ops = []
                for j in range(jobs):
                    piece = view(ctx, w, WIDTH, span, stride, j * span * stride)
                    dest = view(ctx, out, span, tokens, rows * 4, j * span * 4)
                    y = copy(ctx, mul(ctx, piece, a), dest)
                    g = graph(ctx, 16, False)
                    expand(g, y)
                    ops.append((g, None, None, 0))
                self.tasks[jobs] = ops
            return
        for jobs in (1, tokens // 16, tokens):
            batch = tokens // jobs
            ops = []
            for j in range(jobs):
                a = tensor(ctx, 0, WIDTH, batch)
                c.memmove(ptr(a), x.buffer_info()[0] + j * WIDTH * batch * 4, WIDTH * batch * 4)
                y = mul(ctx, w, a)
                g = graph(ctx, 16, False)
                expand(g, y)
                length = rows * batch * 4
                ops.append((g, ptr(y), c.addressof(self.out) + j * length, length))
            self.tasks[jobs] = ops

    def execute(self, pool, config):
        threads, workers, jobs = config
        while len(self.devices) < workers:
            dev = self.init()
            if not dev:
                raise MemoryError("ggml CPU backend")
            self.devices.append(dev)
        for dev in self.devices[:workers]:
            self.set_threads(dev, threads)
        sync = Barrier(workers, timeout=30) if workers > 1 else None

        def compute(i):
            if sync:
                sync.wait()
            for g, src, dst, length in self.tasks[jobs][i::workers]:
                if self.run(self.devices[i], g):
                    raise RuntimeError("GGML execution failed")
                if length:
                    c.memmove(dst, src, length)

        # Include scheduling, synchronization and the same final copy in all
        # cases. Exclude loading, graph creation and output verification.
        begin = perf_counter()
        if workers == 1:
            compute(0)
        else:
            list(pool.map(compute, range(workers)))
        return (perf_counter() - begin) * 1000

    def close(self):
        for device in self.devices:
            self.free(device)
        api(self.b, "ggml_free", None, P)(self.ctx)
        self.directory.close()


def benchmark(a):
    if not 1 <= a.cores <= a.tokens // 16 or a.reps < 1:
        raise ValueError("Check executor count and repetitions")
    if a.one_cpu:
        if a.cores != 1:
            raise ValueError("Use --cores 1 with --one-cpu")
        limit_to_one_cpu()
    cases = scenarios(a.cores, a.tokens, a.weight_tiles)
    matrix = Projection(a.engine_dir.resolve(), a.model, a.projection, a.tokens, a.weight_tiles)
    try:
        times = {c: [] for c in cases}
        rng = random.Random(123)
        with ThreadPoolExecutor(max_workers=max(case[1] for case in cases)) as pool:
            for rnd in range(a.reps + 1):
                if rnd:
                    rng.shuffle(cases)
                for config in cases:
                    # Poison the result before each pass to detect missing or
                    # out-of-place writes even when the previous answer matched.
                    c.memset(c.addressof(matrix.out), 255, c.sizeof(matrix.out))
                    ms = matrix.execute(pool, config)
                    actual = hashlib.sha256(matrix.out).hexdigest()
                    if not rnd and config == (1, 1, 1):
                        if not all(math.isfinite(v) for v in memoryview(matrix.out).cast("B").cast("f")):
                            raise ArithmeticError("Nonfinite reference")
                        reference = actual
                    if actual != reference:
                        raise ArithmeticError(f"Output differed from reference for {config}")
                    if rnd:
                        times[config].append(round(ms, 3))
        for config, values in times.items():
            print(json.dumps(dict(projection=a.projection, vectors=a.tokens, one_cpu=a.one_cpu,
                                  partition="rows" if a.weight_tiles else "vectors",
                                  threads=config[0], workers=config[1], tasks=config[2],
                                  median_ms=median(values), ms=values, sha256=reference)))
    finally:
        matrix.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine-dir", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--projection", choices=RANGES, default="attention")
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--tokens", type=int, choices=(128, 256), default=256)
    cli.add_argument("--reps", type=int, default=5)
    cli.add_argument("--one-cpu", action="store_true")
    cli.add_argument("--weight-tiles", action="store_true", help="Split output channels instead of inputs")
    benchmark(cli.parse_args())
