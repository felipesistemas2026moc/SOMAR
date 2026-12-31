"""One Wan projection on multiple Windows CPUs, with an existing private file share.

Run one worker per peer with its own temporary directory and a common random
--job identifier. Give the coordinator those directories in rank order. There
is no listener, remote code execution, pickle, or credential in this protocol.
Only for trusted lab machines. Inputs are synthetic. Includes a separate
full-width local control to check every result. Not a full denoising pass.
"""

import argparse
import array
import concurrent.futures
from contextlib import ExitStack
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import struct
import tempfile
import time

if __package__:
    from .wan_matrix import Context, I, N, P, RANGES, WIDTH, api, weights
else:
    from wan_matrix import Context, I, N, P, RANGES, WIDTH, api, weights


STRIDE = WIDTH // 32 * 18
clock = time.perf_counter


class CpuTraits(c.Structure):
    _fields_ = [("quant", P), ("dot", P), ("kind", I), ("rows", N)]


def core_mask(ids, allowed):
    if not ids or len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= 64:
        raise ValueError("Expected distinct logical processor numbers in one Windows group")
    mask = sum(1 << i for i in ids)
    if mask & ~allowed:
        raise ValueError("Requested CPUs outside this process's allowed set")
    return mask


def bind_process(ids):
    # Apply only to this lab process, never to its parent or the renderer.
    kernel = c.WinDLL("kernel32", use_last_error=True)
    allowed, system = c.c_size_t(), c.c_size_t()
    if not api(kernel, "GetProcessAffinityMask", I, P, P, P)(
            -1, c.byref(allowed), c.byref(system)):
        raise c.WinError(c.get_last_error())
    mask = core_mask(ids, allowed.value)
    if not api(kernel, "SetProcessAffinityMask", I, P, c.c_size_t)(-1, mask):
        raise c.WinError(c.get_last_error())


def spans(rows, shares):
    if len(shares) < 2 or min(shares) < 1 or rows % 16:
        raise ValueError("Need at least two positive shares and aligned channels")
    total = sum(shares)
    cuts = [16 * (rows // 16 * sum(shares[:i]) // total) for i in range(len(shares) + 1)]
    if any(x >= y for x, y in zip(cuts, cuts[1:])):
        raise ValueError("One processor would receive an empty range")
    return list(zip(cuts, cuts[1:]))


def merge(parts, ranges, rows, batch):
    # GGML returns all output rows of vector 0, then all rows of vector 1, etc.
    result = bytearray(rows * batch * 4)
    offset = 0
    for (lo, hi), data in zip(ranges, parts, strict=True):
        width = (hi - lo) * 4
        if lo != offset or not lo < hi <= rows or len(data) != width * batch:
            raise ValueError("Missing, overlapping or truncated partition")
        src = memoryview(data)
        for i in range(batch):
            index = (i * rows + lo) * 4
            result[index:index + width] = src[i * width:(i + 1) * width]
        offset = hi
    if offset != rows:
        raise ValueError("Incomplete result")
    return result


class Shard:
    """One contiguous row range of a verified Q4_0 projection."""

    def __init__(self, a, w, packed=False):
        folder = a.engine_dir.resolve()
        self.directory = os.add_dll_directory(str(folder))
        b = c.CDLL(str(folder / "ggml-base.dll"))
        cpu = c.CDLL(str(folder / "ggml-cpu-haswell.dll"))
        self.b, self.cpu = b, cpu
        self.backend = api(cpu, "ggml_backend_cpu_init", P)()
        if not self.backend:
            raise MemoryError("CPU backend")
        api(cpu, "ggml_backend_cpu_set_n_threads", None, P, I)(self.backend, a.threads)
        rows = len(w) // STRIDE
        self.elements = a.batch * WIDTH
        self.in_size, self.out_size = self.elements * 4, a.batch * rows * 4
        if packed:
            traits = api(cpu, "ggml_get_type_traits_cpu", c.POINTER(CpuTraits), I)
            if traits(2).contents.kind != 8 or not traits(8).contents.quant:
                raise ValueError("Expected Q4_0 x Q8_0 CPU kernel")
            self.in_size = self.elements // 32 * 34
            self.quantize = c.CFUNCTYPE(None, P, P, N)(traits(8).contents.quant)
        arena = (8 << 20) + len(w) + self.in_size + self.out_size
        ctx = api(b, "ggml_init", P, Context)(Context(arena, None, False))
        if not ctx:
            raise MemoryError("ggml arena")
        self.ctx = ctx
        tensor = api(b, "ggml_new_tensor_2d", P, P, I, N, N)
        ptr = api(b, "ggml_get_data", P, P)
        t = tensor(ctx, 2, WIDTH, rows)
        if api(b, "ggml_nbytes", N, P)(t) != len(w):
            raise ValueError("Weight size mismatch")
        c.memmove(ptr(t), w, len(w))
        x = tensor(ctx, 8 if packed else 0, WIDTH, a.batch)
        if api(b, "ggml_nbytes", N, P)(x) != self.in_size:
            raise ValueError("Unexpected activation layout")
        y = api(b, "ggml_mul_mat", P, P, P, P)(ctx, t, x)
        self.src, self.dst = ptr(x), ptr(y)
        self.graph = api(b, "ggml_new_graph_custom", P, P, N, c.c_bool)(ctx, 16, False)
        api(b, "ggml_build_forward_expand", None, P, P)(self.graph, y)
        self.run = api(b, "ggml_backend_graph_compute", I, P, P)

    def pack(self, x):
        # Reuse the CPU kernel's own activation quantization on every peer.
        # Check against the unmodified FP32-input graph for every batch.
        if len(x) != self.elements * 4:
            raise ValueError("Bad unpacked activation size")
        out = c.create_string_buffer(self.in_size)
        self.quantize(x, out, self.elements)
        return out.raw

    def __call__(self, x):
        if len(x) != self.in_size:
            raise ValueError("Bad activation size")
        c.memmove(self.src, x, len(x))
        if self.run(self.backend, self.graph):
            raise RuntimeError("Projection failed")
        return c.string_at(self.dst, self.out_size)

    def close(self):
        api(self.b, "ggml_backend_free", None, P)(self.backend)
        api(self.b, "ggml_free", None, P)(self.ctx)
        self.directory.close()


def send(stream, sequence, data):
    # Single writer and one request in flight per direction. Keep both files
    # open: negative lookups of new SMB filenames can be cached for seconds.
    stream.seek(8)
    if stream.write(data) != len(data):
        raise IOError("Short payload write")
    stream.seek(0)
    if stream.write(struct.pack("<Q", sequence)) != 8:
        raise IOError("Short sequence write")


def receive(stream, sequence, length, timeout=50):
    deadline = clock() + timeout
    while clock() < deadline:
        stream.seek(0)
        if stream.read(8) == struct.pack("<Q", sequence):
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Bad packet size")
            return data
        time.sleep(0.001)
    raise TimeoutError("No matching worker sequence")


def identify(a, rank, span, w):
    header = (a.projection, rank, *span, a.batch, a.reps, a.job, a.q8_wire)
    return hashlib.sha256(repr(header).encode() + w).digest()


def worker(a, ranges):
    start, stop = ranges[a.rank]
    with a.model.open("rb") as f:
        f.seek(RANGES[a.projection][0] + start * STRIDE)
        data = f.read((stop - start) * STRIDE)
    if len(data) != (stop - start) * STRIDE:
        raise ValueError("Short weight read")
    with tempfile.TemporaryDirectory(dir=a.scratch, prefix=a.job + "-") as tmp, ExitStack() as stack:
        channel = Path(tmp)
        inbound = stack.enter_context((channel / "inputs").open("x+b", buffering=0))
        outbound = stack.enter_context((channel / "outputs").open("x+b", buffering=0))
        inbound.write(bytes(8))
        send(outbound, 1, identify(a, a.rank, (start, stop), data))
        if receive(inbound, 1, 1) != b"1":
            raise ValueError("Unverified weights")
        engine = Shard(a, data, a.q8_wire)
        try:
            for i in range(a.reps + 1):
                x = receive(inbound, i + 2, engine.in_size)
                t = clock()
                out = engine(x)
                ms = (clock() - t) * 1000
                send(outbound, i + 2, struct.pack("<d", ms) + out)
            receive(inbound, a.reps + 3, 1)
            # Release the peer's handles before the temporary directory closes.
            time.sleep(0.2)
        finally:
            engine.close()
    print(json.dumps(dict(rank=a.rank, rows=[start, stop], calls=a.reps + 1)))


def connect(parent, job, stack):
    deadline = clock() + 45
    while clock() < deadline:
        matches = list(parent.glob(job + "-*"))
        if len(matches) == 1 and (matches[0] / "outputs").is_file():
            return tuple(stack.enter_context((matches[0] / name).open("r+b", buffering=0))
                         for name in ("inputs", "outputs"))
        time.sleep(0.05)
    raise TimeoutError("Worker did not enter the lab")


def remote(channel, i, x, size):
    send(channel[0], i + 2, x)
    data = receive(channel[1], i + 2, 8 + size)
    return struct.unpack_from("<d", data)[0], data[8:]


def coordinate(a, ranges, stack):
    w, rows = weights(a.model, a.projection)
    peers = [connect(parent, a.job, stack) for parent in a.peer]
    lengths = []
    for i, peer in enumerate(peers, 1):
        lo, hi = ranges[i]
        expected = identify(a, i, (lo, hi), w[lo * STRIDE:hi * STRIDE])
        if receive(peer[1], 1, 32) != expected:
            raise ValueError("Remote weights or layout do not match the verified control")
        lengths.append((hi - lo) * a.batch * 4)
        send(peer[0], 1, b"1")
    local = Shard(a, w[:ranges[0][1] * STRIDE], a.q8_wire)
    control = Shard(a, w)
    rng = random.Random(a.seed)
    stats = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(peers)) as pool:
            for i in range(a.reps + 1):
                x = array.array("f", (rng.uniform(-1, 1) for _ in range(a.batch * WIDTH))).tobytes()
                # Alternate order. The control is never running during the distributed pass.
                for distributed in ([False, True] if i % 2 == 0 else [True, False]):
                    t = clock()
                    if not distributed:
                        reference = control(x)
                        solo = (clock() - t) * 1000
                        continue
                    payload = local.pack(x) if a.q8_wire else x
                    pending = [pool.submit(remote, peer, i, payload, size)
                               for peer, size in zip(peers, lengths)]
                    begin = clock()
                    own = local(payload)
                    here = (clock() - begin) * 1000
                    replies = [p.result() for p in pending]
                    before_merge = clock()
                    output = merge([own] + [b for _, b in replies], ranges, rows, a.batch)
                    end = clock()
                    elapsed = (end - t) * 1000
                if output != reference:
                    raise ArithmeticError(f"Distributed output differs from control at {i}")
                if not i:
                    if not all(math.isfinite(v) for v in memoryview(output).cast("f")):
                        raise ArithmeticError("Nonfinite answer")
                    continue
                line = dict(solo=solo, joint=elapsed, local=here,
                            merge=(end - before_merge) * 1000,
                            **{f"worker{n}": ms for n, (ms, _) in enumerate(replies, 1)})
                if len(peers) == 1:
                    line["overlap_floor"] = max(0, here + replies[0][0] - elapsed)
                stats.append({k: round(v, 3) for k, v in line.items()})
        for peer in peers:
            send(peer[0], a.reps + 3, b"1")
            peer[0].close()
            peer[1].close()
    finally:
        local.close()
        control.close()
    print(json.dumps(dict(projection=a.projection, rows=ranges, batch=a.batch, seed=a.seed,
                          q8_wire=a.q8_wire, sent_bytes=len(peers) * len(payload), received_bytes=sum(lengths),
                          exact=len(stats), wins=sum(r["joint"] < r["solo"] for r in stats),
                          median_ms={k: median(r[k] for r in stats) for k in stats[0]},
                          samples=stats)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection", choices=RANGES, default="ffn")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--engine-dir", type=Path, required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--shares", required=True, help="Positive relative row shares in rank order")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--cpus", help="Optional comma-separated logical CPUs for this process")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=321, help="Synthetic input stream on the coordinator")
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--peer", type=Path, action="append", default=[])
    p.add_argument("--q8-wire", action="store_true", help="Quantize once before dispatch")
    p.add_argument("--scratch", type=Path)
    a = p.parse_args()
    if not re.fullmatch("[0-9a-f]{32}", a.job) or not 1 <= a.threads <= 64:
        p.error("Use a fresh 32-hex job ID and 1 to 64 native threads")
    if not 1 <= a.batch <= 4096 or not 1 <= a.reps <= 101:
        p.error("Invalid laboratory size")
    ranges = spans(RANGES[a.projection][1], list(map(int, a.shares.split(","))))
    if a.cpus:
        bind_process(list(map(int, a.cpus.split(","))))
    if a.rank == 0 and len(a.peer) == len(ranges) - 1:
        with ExitStack() as stack:
            coordinate(a, ranges, stack)
    elif 0 < a.rank < len(ranges) and a.scratch and not a.peer:
        worker(a, ranges)
    else:
        p.error("Provide one peer directory per worker or specify a worker rank and scratch")


if __name__ == "__main__":
    main()
