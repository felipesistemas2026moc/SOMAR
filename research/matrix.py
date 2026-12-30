"""SOMAR Matrix: CPU graphs for dense Qwen2.5 with the pinned b13801 GGML ABI.

A partition owns matching gate/up rows AND down columns. Attention is split
by intact GQA groups. Only the owner of the residual adds it. This laboratory
uses one sequence, FP32 KV and greedy selection.
"""

import ctypes as c
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gestor"))
from laboratorio_ffn import GGUF, Context, I, Motor, N, P, S, api
from pipeline_qwen import MODELOS

__all__ = ["Graph", "Motor", "Projection", "Weights", "layout", "load", "spans", "split"]

D, V = 5120, 152064
CTX = int(os.environ.get("SOMAR_CONTEXT", "256"))
if CTX not in (256, 1024, 2048):
    raise ValueError("Contexto inválido.")
F = c.c_float
clock = time.perf_counter_ns


def ms(t):
    return (clock() - t) * 1e-6


def winner(candidates):
    if not candidates or any(
        not math.isfinite(score) or not 0 <= idx < V for score, idx in candidates
    ):
        raise ValueError("invalid candidates")
    return max(candidates, key=lambda item: (item[0], -item[1]))


def split(total, shares):
    if not shares or total < len(shares) or any(not math.isfinite(v) or v <= 0 for v in shares):
        raise ValueError("invalid allocation")
    cuts = [0]
    for i in range(1, len(shares)):
        cut = round(total * sum(shares[:i]) / sum(shares))
        cuts.append(max(cuts[-1] + 1, min(cut, total - len(shares) + i)))
    return list(zip(cuts, cuts[1:] + [total]))


def spans(kind, model):
    if model not in ("14", "32"):
        raise ValueError("dense Qwen only")
    return {"ffn": MODELOS[model].ffn // 256, "out": V // 256, "att": 4}[kind]


def layout(kind, lo, hi):
    n = hi - lo
    if not 0 <= lo < hi:
        raise ValueError("empty")
    if kind == "out":
        return [("output.weight", D, n * 256, "row", lo * 256)]
    if kind == "ffn":
        return [("ffn_" + s + ".weight", D, n * 256, "row", lo * 256) for s in ("gate", "up")] + [
            ("ffn_down.weight", n * 256, D, "col", lo * 256)
        ]
    if kind != "att":
        raise ValueError("kind")
    # 640 columns per GQA group. Two groups align with 256-weight blocks.
    lo, n = 2 * lo, 2 * n
    ans = []
    for name, m in [("q", 640), ("k", 128), ("v", 128)]:
        ans.extend(
            [
                ("attn_" + name + ".weight", D, m * n, "row", lo * m),
                ("attn_" + name + ".bias", m * n, 1, "col", lo * m),
            ]
        )
    return ans + [("attn_output.weight", n * 640, D, "col", lo * 640)]


def topology():
    if os.name == "nt":
        lib = c.WinDLL("kernel32", use_last_error=True)
        size = c.c_ulong()
        lib.GetLogicalProcessorInformation(None, c.byref(size))
        raw = c.create_string_buffer(size.value)
        if not lib.GetLogicalProcessorInformation(raw, c.byref(size)) or size.value % 32:
            raise OSError("physical topology")
        rows = []
        for offset in range(0, size.value, 32):
            mask, kind = struct.unpack_from("<QI", raw, offset)
            if kind == 0:
                rows.append([i for i in range(64) if mask >> i & 1])
        return rows
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        ident = (
            Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        ).read_text()
        groups.setdefault(ident, []).append(cpu)
    return list(groups.values())


def pin(m, ids, nt):
    if not ids or not 1 <= nt <= 64:
        raise ValueError("threads")
    if os.name == "nt":
        k = c.WinDLL("kernel32", use_last_error=True)
        if not k.SetProcessAffinityMask(c.c_void_p(-1), S(sum(1 << x for x in ids))):
            raise OSError("affinity")
    else:
        for task in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(task.name), ids)
            except ProcessLookupError:
                pass
    api(m.cpu, "ggml_backend_cpu_set_n_threads", None, P, I)(m.device, nt)


class Weight(NamedTuple):
    kind: int
    cols: int
    rows: int
    data: int

    def size(self, m):
        return m.row(self.kind, self.cols) * self.rows


def view(addr, n):
    return memoryview((c.c_ubyte * n).from_address(addr)).cast("B")


class Weights:
    """CPU weight storage with typed subviews; no re-quantization."""

    def __init__(self, m, size, path=None, *, read_only=False):
        self.m = m
        self.map = None
        if path:
            import mmap

            with open(path, "rb") as f:
                self.map = mmap.mmap(
                    f.fileno(), 0, access=mmap.ACCESS_READ if read_only else mmap.ACCESS_COPY
                )
            if read_only:
                # ACCESS_COPY can reserve the entire 9 GB in Windows commit space.
                # Request the buffer through CPython. The mmap owns the immutable
                # pages and stays open until after the native backend is released.
                class Buffer(c.Structure):
                    _fields_ = [
                        ("buf", P),
                        ("obj", P),
                        ("length", c.c_ssize_t),
                        ("itemsize", c.c_ssize_t),
                        ("readonly", I),
                        ("ndim", I),
                        ("format", P),
                        ("shape", P),
                        ("strides", P),
                        ("suboffsets", P),
                        ("internal", P),
                    ]

                self.buf = Buffer()
                getbuf = c.PYFUNCTYPE(I, c.py_object, c.POINTER(Buffer), I)(
                    ("PyObject_GetBuffer", c.pythonapi)
                )
                if getbuf(self.map, c.byref(self.buf), 0) or self.buf.length != len(self.map):
                    raise ValueError("read-only model mapping")
                self.addr = self.buf.buf
            else:
                self.addr = c.addressof(c.c_char.from_buffer(self.map))
            self.native = api(m.b, "ggml_backend_cpu_buffer_from_ptr", P, P, S)(
                self.addr, len(self.map)
            )
            if not self.native:
                raise MemoryError("mapping")
        self.ctx = api(m.b, "ggml_init", P, Context)(
            Context((0 if path else size) + (2 << 20), None, bool(path))
        )
        if not self.ctx:
            raise MemoryError("weights")
        self.items = {}

    def put(self, name, ty, n, r):
        if ty not in (0, 10, 12, 13, 14, 16) or n <= 0 or r <= 0 or (ty and n % 256):
            raise ValueError("weight shape/type")
        t = api(self.m.b, "ggml_new_tensor_2d", P, P, I, N, N)(self.ctx, ty, n, r)
        self.items[name] = Weight(ty, n, r, t)
        return self.items[name]

    def close(self):
        if self.ctx:
            api(self.m.b, "ggml_free", None, P)(self.ctx)
            self.ctx = None
            if self.map is not None:
                api(self.m.b, "ggml_backend_buffer_free", None, P)(self.native)
                if hasattr(self, "buf"):
                    release = c.PYFUNCTYPE(None, P)(("PyBuffer_Release", c.pythonapi))
                    release(c.byref(self.buf))
                self.map.close()

    def chunk(self, kind, lo, hi, layer=0, base=0):
        m = self.m
        for name, n, r, axis, start in layout(kind, lo - base, hi - base):
            key = name if kind == "out" else f"blk.{layer}.{name}"
            w = self.items[key]
            if w.kind and (n % 256 or (axis == "col" and start % 256)):
                raise ValueError("unaligned block")
            row = m.row(w.kind, w.cols)
            if axis == "col":
                if start + n > w.cols or r != w.rows:
                    raise ValueError("column range")
                off = m.row(w.kind, start) if start else 0
            else:
                if start + r > w.rows or n != w.cols:
                    raise ValueError("row range")
                off = row * start
            yield w, n, r, row, off


def load(m, path, model, selected=None, verify=True, mapped=False):
    from pipeline_qwen import conferir

    dim = MODELOS[model]
    if verify:
        conferir(path, dim)
    b = m.b
    tmp = P()
    meta = api(b, "gguf_init_from_file", P, c.c_char_p, GGUF)(
        os.fsencode(path), GGUF(True, c.pointer(tmp))
    )
    if not meta or not tmp:
        raise ValueError("GGUF")
    try:
        offset = api(b, "gguf_get_data_offset", S, P)(meta)
        desc = []
        for i in range(api(b, "gguf_get_n_tensors", N, P)(meta)):
            raw = api(b, "gguf_get_tensor_name", c.c_char_p, P, N)(meta, i)
            name = raw.decode()
            if selected is not None and name not in selected:
                continue
            t = api(b, "ggml_get_tensor", P, P, c.c_char_p)(tmp, raw)
            r = api(b, "ggml_nrows", N, P)(t)
            n = api(b, "ggml_nelements", N, P)(t) // r
            ty = api(b, "gguf_get_tensor_type", I, P, N)(meta, i)
            sz = api(b, "gguf_get_tensor_size", S, P, N)(meta, i)
            if m.row(ty, n) * r != sz:
                raise ValueError("invalid GGUF row")
            desc.append(
                (offset + api(b, "gguf_get_tensor_offset", S, P, N)(meta, i), name, ty, n, r, sz)
            )
        if selected is not None and len(desc) != len(selected):
            raise ValueError("missing tensors")
        weights = Weights(
            m, sum(d[-1] for d in desc), path if mapped else None, read_only=mapped == "read"
        )
        with open(path, "rb", buffering=0) as f:
            for pos, name, ty, n, r, sz in sorted(desc):
                w = weights.put(name, ty, n, r)
                if mapped:
                    if pos + sz > len(weights.map):
                        raise ValueError("offset")
                    api(b, "ggml_backend_tensor_alloc", None, P, P, P)(
                        weights.native, w.data, weights.addr + pos
                    )
                    if m.ptr(w.data) != weights.addr + pos:
                        raise ValueError("mapping")
                else:
                    f.seek(pos)
                    if f.readinto(view(m.ptr(w.data), sz)) != sz:
                        raise EOFError("short tensor")
        return weights
    finally:
        api(b, "gguf_free", None, P)(meta)
        api(b, "ggml_free", None, P)(tmp)


class Graph:
    def __init__(self, m, arena=2 << 20):
        self.m = m
        self.ctx = api(m.b, "ggml_init", P, Context)(Context(arena, None, False))
        if not self.ctx:
            raise MemoryError("graph")
        self.run = api(m.b, "ggml_backend_graph_compute", I, P, P)

    def op(self, name, types, *args):
        return api(self.m.b, "ggml_" + name, P, P, *types)(self.ctx, *args)

    def buf(self, ty, n, r=1):
        a = self.op("new_tensor_2d", [I, N, N], ty, n, r)
        c.memset(self.m.ptr(a), 0, self.m.row(ty, n) * r)
        return a

    def linear(self, a, x):
        return self.op("mul_mat", [P, P], a, x)

    def add(self, a, b):
        return self.op("add", [P, P], a, b)

    def finish(self, y):
        self.graph = self.op("new_graph_custom", [S, c.c_bool], 256, False)
        api(self.m.b, "ggml_build_forward_expand", None, P, P)(self.graph, y)
        self.y = self.m.ptr(y)

    def go(self):
        if self.run(self.m.device, self.graph):
            raise RuntimeError("CPU graph")

    def close(self):
        if self.ctx:
            api(self.m.b, "ggml_free", None, P)(self.ctx)
            self.ctx = None


class Projection(Graph):
    def __init__(
        self,
        weights,
        kind,
        lo,
        hi,
        layer=0,
        base=0,
        *,
        allow_end=False,
        batch=1,
        span=CTX,
        shared_kv=None,
    ):
        if batch not in (1, 2, 4, 8, 16, 32) or (kind == "out" and batch != 1):
            raise ValueError("batch shape")
        if not batch <= span <= CTX or span % 32:
            raise ValueError("attention span")
        self.batch, self.span, self.kv = batch, span, []
        self.shared_kv = shared_kv
        # FP32 K, V and the contiguous V transpose plus the attention scores.
        arena = 2 << 20
        if kind == "att":
            arena += span * (hi - lo) * 2 * (128 + 16 * batch) * 4
            if shared_kv is None:
                arena += CTX * (hi - lo) * 2 * 256 * 4
            arena += (batch - 1) * 4 * (10 * D + span)
        elif kind == "ffn":
            arena += (batch - 1) * 4 * (2 * D + 3 * (hi - lo) * 256)
        super().__init__(weights.m, arena)
        self.kind, self.lo, self.hi = kind, lo, hi
        tensors = [
            self.op("view_2d", [P, N, N, S, S], w.data, n, r, row, off)
            for w, n, r, row, off in weights.chunk(kind, lo, hi, layer, base)
        ]
        x = self.buf(0, D, batch)
        self.x = self.m.ptr(x)
        if kind == "ffn":
            gate, up, down = tensors
            h = self.op("swiglu_split", [P, P], self.linear(gate, x), self.linear(up, x))
            out = self.linear(down, h)
        elif kind == "out":
            logits = self.linear(tensors[0], x)
            ban = self.buf(0, (hi - lo) * 256)
            for stop in () if allow_end else (151643, 151645):
                if lo * 256 <= stop < hi * 256:
                    F.from_address(self.m.ptr(ban) + 4 * (stop - lo * 256)).value = -math.inf
            scores = self.add(logits, ban)
            self.scores = self.m.ptr(scores)
            out = self.op("argmax", [P], scores)
        else:
            out = self.attention(tensors, x, 2 * (hi - lo))
        self.finish(out)

    def attention(self, ts, x, h):
        op = self.op

        def shape(x, a, b, d):
            return op("reshape_3d", [P, N, N, N], x, a, b, d)

        def perm(x, i, j, k):
            return op("permute", [P, I, I, I, I], x, i, j, k, 3)

        n, span = self.batch, self.span
        # Native single-token transitions always copy CTX mask entries.
        pos, idx = self.buf(26, n), self.buf(27, n)
        mask = self.buf(0, CTX if n == 1 else span, n)
        self.pos, self.idx, self.mask = [self.m.ptr(a) for a in (pos, idx, mask)]
        if n == 1 and span < CTX:
            mask = op("view_2d", [P, N, N, S, S], mask, span, 1, span * 4, 0)

        def rope(z):
            return op(
                "rope_ext",
                [P, P, P, I, I, I, F, F, F, F, F, F],
                z,
                pos,
                None,
                128,
                2,
                32768,
                1e6,
                1.0,
                0.0,
                1.0,
                32.0,
                1.0,
            )

        def cache(z):
            k = (
                self.buf(0, 128 * h, CTX)
                if self.shared_kv is None
                else self.shared_kv[len(self.kv)]
            )
            self.kv.append(k)
            flat = op("cont_2d", [P, N, N], z, 128 * h, n)
            updated = op("set_rows", [P, P, P], k, flat, idx)
            if span < CTX:
                updated = op("view_2d", [P, N, N, S, S], updated, 128 * h, span, 512 * h, 0)
            return shape(updated, 128, h, span)

        q, k, v = [
            shape(self.add(self.linear(ts[i], x), ts[i + 1]), 128, h * (5 if i == 0 else 1), n)
            for i in (0, 2, 4)
        ]
        q = perm(rope(q), 0, 2, 1)
        k = perm(cache(rope(k)), 0, 2, 1)
        v = op("cont", [P], perm(cache(v), 1, 2, 0))
        a = op("soft_max_ext", [P, P, F, F], self.linear(k, q), mask, 1 / math.sqrt(128), 0.0)
        z = op("cont_2d", [P, N, N], perm(self.linear(v, a), 0, 2, 1), h * 640, n)
        return self.linear(ts[-1], z)

    def __call__(self, data, pos=0):
        if len(data) != 4 * D * self.batch:
            raise ValueError("input")
        c.memmove(self.x, data, len(data))
        if self.kind == "att":
            if not 0 <= pos <= self.span - self.batch:
                raise ValueError("position")
            for j in range(self.batch):
                I.from_address(self.pos + 4 * j).value = N.from_address(self.idx + 8 * j).value = (
                    pos + j
                )
                c.memmove(self.mask + 4 * self.span * j, MASKS[pos + j], 4 * self.span)
        self.go()
        if self.kind == "out":
            i = I.from_address(self.y).value
            if not 0 <= i < (self.hi - self.lo) * 256:
                raise ArithmeticError("token")
            return struct.pack("<fi", F.from_address(self.scores + 4 * i).value, self.lo * 256 + i)
        return c.string_at(self.y, 4 * D * self.batch)


MASKS = [
    struct.pack("<f", 0.0) * (i + 1) + struct.pack("<f", -math.inf) * (CTX - i - 1)
    for i in range(CTX)
]


def combine(kind, parts):
    if kind == "out":
        return struct.pack("<fi", *winner([struct.unpack("<fi", p) for p in parts]))
    if len(parts) == 1:
        return parts[0]
    vals = [memoryview(b).cast("f") for b in parts]
    if any(len(a) != D for a in vals):
        raise ValueError("truncated result")
    if len(vals) == 2:
        out = [a + b for a, b in zip(*vals)]
    else:
        out = [sum(q) for q in zip(*vals)]
    return struct.pack(f"<{D}f", *out)


class Sum(Graph):
    """Single-thread native reduction, independent of compute thread count."""

    def __init__(self, m, num):
        super().__init__(m, 1 << 18)
        self.device = api(m.cpu, "ggml_backend_cpu_init", P)()
        api(m.cpu, "ggml_backend_cpu_set_n_threads", None, P, I)(self.device, 1)
        buf = [self.buf(0, D) for _ in range(num)]
        self.inputs = [m.ptr(b) for b in buf]
        y = buf[0]
        for b in buf[1:]:
            y = self.add(y, b)
        self.finish(y)

    def __call__(self, parts):
        if len(parts) != len(self.inputs) or any(len(p) != 4 * D for p in parts):
            raise ValueError("partial vectors")
        for x, b in zip(self.inputs, parts):
            c.memmove(x, b, 4 * D)
        if self.run(self.device, self.graph):
            raise RuntimeError("reduction")
        return c.string_at(self.y, 4 * D)

    def close(self):
        if self.ctx:
            api(self.m.b, "ggml_backend_free", None, P)(self.device)
        super().close()


def reduce_parts(m, kind, parts):
    if kind == "out" or len(parts) == 1:
        return combine(kind, parts)
    if not hasattr(m, "reducers"):
        m.reducers = {}
    if len(parts) not in m.reducers:
        m.reducers[len(parts)] = Sum(m, len(parts))
    return m.reducers[len(parts)](parts)
