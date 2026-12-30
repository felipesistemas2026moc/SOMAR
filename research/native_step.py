"""Fused attention path and AVX2 reduction, with the original GGML path as control."""

import ctypes as c
import os
from pathlib import Path

from matrix import MASKS, D, I, P, clock, ms, reduce_parts


class Graph(c.Structure):
    _fields_ = [(field, P) for field in ("device", "graph", "x", "y")]


class Layer(c.Structure):
    _fields_ = [
        ("run", P),
        ("an", Graph),
        ("att", Graph),
        ("fn", Graph),
        ("pos", P),
        ("idx", P),
        ("mask", P),
        ("context", I),
    ]


def wrap(g):
    return Graph(g.m.device, g.graph, g.x, g.y)


def library(folder):
    dll = c.CDLL(str(Path(folder).resolve() / ("step.dll" if os.name == "nt" else "step.so")))
    if not hasattr(dll, "somar_context_abi") or dll.somar_context_abi() != 2:
        raise RuntimeError("Atualize a biblioteca step do SOMAR para a versão 1.1.")
    dll.somar_prepare.argtypes = [c.POINTER(Layer), I, P, P, P]
    dll.somar_prepare.restype = I
    dll.somar_finish.argtypes = [P, P, P, P]
    dll.somar_finish.restype = I
    return dll


class Transition:
    def __init__(self, folder, norms, attention):
        self.dll = library(folder)
        self.layers = [
            Layer(c.cast(a.run, P), wrap(an), wrap(a), wrap(fn), a.pos, a.idx, a.mask, len(MASKS))
            for (an, fn), a in zip(norms, attention, strict=True)
        ]
        self.state = c.create_string_buffer(4 * D)
        self.input = c.create_string_buffer(4 * D)

    def reset(self, x):
        if len(x) != 4 * D:
            raise ValueError("embedding")
        c.memmove(self.state, x, len(x))

    def prepare(self, i, pos):
        if not 0 <= pos < len(MASKS):
            raise ValueError("position")
        result = self.dll.somar_prepare(
            c.byref(self.layers[i]), pos, MASKS[pos], self.state, self.input
        )
        if result:
            raise RuntimeError(f"GGML transition {result}")
        return self.input.raw

    def finish(self, parts):
        if not 1 <= len(parts) <= 3 or any(len(x) != D * 4 for x in parts):
            raise ValueError("partial vectors")
        if self.dll.somar_finish(self.state, *parts, *([None] * (3 - len(parts)))):
            raise RuntimeError("native reduction")


def evaluate(e, group, tok, pos, emit, native, choose):
    """Same linear graphs and FP32 protocol in both paths. A barrier per FFN."""
    x = e.rows(tok)
    if native:
        native.reset(x)
    stats = [0.0] * 8
    for i, ops in enumerate(e.ffns):
        if i % e.check_every == 0:
            e.cool.check()
        t = clock()
        if native:
            b = native.prepare(i, pos)
        else:
            an, fn = e.norms[i]
            y = e.att[group][i](an(x), pos)
            x = reduce_parts(e.m, "add", [x, y])
            b = fn(x)
        stats[0] += ms(t)
        op = choose(i, ops)
        t = clock()
        for p in op.parts:
            p.start(op.idx, b, 0, 0)
        tlocal = clock()
        parts = [op.g(b)]
        stats[2] += ms(tlocal)
        wait = clock()
        for j, p in enumerate(op.parts):
            y, dt = p.finish()
            stats[3 + j] += dt
            parts.append(y)
        stats[5] += ms(wait)
        r = clock()
        if native:
            native.finish(parts)
        else:
            x = reduce_parts(e.m, "add", [x, reduce_parts(e.m, "ffn", parts)])
        stats[6] += ms(r)
        stats[1] += ms(t)
    if not emit:
        return None, stats
    t = clock()
    value, _ = e.output[group][0](e.final(native.state.raw if native else x))
    import math
    import struct

    score, out = struct.unpack("<fi", value)
    if not math.isfinite(score) or not 0 <= out < 152064:
        raise ArithmeticError("logits")
    stats[7] = ms(t)
    return out, stats


Transport = c.CFUNCTYPE(I, I, I, P, P)


class NativeLoop:
    """GGML executes all projections; only the authenticated link calls Python."""

    def __init__(self, e):
        if len(e.ffns) != 64:
            raise ValueError("Qwen32 required")
        self.e = e
        self.layers = (Layer * 64)(*e.native.layers)
        self.graphs = (Graph * 128)(
            *(wrap(plan.g) for ops in e.ffns for plan in (ops[e.group][0], ops[e.group][-1]))
        )
        self.a, self.b = c.create_string_buffer(D * 4), c.create_string_buffer(D * 4)
        self.run = e.native.dll.somar_decode
        self.run.argtypes = [P, P, I, P, P, P, P, Transport, I]
        self.run.restype = I

    def __call__(self, tok, pos, emit, assembly=False):
        if not 0 <= pos < len(MASKS):
            raise ValueError("position")
        import math
        import struct

        e = self.e
        state = e.native
        state.reset(e.rows(tok))
        t = clock()
        errors = []
        op = None

        @Transport
        def transport(i, collect, a, b):
            nonlocal op
            try:
                if not collect:
                    if i % e.check_every == 0:
                        e.cool.check()
                    ops = e.ffns[i]
                    op = e.choose(i, ops)
                    data = c.string_at(a, 4 * D)
                    for peer in op.parts:
                        peer.start(op.idx, data, 0, 0)
                    return int(op is not ops[e.group][0])
                if not 1 <= len(op.parts) <= 2:
                    raise ValueError("participants")
                for peer, target in zip(op.parts, (a, b)):
                    y, _ = peer.finish()
                    if len(y) != 4 * D:
                        raise ValueError("result")
                    c.memmove(target, y, 4 * D)
                return len(op.parts)
            except BaseException as exc:  # noqa: BLE001 - must re-raise after leaving the C callback
                errors.append(exc)
                return -1

        code = self.run(
            self.layers,
            self.graphs,
            pos,
            MASKS[pos],
            state.state,
            self.a,
            self.b,
            transport,
            int(assembly),
        )
        if errors:
            raise errors[0]
        if code:
            raise RuntimeError(f"decode {code}")
        elapsed = ms(t)
        t = clock()
        token = None
        if emit:
            data, _ = e.output[e.group][0](e.final(state.state.raw))
            score, token = struct.unpack("<fi", data)
            if not math.isfinite(score) or not 0 <= token < 152064:
                raise ArithmeticError("logits")
        return token, [elapsed, ms(t)]
