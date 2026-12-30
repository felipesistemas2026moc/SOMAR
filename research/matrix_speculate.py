"""Exact greedy speculative decoding experiment with only the two catalog models.

A 14B draft chain on two independent Windows hosts is mediated over the
existing TLS connections. The Linux CPU verifies short batches on the full
32B graph. The KV cache is positional: the next call overwrites rejected
positions, and its causal mask hides every later position.
"""

import argparse
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from matrix import (
    CTX,
    MODELOS,
    D,
    Graph,
    Motor,
    V,
    Weights,
    clock,
    layout,
    load,
    ms,
    pin,
    topology,
    view,
)
from matrix_lab import Cooling, log, path_for
from matrix_link import connect, readbuf, recv, send, tls_server

# isort: split
import pipeline_qwen as qwen


def accept(proposals, actual):
    if len(actual) != len(proposals) + 1:
        raise ValueError("missing bonus token")
    for i, (a, b) in enumerate(zip(proposals, actual)):
        if a != b:
            return actual[: i + 1], i
    return actual, len(proposals)


def schema(lo, hi):
    d = MODELOS["14"]
    if not 0 <= lo < hi <= d.camadas:
        raise ValueError("layer range")
    if lo == 0:
        yield "token_embd.weight", D, V
    for j in range(lo, hi):
        prefix = f"blk.{j}."
        for k in ("attn", "ffn"):
            yield prefix + k + "_norm.weight", D, 1
        for kind, count in [("att", 4), ("ffn", d.ffn // 256)]:
            for name, n, r, _, _ in layout(kind, 0, count):
                yield prefix + name, n, r
    if hi == d.camadas:
        yield "output_norm.weight", D, 1
        yield "output.weight", D, V


class Stage:
    def __init__(self, m, w, label, lo, hi, widths):
        if qwen.CTX != CTX:
            raise ValueError("dedicated context required")
        self.cache = Graph(m, (2 << 20) + 2 * (hi - lo) * 1024 * CTX * 4)
        banks = [self.cache.buf(0, 1024, CTX) for _ in range(2 * (hi - lo))]
        base = SimpleNamespace(kv=banks, pesos={k: t.data for k, t in w.items.items()})
        self.graphs = {
            n: qwen.Trecho(
                m,
                None,
                lo,
                hi,
                True,
                n,
                base,
                dim=MODELOS[label],
                vagas=1,
                verificado=True,
                flex=True,
            )
            for n in widths
        }

    def run(self, pos, nt, x):
        return self.graphs[nt].linhas([(0, pos + i) for i in range(nt)], x, True, False)

    def close(self):
        for g in self.graphs.values():
            g.fechar()
        self.cache.close()


def provision(s, w, lo, hi):
    tensors = []
    for key, n, r in schema(lo, hi):
        t = w.items[key]
        if (t.cols, t.rows) != (n, r):
            raise ValueError("catalog")
        tensors.append(t)
    send(s, b"D", json.dumps([lo, hi, [t.kind for t in tensors]]).encode())
    if recv(s, b"D")[1] != b"ok":
        raise RuntimeError("worker limits")
    for t in tensors:
        s.sendall(view(w.m.ptr(t.data), t.size(w.m)))
    return json.loads(recv(s, b"D")[1])


def available_windows():
    import ctypes as c

    buf = c.create_string_buffer(64)
    c.c_uint32.from_buffer(buf).value = 64
    if not c.WinDLL("kernel32").GlobalMemoryStatusEx(buf):
        raise OSError("memory")
    return struct.unpack_from("<Q", buf, 16)[0] // (1 << 20)


def worker(a):
    m = Motor(a.motor, a.threads, "haswell")
    with connect(a.host, a.port, a.session) as s:
        print("TLS connected", flush=True)
        lo, hi, types = json.loads(recv(s, b"D")[1])
        shapes = list(schema(lo, hi))
        if len(types) != len(shapes):
            raise ValueError("types")
        size = 0
        for (name, n, r), ty in zip(shapes, types):
            if ty not in ((0,) if r == 1 else (12, 14)):
                raise ValueError("type")
            size += m.row(ty, n) * r
        if size > a.mib * (1 << 20) or size // (1 << 20) + 1250 > available_windows():
            raise MemoryError("headroom")
        w = Weights(m, size)
        send(s, b"D", b"ok")
        for (key, n, r), ty in zip(shapes, types):
            t = w.put(key, ty, n, r)
            readbuf(s, view(m.ptr(t.data), t.size(m)))
        g = Stage(m, w, "14", lo, hi, [1, 2, 4])
        send(s, b"D", json.dumps([size, available_windows()]).encode())
        while True:
            op, b = recv(s)
            if op == b"Q":
                break
            if op != b"T":
                raise ValueError("request")
            pos, n = struct.unpack_from("!HB", b)
            if n not in g.graphs or pos + n > CTX:
                raise ValueError("positions")
            inp = list(struct.unpack(f"<{n}i", b[3:])) if lo == 0 else b[3:]
            y = g.run(pos, n, inp)
            send(s, b"T", y if lo == 0 else struct.pack(f"<{n}i", *y))
        g.close()
        w.close()


def draft(socks, pos, ids):
    n = len(ids)
    header = struct.pack("!HB", pos, n)
    b = struct.pack(f"<{n}i", *ids)
    for s in socks:
        send(s, b"T", header + b)
        b = recv(s, b"T")[1]
    out = list(struct.unpack(f"<{n}i", b))
    if any(not 0 <= t < V for t in out):
        raise ValueError("candidate")
    return out


def steps(sequence):
    pos = 0
    while pos < len(sequence):
        n = next(i for i in [4, 2, 1] if i + pos <= len(sequence))
        yield pos, sequence[pos : pos + n]
        pos += n


def run(a):
    cool = Cooling()
    m = Motor(a.motor, a.threads, "haswell")
    pin(m, [t[0] for t in topology()[: a.threads]], a.threads)
    socks = tls_server(a.listen, a.port, a.workers, a.session)
    try:
        d = load(m, path_for(a, "14"), "14", verify=False, mapped=True)
        for s, (i, j) in zip(socks, [(0, 14), (14, 48)]):
            log(draft=[i, j], weight_and_free=provision(s, d, i, j))
            cool.check()
        d.close()
        path = path_for(a, "32")
        target = load(m, path, "32", verify=False, mapped=True)
        vocab = qwen.Vocabulario(SimpleNamespace(motor=str(a.motor), modelo=str(path)))
        prompt = vocab.ids(a.prompt)
        if len(prompt) + a.tokens + 4 >= CTX:
            raise ValueError("context")
        g = Stage(m, target, "32", 0, 64, [1, 2, 3, 4])

        def propose_prefix():
            for pos, toks in steps(prompt[:-1]):
                draft(socks, pos, toks)

        with ThreadPoolExecutor(1) as pool:
            f = pool.submit(propose_prefix)
            for pos, toks in steps(prompt[:-1]):
                cool.check()
                g.run(pos, len(toks), toks)
                log(prefix=pos + len(toks), temp=cool.temp())
            f.result()
            # Same prefix on each run. Subsequent cache positions are causally masked.
            for count in (0, 2):
                out = []
                proposed = accepted = rounds = 0
                predict = verify = 0.0
                p0 = cool.total
                start = clock()
                while len(out) < a.tokens:
                    cool.check()
                    pos = len(prompt) - 1 + len(out)
                    b = [out[-1] if out else prompt[-1]]
                    k = min(count, a.tokens - len(out) - 1)
                    t = clock()
                    for i in range(k):
                        b.append(draft(socks, pos + i, [b[-1]])[0])
                    predict += ms(t)
                    # If both candidates are accepted the draft KV must also contain
                    # the last candidate. Prepare this state during target verification.
                    if k:
                        f = pool.submit(draft, socks, pos + k, [b[-1]])
                    t = clock()
                    actual = g.run(pos, len(b), b)
                    verify += ms(t)
                    if k:
                        f.result()
                    added, n = accept(b[1:], actual)
                    accepted += n
                    proposed += k
                    out.extend(added)
                    rounds += 1
                    if rounds % 8 == 0:
                        log(
                            step=rounds,
                            draft=count,
                            tokens=len(out),
                            accepted=accepted,
                            temp=cool.temp(),
                        )
                elapsed = ms(start) / 1000
                if count == 0:
                    ref = out[:]
                log(
                    finished=count,
                    ids=out,
                    accepted=accepted,
                    proposed=proposed,
                    rounds=rounds,
                    same=ref == out,
                    temperature=cool.temp(),
                    total=elapsed,
                    active=elapsed - cool.total + p0,
                    draft_seconds=predict / 1000,
                    verify_seconds=verify / 1000,
                )
        g.close()
        target.close()
        vocab.fechar()
        log(completed=True, peak=cool.peak)
    finally:
        for s in socks:
            try:
                send(s, b"Q", b"")
            except OSError:
                pass
            s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host")
    p.add_argument("--listen")
    p.add_argument("--workers", nargs=2)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--port", type=int, default=49327)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--mib", type=int, default=0)
    p.add_argument("--models", type=Path)
    p.add_argument("--verified", type=Path)
    p.add_argument("--prompt", default="Liste os números de 1 a 200 separados por vírgulas.")
    p.add_argument("--tokens", type=int, default=16)
    a = p.parse_args()
    qwen.CTX = CTX
    if not 1 <= a.threads <= 32 or not 2 <= a.tokens < CTX:
        raise ValueError("options")
    if a.host:
        worker(a)
    else:
        run(a)
