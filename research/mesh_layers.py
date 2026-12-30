"""Control for the lab. Two consecutive ranges of whole Qwen32 layers, one vector per step."""

import json
import struct
from pathlib import Path
from types import SimpleNamespace

from matrix import CTX, D, V, Graph, Motor, Weights, layout, view
from matrix_decode import memory
from matrix_link import readbuf, recv, send
from mesh_node import heat, model, threads
import pipeline_qwen as qwen

CUT = 20
STEP = struct.Struct("!H?")
REPLY = struct.Struct("!iI")


def schema():
    yield "token_embd.weight", D, V
    for i in range(CUT):
        for name in ("attn", "ffn"):
            yield f"blk.{i}.{name}_norm.weight", D, 1
        for kind, hi in (("att", 4), ("ffn", 108)):
            for name, n, r, _, _ in layout(kind, 0, hi):
                yield f"blk.{i}.{name}", n, r


class Stage:
    def __init__(self, m, w, lo, hi):
        qwen.CTX = CTX
        count = 2 * (hi - lo)
        self.cache = Graph(m, (2 << 20) + count * 1024 * CTX * 4)
        base = SimpleNamespace(
            kv=[self.cache.buf(0, 1024, CTX) for _ in range(count)],
            pesos={key: t.data for key, t in w.items.items()},
        )
        self.runner = qwen.Trecho(
            m,
            None,
            lo,
            hi,
            False,
            1,
            base,
            dim=qwen.MODELOS["32"],
            vagas=1,
            verificado=True,
            flex=True,
        )

    def close(self):
        self.runner.fechar()
        self.cache.close()


def serve(s, path, n):
    if n not in (8, 9):
        raise ValueError("Server threads")
    m = Motor(Path.cwd(), n, "haswell")
    threads(m, n)
    w = model(path, m, True)
    cool = heat()
    tensors = []
    for key, cols, rows in schema():
        t = w.items[key]
        if (t.cols, t.rows) != (cols, rows):
            raise ValueError("Invalid stage")
        tensors.append(t)
    send(s, b"D", json.dumps([t.kind for t in tensors]).encode())
    recv(s, b"D")
    for t in tensors:
        s.sendall(view(m.ptr(t.data), t.size(m)))
    # The stage just transmitted would otherwise stay resident until memory pressure.
    # Drop those pages without evicting anything owned by other processes.
    tensors.clear()
    w.close()
    w = model(path, m, True)
    stage = Stage(m, w, CUT, 64)
    send(s, b"D", b"")
    try:
        while True:
            op, data = recv(s)
            if op == b"Q":
                break
            if op != b"T" or len(data) != STEP.size + 4 * D:
                raise ValueError("Hidden state")
            pos, emit = STEP.unpack_from(data)
            cool.check()
            if memory() < 650:
                raise MemoryError("Server")
            y = stage.runner.executar(0, pos, data[STEP.size :], emit)
            send(s, b"T", REPLY.pack(y if emit else -1, memory()))
    finally:
        stage.close()
        w.close()


class Consecutive:
    def __init__(self, s, motor, n=8):
        self.s = s
        self.cool = heat()
        self.free = 0
        m = Motor(motor, 6, "haswell")
        threads(m, 6)
        send(s, b"L", str(n).encode())
        kinds = json.loads(recv(s, b"D")[1])
        spec = list(zip(schema(), kinds, strict=True))
        for (_, _, rows), ty in spec:
            if type(ty) is not int or ty not in (
                (0,) if rows == 1 else (10, 12, 13, 14, 16)
            ):
                raise ValueError("Weight type")
        self.size = sum(m.row(ty, cols) * rows for (_, cols, rows), ty in spec)
        if memory() < 1200 + self.size // (1 << 20) + CTX * CUT // 128:
            raise MemoryError("i5")
        self.w = Weights(m, self.size)
        send(s, b"D", b"")
        for (name, cols, rows), ty in spec:
            t = self.w.put(name, ty, cols, rows)
            readbuf(s, view(m.ptr(t.data), t.size(m)))
        self.stage = Stage(m, self.w, 0, CUT)
        recv(s, b"D")

    def one(self, group, tok, pos, emit=True):
        self.cool.check()
        if memory() < 650:
            raise MemoryError("i5")
        x = self.stage.runner.executar(0, pos, [tok], False)
        send(self.s, b"T", STEP.pack(pos, emit) + x)
        value, self.free = REPLY.unpack(recv(self.s, b"T")[1])
        if (emit and not 0 <= value < V) or (not emit and value != -1):
            raise ArithmeticError("Stage token")
        return (value if emit else None), []

    def close(self):
        send(self.s, b"Q", b"")
        self.stage.close()
        self.w.close()
