"""Ephemeral, pinned TLS transport for the SOMAR Matrix research graphs.

All input is tensor data or bounded control records. Both endpoints must
belong to the same trusted experiment. No received paths or code are used.
"""

import hashlib
import hmac
import json
import socket
import ssl
import struct
import time
from contextlib import nullcontext
from pathlib import Path

from matrix import (
    D,
    Motor,
    Projection,
    Weights,
    c,
    clock,
    layout,
    ms,
    pin,
    spans,
    topology,
    view,
)

HEADER = struct.Struct("!cI")
EXEC = struct.Struct("!HBH")
LENGTH = (D * 4, D * 2, D // 32 * 34)
LIMIT = 1 << 20


def encode(m, mode, x):
    return (lambda z: z, m.half, m.quant)[mode](x)


def decode(m, mode, x):
    return (lambda z: z, m.expand, m.dequant)[mode](x)


def read(s, n):
    b = bytearray(n)
    readbuf(s, memoryview(b))
    return bytes(b)


def readbuf(s, b):
    while len(b):
        k = s.recv_into(b, min(len(b), 256 * 1024))
        if not k:
            raise EOFError("connection closed")
        b = b[k:]


def send(s, cmd, b):
    if len(b) > LIMIT:
        raise ValueError("message size")
    s.sendall(HEADER.pack(cmd, len(b)) + b)


def recv(s, cmd=None):
    op, n = HEADER.unpack(read(s, HEADER.size))
    if n > LIMIT or (cmd is not None and op != cmd):
        raise ValueError("unexpected frame")
    return op, read(s, n)


def rpc(s, op, params):
    send(s, op, json.dumps(params).encode())
    return json.loads(recv(s, op)[1])


def tls_server(ip, port, allowed, folder, timeout=90):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(folder / "session.pem", folder / "key.pem")
    secret = bytes.fromhex((folder / "auth").read_text())
    if len(secret) != 32 or not allowed:
        raise ValueError("session")
    conns = {}
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((ip, port))
        listener.listen(len(allowed))
        end = time.monotonic() + timeout
        try:
            while len(conns) < len(allowed):
                listener.settimeout(max(0.1, end - time.monotonic()))
                if time.monotonic() >= end:
                    raise TimeoutError("participants")
                raw, (peer, _) = listener.accept()
                if peer not in allowed or peer in conns:
                    raw.close()
                    continue
                raw.settimeout(8)
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s = ctx.wrap_socket(raw, server_side=True)
                if not hmac.compare_digest(read(s, 32), secret):
                    s.close()
                    raise PermissionError("session")
                s.settimeout(180)
                conns[peer] = s
            return [conns[peer] for peer in allowed]
        except BaseException:
            for s in conns.values():
                s.close()
            raise


def connect(host, port, folder):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=str(folder / "session.pem"))
    raw = socket.create_connection((host, port), timeout=10)
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s = ctx.wrap_socket(raw, server_hostname=host)
    s.sendall(bytes.fromhex((folder / "auth").read_text()))
    s.settimeout(1200)
    return s


def cache_valid(path, size, digest):
    if path is None:
        return False
    if path.is_symlink():
        raise ValueError("unexpected link in private cache")
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


class Worker:
    def __init__(self, m, limit, cache=None):
        self.m = m
        self.limit = limit
        self.cache = cache
        self.cores = topology()
        self.clear()

    def clear(self):
        for g in getattr(self, "graphs", {}).values():
            g.close()
        for _, w in getattr(self, "chunks", {}).values():
            w.close()
        self.chunks = {}
        self.graphs = {}
        self.used = 0

    def projection(self, idx, w, kind, lo, hi, base):
        return Projection(w, kind, lo, hi, base=base)

    def register(self, s, desc):
        key, kind, model, lo, hi, types, digest = desc
        if not 0 <= lo < hi <= spans(kind, model) or key in self.chunks or len(self.chunks) >= 512:
            raise ValueError("chunk bounds")
        parts = layout(kind, lo, hi)
        if len(parts) != len(types) or len(bytes.fromhex(digest)) != 32:
            raise ValueError("metadata")
        size = 0
        for (name, n, r, _, _), ty in zip(parts, types):
            if ty not in ((0,) if name.endswith(".bias") else (10, 12, 13, 14, 16)) or (
                ty and n % 256
            ):
                raise ValueError("invalid tensor type")
            size += self.m.row(ty, n) * r
        if size + self.used + 2**21 > self.limit:
            raise MemoryError("worker memory budget")
        path = self.cache / bytes.fromhex(digest).hex() if self.cache else None
        hit = cache_valid(path, size, digest)
        send(s, b"R", b"H" if hit else b"M")
        w = Weights(self.m, size)
        self.used += size + 2**21
        h = hashlib.sha256()
        with path.open("rb" if hit else "wb") if path else nullcontext() as f:
            for (name, n, r, _, _), ty in zip(parts, types):
                item = w.put(name if kind == "out" else "blk.0." + name, ty, n, r)
                data = view(self.m.ptr(item.data), item.size(self.m))
                if hit:
                    if f.readinto(data) != len(data):
                        raise EOFError("cache")
                else:
                    readbuf(s, data)
                    if f:
                        f.write(data)
                h.update(data)
        if h.hexdigest() != digest:
            raise ValueError("weight digest")
        self.chunks[key] = ((kind, lo, hi), w)
        return size

    def handle(self, s):
        try:
            while True:
                op, b = recv(s)
                if op == b"X":
                    idx, mode, pos = EXEC.unpack_from(b)
                    if hasattr(self, "thermal"):
                        self.thermal.check()
                    g = self.graphs[idx]
                    if len(b) != EXEC.size + LENGTH[mode]:
                        raise ValueError("input")
                    t = clock()
                    result = g(decode(self.m, mode, b[EXEC.size :]), pos)
                    elapsed = ms(t)
                    if g.kind != "out":
                        result = encode(self.m, mode, result)
                    send(s, op, struct.pack("!f", elapsed) + result)
                    continue
                if op == b"E":
                    send(s, op, b)
                    continue
                args = json.loads(b)
                out = True
                if op == b"Q":
                    break
                elif op == b"R":
                    out = self.register(s, args)
                elif op == b"H":
                    out = self.cores
                elif op == b"Z" and hasattr(self, "thermal"):
                    out = [self.thermal.temp(), self.thermal.zone()]
                elif op == b"P":
                    ids, t = args
                    if not set(ids) <= {i for core in self.cores for i in core}:
                        raise ValueError("cores")
                    pin(self.m, ids, t)
                elif op == b"G":
                    idx, key, lo, hi = args
                    (kind, l, r), w = self.chunks[key]
                    if not l <= lo < hi <= r or idx in self.graphs or len(self.graphs) >= 256:
                        raise ValueError("partition")
                    self.graphs[idx] = self.projection(idx, w, kind, lo, hi, l)
                elif op == b"C":
                    self.clear()
                elif op == b"B":
                    idx, n = args
                    if not 1 <= n <= 32:
                        raise ValueError("iterations")
                    x = read(s, D * 4)
                    g = self.graphs[idx]
                    g(x)
                    times = []
                    for _ in range(n):
                        t = clock()
                        y = g(x)
                        times.append(ms(t))
                    out = [times, y.hex()]
                else:
                    raise ValueError("unknown operation")
                send(s, op, json.dumps(out).encode())
        finally:
            self.clear()


class Peer:
    def __init__(self, s, m):
        self.s = s
        self.m = m
        self.cores = rpc(s, b"H", [])
        self.bytes = 0
        self.hits = 0

    def upload(self, key, weights, kind, model, lo, hi, layer=0):
        types = []
        data = []
        m = self.m
        for w, n, r, row, off in weights.chunk(kind, lo, hi, layer):
            types.append(w.kind)
            width = m.row(w.kind, n)
            addr = m.ptr(w.data) + off
            if width == row or r == 1:
                data.append(view(addr, r * width))
            else:
                data.append(b"".join(c.string_at(addr + j * row, width) for j in range(r)))
        h = hashlib.sha256()
        for b in data:
            h.update(b)
        send(self.s, b"R", json.dumps([key, kind, model, lo, hi, types, h.hexdigest()]).encode())
        status = recv(self.s, b"R")[1]
        if status == b"M":
            for b in data:
                self.s.sendall(b)
            self.bytes += sum(map(len, data))
        elif status == b"H":
            self.hits += 1
        else:
            raise ValueError("transfer")
        size = json.loads(recv(self.s, b"R")[1])
        if size != sum(map(len, data)):
            raise ValueError("transfer length")

    def plan(self, idx, key, lo, hi):
        rpc(self.s, b"G", [idx, key, lo, hi])

    def pin(self, ids, n):
        rpc(self.s, b"P", [ids, n])

    def bench(self, idx, n, x):
        send(self.s, b"B", json.dumps([idx, n]).encode())
        self.s.sendall(x)
        ts, y = json.loads(recv(self.s, b"B")[1])
        return ts, bytes.fromhex(y)

    def start(self, idx, b, pos=0, mode=0):
        send(self.s, b"X", EXEC.pack(idx, mode, pos) + b)

    def finish(self, mode=0, out=False):
        a = recv(self.s, b"X")[1]
        if len(a) != 4 + (8 if out else LENGTH[mode]):
            raise ValueError("result")
        return (a[4:] if out else decode(self.m, mode, a[4:])), struct.unpack_from("!f", a)[0]

    def clear(self):
        rpc(self.s, b"C", [])

    def close(self):
        try:
            send(self.s, b"Q", b"[]")
        finally:
            self.s.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("host")
    p.add_argument("--port", type=int, default=49327)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--mib", type=int, required=True)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    if a.cache:
        a.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    worker = Worker(Motor(a.motor, 2, "haswell"), a.mib << 20, a.cache)
    with connect(a.host, a.port, a.session) as s:
        print("TLS connected", flush=True)
        worker.handle(s)
    print("Completed", flush=True)
