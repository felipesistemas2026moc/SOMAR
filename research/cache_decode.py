"""Two-host/solo cache controls. No listener. All remote streams run over authenticated SSH."""

import argparse
import ctypes as c
import re
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from cache_graph import custom
from cache_lab import Kernel, log
from matrix import (
    CTX,
    D,
    Motor,
    Projection,
    clock,
    load,
    ms,
    pin,
    spans,
    topology,
    view,
)
from matrix_decode import Engine, memory
from matrix_lab import Cooling, Operation, path_for
from matrix_link import Peer, Worker, send
from matrix_speculate import Stage, qwen


class Pipes:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def sendall(self, data):
        # Retain the large tensors as memoryviews and handle short writes.
        b = memoryview(data)
        while b:
            written = self.writer.write(b)
            if not written:
                raise EOFError("writer")
            b = b[written:]
        self.writer.flush()

    def recv_into(self, b, n):
        return self.reader.readinto(b[:n])


class Packed(Projection):
    def __init__(self, k, w, lo, hi, layer, base=0):
        self.blocks = []
        self.k = k
        if any(w.items[f"blk.{layer}.ffn_{key}.weight"].kind != 16 for key in ("gate", "up")):
            raise ValueError("IQ2_XXS required")
        super().__init__(w, "ffn", lo, hi, layer, base)

    def linear(self, w, x):
        if len(self.blocks) >= 2:
            return super().linear(w, x)
        rows = (self.hi - self.lo) * 256
        mem = view(self.m.ptr(w), 66 * rows * (D // 256))
        dst, _ = self.k.convert(mem, rows, D // 256, 3, False)
        self.blocks.append(dst)
        return custom(self, self.k, x, c.addressof(dst), rows, 3)


class Fixed(Engine):
    def build(self, kind, layer, a):
        n = spans(kind, self.model)
        cut = (round(n * 0.45) if kind == "out" else round(n * a.share)) if self.peers else 0
        if self.peers:
            p = self.peers[0]
            key = layer + 1 if kind == "ffn" else 0
            p.upload(key, self.w, kind, self.model, 0, cut, layer)
            p.plan(key, key, 0, cut)
        if kind == "ffn" and layer < a.pack:
            if memory() < 1550:
                raise MemoryError("insufficient headroom")
            g = Packed(a.kernel, self.w, cut, n, layer)
        else:
            g = Projection(self.w, kind, cut, n, layer)
        if not self.peers:
            return {"L": (g,)}
        return {"LW": StaticOps([Operation(g, self.peers, key)])}


class StaticOps(tuple):
    """Both temperatures use the same graph. Only one native allocation is owned."""

    def __getitem__(self, idx):
        if idx not in (0, 1):
            raise IndexError(idx)
        return tuple.__getitem__(self, 0)


def measure(a, m, weights, label, prompt, peers, cool):
    a.groups = ["LW" if peers else "L"]
    a.probe = False
    prefix = prompt[:-1]
    modes = ["solo" if not peers else "pair"]
    t = clock()
    e = Fixed(m, peers, weights, label, cool, a)
    e.check_every = 4
    if a.compare:
        if peers or a.pack:
            raise ValueError("comparison requires solo control")
        modes += ["linked", "batch"]
        qwen.CTX = CTX
        stage = Stage(m, weights, label, 0, e.dim.camadas, [1, a.width])
        # Same graph state can be reused for linked and batch by replaying
        # each prompt from position zero. Later positions are masked.
    log(
        ready=label,
        modes=modes,
        load_ms=ms(t),
        mem=memory(),
        pack=a.pack,
        temperature=cool.temp(),
        sent=[p.bytes for p in peers],
    )
    for mode in modes:
        batch = a.width if mode == "batch" else 1

        def step(pos, ids, emit, mode=mode):
            if mode in ("linked", "batch"):
                cool.check()
                out = stage.graphs[len(ids)].linhas(
                    [(0, pos + j) for j in range(len(ids))], ids, emit, False
                )
                return (out[-1] if emit else None), []
            return e.one(a.groups[0], ids[0], pos, emit)

        if mode == modes[0]:
            # Touch all tensors used for this placement once before measuring.
            step(0, [prompt[0]], True)
        cool.check()
        before = cool.total
        start = clock()
        pos = 0
        while pos < len(prefix):
            width = batch if len(prefix) - pos >= batch else 1
            step(pos, prefix[pos : pos + width], False)
            pos += width
        first, _ = step(pos, [prompt[-1]], True)
        tt = ms(start)
        active_tt = tt - 1000 * (cool.total - before)
        log(first=mode, token=first, ttft=tt, active_ms=active_tt, temp=cool.temp(), mem=memory())
        out = [first]
        samples = []
        for j in range(1, a.tokens):
            b = cool.total
            t = clock()
            v, row = step(pos + j, [out[-1]], True)
            elapsed = ms(t)
            out.append(v)
            samples.append([elapsed, elapsed - 1000 * (cool.total - b), *row])
            if j % 8 == 0:
                log(mode=mode, n=j + 1, temp=cool.temp(), pauses=cool.total)
        wall, active = map(sum, list(zip(*samples))[:2])
        log(
            finished=mode,
            model=label,
            ids=out,
            active_ttft=active_tt,
            ttft=tt,
            tps=1000 * len(samples) / active,
            with_pauses=1000 * len(samples) / wall,
            median_ms=median(r[1] for r in samples),
            ms=samples,
            peak=cool.peak,
            pack=a.pack,
        )
    if a.compare:
        stage.close()
    e.close()


def run(a):
    if a.ssh:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", a.ssh) or not all(
            p and p.startswith("/") for p in (a.remote_dir, a.remote_models, a.remote_motor)
        ):
            raise ValueError("SSH alias")
        if sys.platform == "win32":
            from matrix_speculate import available_windows

            if available_windows() < a.mib + 1100:
                raise MemoryError("insufficient Windows headroom")
        # The receiver accepts only typed tensors. Nothing received is executed.
        m = Motor(a.motor, a.threads, "haswell")
        pin(m, [r[0] for r in topology()][: a.threads], a.threads)
        flags = [
            "python3",
            "-B",
            "-u",
            "cache_decode.py",
            "--stream",
            "--motor",
            a.remote_motor,
            "--models",
            a.remote_models,
            "--threads",
            str(a.remote_threads),
            "--label",
            a.label,
            "--lib",
            "./iq2.so",
            "--tokens",
            str(a.tokens),
            "--pack",
            str(a.pack),
            "--share",
            str(a.share),
            "--prompt",
            a.prompt,
        ]
        if a.verified:
            flags += ["--verified", str(a.verified)]
        cmd = (
            "cd "
            + shlex.quote(a.remote_dir)
            + " && ulimit -c 0 && exec systemd-run --user --scope --quiet -p MemoryMax=10G -p MemorySwapMax=0 env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=2000 LD_LIBRARY_PATH="
            + shlex.quote(a.remote_motor)
            + " "
            + shlex.join(flags)
        )
        with subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=8",
                a.ssh,
                cmd,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        ) as child:
            try:
                Worker(m, a.mib << 20).handle(Pipes(child.stdout, child.stdin))
            finally:
                child.stdin.close()
            if child.wait() != 0:
                raise RuntimeError("remote failed")
        return
    peers = []
    if a.stream:
        stream = Pipes(sys.stdin.buffer, sys.stdout.buffer)
        sys.stdout = sys.stderr
    m = Motor(a.motor, a.threads, "haswell")
    cores = topology()
    if a.threads > len(cores):
        raise ValueError("use physical cores")
    pin(m, [r[0] for r in cores[: a.threads]], a.threads)
    cool = Cooling(71, 56)
    if a.stream:
        peers = [Peer(stream, m)]
    try:
        if memory() < 10752:
            raise MemoryError("initial headroom")
        a.kernel = Kernel(m, a.lib) if a.pack else None
        path = path_for(a, a.label)
        qwen.CTX = CTX
        vocab = qwen.Vocabulario(SimpleNamespace(motor=str(a.motor), modelo=str(path)))
        prompt = vocab.ids(a.prompt)
        if len(prompt) + a.tokens > CTX:
            raise ValueError("context")
        weights = load(m, path, a.label, verify=False, mapped=True)
        log(start=a.label, threads=a.threads, prompt=len(prompt), mem=memory(), peers=len(peers))
        measure(a, m, weights, a.label, prompt, peers, cool)
        weights.close()
        vocab.fechar()
        log(done=True, peak=cool.peak, pauses=cool.total)
    finally:
        for peer in peers:
            send(peer.s, b"Q", b"[]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--lib", type=Path)
    p.add_argument("--verified", type=Path)
    p.add_argument("--label", choices=["14", "32"], required=True)
    p.add_argument("--prompt", default="Por que chove?")
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pack", type=int, default=0)
    p.add_argument("--share", type=float, default=0.38)
    p.add_argument("--width", type=int, choices=[2, 4, 8], default=8)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--ssh")
    p.add_argument("--remote-dir")
    p.add_argument("--remote-motor")
    p.add_argument("--remote-models")
    p.add_argument("--remote-threads", type=int, default=4)
    p.add_argument("--mib", type=int, default=3350)
    a = p.parse_args()
    if (
        not 0.05 <= a.share <= 0.8
        or not 0 <= a.pack <= 64
        or not 1 <= a.threads <= 64
        or a.tokens < 2
        or a.mib <= 0
        or (a.ssh and (a.stream or a.compare))
        or (a.pack and a.label != "32")
    ):
        p.error("configuration")
    run(a)
