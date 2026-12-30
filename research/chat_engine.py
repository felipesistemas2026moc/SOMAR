"""Interactive Qwen 32B session. Trusted private hosts only, no stored prompts."""

import argparse
import ctypes as c
import ipaddress
import json
import mmap
import os
import queue
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from cache_cluster import ExperimentalWorker, OriginalGraph, common_prefix, cuts
from cache_decode import Packed, StaticOps
from cache_lab import Kernel, log
from matrix import CTX, Motor, Projection, Weights, load, pin, topology
from matrix_decode import Engine, memory
from matrix_lab import Cooling, Operation
from matrix_link import Peer, connect, rpc, send, tls_server
from matrix_speculate import available_windows, qwen
from mesh_thermal import WindowsHeat, temperatures

PORT = 49327
IDLE = 15 * 60


def profile(hosts, available):
    # Extra KV, V transpose and attention work for all 64 layers.
    available -= max(0, CTX - 256) * 13 // 16
    # Reserve OS memory and enough space for attention, KV and compact local tensors.
    if hosts == 2:
        if available < 7400:
            raise MemoryError(
                f"A dupla requer {7400 + max(0, CTX - 256) * 13 // 16} MiB disponíveis no Linux. Tente o trio."
            )
        return "LW", 0
    if hosts != 3 or available < 5800:
        raise MemoryError(
            f"O trio requer {5800 + max(0, CTX - 256) * 13 // 16} MiB disponíveis no Linux."
        )
    return "LWS", min(64, (available - 5800) // 34)


def swap_free():
    return int(Path("/proc/meminfo").read_text().split("SwapFree:")[1].split()[0]) // 1024


def check_pressure(control):
    control.check()
    if memory() < 1150 or swap_free() + 320 < control.initial_swap:
        raise MemoryError(
            "Pressão de memória no Linux. A sessão foi encerrada para preservar os demais serviços."
        )


def checked_model(a):
    import hashlib

    info = qwen.MODELOS["32"]
    path = a.models / "Qwen2.5-32B-Instruct-IQ2_XXS.gguf"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != info.bytes:
            raise ValueError("Tamanho de GGUF incorreto.")
        step = 8 << 20
        total = 0
        while data := stream.read(step):
            check_pressure(a.control)
            digest.update(data)
            # Drop only the pages just hashed in this one model.
            os.posix_fadvise(stream.fileno(), total, len(data), os.POSIX_FADV_DONTNEED)
            total += len(data)
            if total % (32 * step) == 0:
                log(status=f"Verificando o modelo no Linux · {total * 100 // info.bytes}%")
    if digest.hexdigest() != info.sha:
        raise ValueError("O GGUF não corresponde ao Qwen 32B do catálogo.")
    return path


def release_pages(w, fd, t, offset, length):
    page = mmap.PAGESIZE
    pos = w.m.ptr(t.data) - w.addr + offset
    lo = (pos + page - 1) // page * page
    hi = (pos + length) // page * page
    if 0 <= lo < hi <= len(w.map):
        w.map.madvise(mmap.MADV_DONTNEED, lo, hi - lo)
        os.posix_fadvise(fd, lo, hi - lo, os.POSIX_FADV_DONTNEED)


class ChatWorker(ExperimentalWorker):
    def projection(self, idx, w, kind, lo, hi, base):
        if kind == "out":
            return Projection(w, kind, lo, hi, base=base, allow_end=True)
        return super().projection(idx, w, kind, lo, hi, base)


def worker(a):
    budget = 5350 if a.server else 3190
    if available_windows() < budget + 900:
        raise MemoryError("RAM insuficiente no auxiliar Windows.")
    node = ChatWorker(
        Motor(a.motor, 2, "haswell"), budget, a.motor / "iq2.dll" if a.server else None
    )
    node.thermal = WindowsHeat()
    with connect(a.worker, a.port, a.session) as stream:
        node.handle(stream)


class LocalSlice(Weights):
    """Store only our contiguous down columns. Keep gate/up as GGUF views."""

    def __init__(self, w, layer, lo, hi):
        gate, up, down = w.chunk("ffn", lo, hi, layer)
        t, cols, rows, stride, offset = down
        width = w.m.row(t.kind, cols)
        super().__init__(w.m, rows * width)
        out = self.put("blk.0.ffn_down.weight", t.kind, cols, rows)
        src, dest = self.m.ptr(t.data) + offset, self.m.ptr(out.data)
        for j in range(rows):
            c.memmove(dest + j * width, src + j * stride, width)
        self.items["blk.0.ffn_gate.weight"] = gate[0]
        self.items["blk.0.ffn_up.weight"] = up[0]
        self.parts = (gate, up, (out, cols, rows, width, 0))
        self.region = (lo, hi)

    def chunk(self, kind, lo, hi, layer=0, base=0):
        if kind != "ffn" or self.region != (lo, hi) or layer or base:
            raise ValueError("unexpected slice")
        return iter(self.parts)


class ChatEngine(Engine):
    def build(self, kind, layer, a):
        check_pressure(a.control)
        lo, hi, n = cuts(kind, self.model, 0.38, 0.25)
        key = layer + 1 if kind == "ffn" else 0
        idx = key
        parts = list(self.peers)
        first = parts[0]
        first.upload(key, self.w, kind, self.model, 0, lo, layer)
        first.plan(key, key, 0, lo)
        if len(parts) == 2:
            second = parts[1]
            second.upload(key, self.w, kind, self.model, hi, n, layer)
            if kind == "ffn":
                idx += 128
                parts[0] = OriginalGraph(first, key)
            second.plan(idx, key, hi, n)
        else:
            hi = n
        if kind == "out":
            g = Projection(self.w, kind, lo, hi, allow_end=True)
        else:
            if memory() < 1150:
                raise MemoryError("Pouca RAM disponível no Linux. Sessão interrompida.")
            local = LocalSlice(self.w, layer, lo, hi)
            g = (
                Packed(a.kernel, local, lo, hi, 0)
                if layer < a.pack
                else Projection(local, kind, lo, hi)
            )
            g.local = local
            for w, n, r, _, offset in self.w.chunk(kind, lo, hi, layer):
                if layer < a.pack or n != 5120:
                    release_pages(self.w, a.fd, w, 0, w.size(self.m))
                else:
                    end = offset + r * self.m.row(w.kind, n)
                    release_pages(self.w, a.fd, w, 0, offset)
                    release_pages(self.w, a.fd, w, end, w.size(self.m) - end)
            if (layer + 1) % 4 == 0:
                log(status=f"Distribuindo pesos · camada {layer + 1} de 64", layer=layer + 1)
        return {a.groups[0]: StaticOps([Operation(g, parts, idx)])}

    def close(self):
        for group in self.ffns:
            for ops in group.values():
                for op in ops:
                    op.g.close()
                    op.g.local.close()
        super().close()


class Control:
    def __init__(self):
        self.commands = queue.Queue(maxsize=8)
        self.closed = threading.Event()
        self.stop = threading.Event()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            stream = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
            while line := stream.readline(32768):
                cmd = json.loads(line)
                if cmd.get("op") == "exit":
                    return
                if cmd.get("op") == "stop":
                    self.stop.set()
                else:
                    if cmd.get("op") == "ask":
                        self.stop.clear()
                    self.commands.put_nowait(cmd)
        finally:
            self.closed.set()

    def check(self):
        if self.closed.is_set():
            raise EOFError("Conexão encerrada.")

    def next(self, timeout=IDLE, pulse=None):
        deadline = time.monotonic() + timeout
        next_sample = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.check()
            try:
                return self.commands.get(timeout=0.4)
            except queue.Empty:
                if pulse and time.monotonic() >= next_sample:
                    pulse()
                    next_sample = time.monotonic() + 3
        raise TimeoutError("Tempo de espera esgotado. Reconecte para continuar.")


class Monitor(Cooling):
    def __init__(self, control, peers=()):
        self.peers = peers
        super().__init__(71, 56)
        self.control = control
        self.last = 0

    def check(self):
        self.control.check()
        if self.control.stop.is_set():
            raise InterruptedError()
        now = time.monotonic()
        if now - self.last > 2:
            check_pressure(self.control)
            self.last = now
            sensors = {"Linux": self.temp()}
            for label, peer in zip(("i5", "Server"), self.peers):
                sensors.update(temperatures(label, *rpc(peer.s, b"Z", [])))
            log(temp=sensors["Linux"], sensors=sensors)
        if self.temp() < self.limit:
            return
        start = time.monotonic()
        log(cooling=True, temp=self.temp())
        try:
            while self.temp() > self.resume:
                self.control.check()
                if self.control.stop.is_set():
                    raise InterruptedError()
                if time.monotonic() - start > 120:
                    raise TimeoutError("Tempo de resfriamento excedido.")
                time.sleep(0.25)
        finally:
            self.total += time.monotonic() - start
            log(cooling=False, temp=self.temp())


def plan(history, question, limit, ids):
    # Only the generated EOS and role delimiters below are parsed as special tokens.
    if (
        not isinstance(question, str)
        or not question.strip()
        or "<|" in question
        or len(question) > 4096
    ):
        raise ValueError("Digite uma pergunta sem marcadores especiais, de até 4.096 caracteres.")
    if type(limit) is not int or not 1 <= limit < CTX:
        raise ValueError("Limite de resposta inválido.")
    try:
        current = ids(question.strip())
    except ValueError as exc:
        raise ValueError(
            f"Encurte a pergunta. A conversa e a resposta devem caber em {CTX} tokens."
        ) from exc
    if len(current) >= CTX:
        raise ValueError(f"Encurte a pergunta para deixar espaço para a resposta nos {CTX} tokens.")
    if len(current) + limit > CTX:
        raise ValueError(
            f"Entrada com {len(current)} tokens. Reduza a pergunta ou reserve até {CTX - len(current)} tokens para responder."
        )
    start = len(history)
    while start and len(history[start - 1]) + len(current) + limit <= CTX:
        start -= 1
        current = history[start] + current
    return current, start


def prompt_blocks(start, end, grouped):
    """Only known IDs can share a forward pass. No padding or invented tokens."""
    while start < end:
        count = 1
        if grouped:
            count = next((n for n in (32, 16, 8, 4) if start + n <= end), 1)
        yield start, start + count
        start += count


class Dialog:
    def __init__(self, e, group, vocab, control):
        self.e, self.group, self.vocab, self.control = e, group, vocab, control
        self.reset()

    def reset(self):
        self.history = []
        self.previous = []

    def ask(self, question, limit):
        v = self.vocab
        inputs, dropped = plan(self.history, question, limit, v.ids)
        # The last prompt ID must run the output projection, even for an exact match.
        skip = min(len(inputs) - 1, common_prefix(self.previous, inputs))
        self.previous = []
        log(prompt=len(inputs), reuse=skip, dropped=dropped)
        start = time.monotonic()
        before = self.e.cool.total
        out = []
        try:
            grouped = getattr(self.e, "grouped", False) is True
            for pos, end in prompt_blocks(skip, len(inputs), grouped):
                if end - pos == 1:
                    token, _ = self.e.one(self.group, inputs[pos], pos, end == len(inputs))
                else:
                    token, _ = self.e.prefill(self.group, inputs[pos:end], pos, end == len(inputs))
                if (end - skip) % 4 == 0:
                    log(position=end)
            first = time.monotonic()
            log(first=round(first - start, 2))
            while len(out) < limit and not v.eos(v.vocab, token):
                out.append(token)
                if len(out) == limit:
                    break
                token, _ = self.e.one(self.group, token, len(inputs) + len(out) - 1)
            # Keep IDs local until the final event, including for capped replies.
            if self.control.stop.is_set():
                raise InterruptedError
            answer = v.texto(out).rstrip("\ufffd") if out else ""
        except InterruptedError:
            self.control.stop.clear()
            log(finish="interrompida", elapsed=round(time.monotonic() - start, 2))
            return
        # The final emitted ID has not been evaluated if we reached the output cap.
        self.previous = inputs + (out[:-1] if len(out) == limit else out)
        self.history = self.history[dropped:] + [
            inputs[sum(map(len, self.history[dropped:])) :] + out + [151645, 198]
        ]
        log(
            answer=answer,
            finish="limite" if len(out) == limit else "concluída",
            elapsed=round(time.monotonic() - start, 2),
            pauses=round(self.e.cool.total - before, 2),
            tokens=len(out),
        )


@contextmanager
def admission(a):
    # Only the explicitly selected private test profile may create temporary rules.
    if not a.temporary:
        yield
        return
    if a.hosts != 3 or not a.interface.isalnum():
        raise ValueError("Invalid network interface")
    addresses = [ipaddress.IPv4Address(ip) for ip in [a.listen, *a.peers]]
    expected = 2 if getattr(a, "one_peer", False) else 3
    if (
        len(addresses) != expected
        or len(set(addresses)) != expected
        or any(not ip.is_private or ip.is_loopback or ip.is_unspecified for ip in addresses)
    ):
        raise ValueError("Private addresses required")

    def ufw(*args):
        return subprocess.check_output(["sudo", "-n", "/usr/sbin/ufw", *args], timeout=15)

    before = ufw("status")
    if str(PORT).encode() in before or b"Status: active" not in before:
        raise RuntimeError(
            "Porta em uso ou firewall diferente do perfil de teste. Nenhuma regra alterada."
        )
    added = []
    try:
        for ip in a.peers:
            rule = [
                "allow",
                "in",
                "on",
                a.interface,
                "proto",
                "tcp",
                "from",
                ip,
                "to",
                a.listen,
                "port",
                str(PORT),
            ]
            ufw(*rule, "comment", "SOMAR-chat-" + secrets.token_hex(6))
            added.append(rule)
        yield
    finally:
        errors = []
        for rule in reversed(added):
            try:
                ufw("--force", "delete", *rule)
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(exc)
        if errors or ufw("status") != before:
            raise RuntimeError(
                "Verifique o firewall Linux. Não foi possível confirmar a restauração."
            )
        log(restored=True)


def prepare(a, control):
    subprocess.run(
        [
            "openssl",
            "req",
            "-new",
            "-newkey",
            "rsa:2048",
            "-x509",
            "-sha256",
            "-days",
            "1",
            "-nodes",
            "-keyout",
            "key.pem",
            "-out",
            "session.pem",
            "-subj",
            "/CN=SOMAR",
            "-addext",
            "subjectAltName=IP:" + str(ipaddress.ip_address(a.listen)),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )
    Path("auth").write_text(secrets.token_hex(32))
    log(certificate=Path("session.pem").read_text(), auth=Path("auth").read_text())
    if control.next(300).get("op") != "ready":
        raise ValueError("Auxiliares indisponíveis.")
    # On a terminal hangup or service stop, finish the bounded handshake and
    # restore any temporary rules before honoring the cancellation.
    previous = {}
    try:
        if a.temporary:
            for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, lambda *_: control.closed.set())
        with admission(a):
            control.check()
            log(connect=True)
            return tls_server(a.listen, PORT, a.peers, Path.cwd(), timeout=35)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def host(a):
    # Prevent concurrent sessions overcommitting memory. Linux abstract socket, no TCP.
    lock = socket.socket(socket.AF_UNIX)
    lock.bind("\0somar-qwen32-chat-" + str(os.getuid()))
    a.control = control = Control()
    control.initial_swap = swap_free()
    initial = memory()
    group, a.pack = profile(a.hosts, initial)
    a.groups = [group]
    a.probe = False
    a.verified = None
    log(profile=group, pack=a.pack, available=memory())
    sockets = prepare(a, control)
    try:
        control.check()
        m = Motor(a.motor, 4, "haswell")
        pin(m, [core[0] for core in topology()[:4]], 4)
        peers = [Peer(s, m) for s in sockets]
        for p, threads in zip(peers, [6, 9]):
            p.pin([i for core in p.cores for i in core][:threads], threads)
        log(status="Conferindo os 9,03 GB do Qwen 32B no Linux…")
        path = checked_model(a)
        control.check()
        group, a.pack = profile(a.hosts, min(memory(), initial))
        log(profile=group, pack=a.pack, available=memory())
        a.kernel = Kernel(m, Path("iq2.so")) if a.pack else None
        qwen.CTX = CTX
        vocab = qwen.Vocabulario(SimpleNamespace(motor=a.motor, modelo=path))
        weights = load(m, path, "32", verify=False, mapped=True)
        cool = Monitor(control, peers)
        with path.open("rb") as data:
            a.fd = data.fileno()
            e = ChatEngine(m, peers, weights, "32", cool, a)
        e.check_every = 4
        dialog = Dialog(e, group, vocab, control)
        log(ready=True, temp=cool.temp(), pack=a.pack)
        while True:
            cmd = control.next(pulse=cool.check)
            if cmd.get("op") == "reset":
                dialog.reset()
                log(reset=True)
            elif cmd.get("op") == "ask":
                try:
                    dialog.ask(cmd.get("text"), cmd.get("limit"))
                except ValueError as exc:
                    log(invalid=str(exc))
            else:
                raise ValueError("Comando desconhecido.")
    finally:
        for s in sockets:
            try:
                send(s, b"Q", b"[]")
            except OSError:
                pass
            s.close()
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--motor", type=Path, required=True)
    parser.add_argument("--worker")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--session", type=Path, default=Path("."))
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--listen")
    parser.add_argument("--peers", nargs="+")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--hosts", type=int, choices=[2, 3])
    parser.add_argument("--temporary", action="store_true")
    parser.add_argument("--interface", default="")
    opts = parser.parse_args()
    try:
        if opts.worker:
            worker(opts)
        else:
            host(opts)
    except EOFError:
        pass
    except (
        OSError,
        RuntimeError,
        ValueError,
        MemoryError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        log(error=str(exc) or type(exc).__name__)
        sys.exit(1)
