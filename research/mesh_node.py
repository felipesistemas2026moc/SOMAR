"""Symmetric CPU nodes. Transport is a private SSH stream or pinned TLS.
Only transfer activations during generation. Local caches never contain prompts.
"""

import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from cache_decode import Pipes
from matrix import (
    CTX,
    D,
    Motor,
    Projection,
    clock,
    load,
    ms,
    reduce_parts,
    topology,
)
from matrix_decode import Engine, memory
from matrix_lab import Operation
from matrix_link import recv, send
from mesh_store import MODEL, SOURCE, output_cut
from mesh_thermal import temperatures
from mesh_tuning import ADAPTIVE, Plan, sensor, width
from native_step import NativeLoop, Transition, evaluate


def threads(m, count):
    width(m, count)
    m.somar_threads = count


def projection(w, i, start, stop, origin):
    if i == 0:
        return Projection(
            w, "out", output_cut(start), output_cut(stop), base=output_cut(origin), allow_end=True
        )
    return Projection(w, "ffn", start, stop, i - 1, base=origin)


def heat():
    return sensor()


def model(path, m, verified=False):
    if path.name == MODEL and not verified:
        if path.stat().st_size != SOURCE.bytes:
            raise ValueError("model mismatch")
        from pipeline_qwen import conferir

        conferir(path, SOURCE)
    return load(m, path, "32", verify=False, mapped="read" if os.name == "nt" else True)


TICK = struct.Struct("!fffIf")
KEY = struct.Struct("!H")
STEP = struct.Struct("!iIffIff")
VECTOR = D * 4
PACKETS = (4, 8, 16, 32)


def active_span(end):
    """Include every live key. Only trim masked cells beyond the causal prefix."""
    if not 1 <= end <= CTX:
        raise ValueError("context")
    return max(128, 1 << (end - 1).bit_length())


def run_ffn(weights, origin, layer, graph, data):
    if len(data) == VECTOR:
        return graph(data)
    n, tail = divmod(len(data), VECTOR)
    if n not in PACKETS or tail or not 0 <= layer < 64:
        raise ValueError("invalid FFN batch")
    # Reuse the immutable partition. Keep only one layer of batch scratch.
    grouped = Projection(weights, "ffn", graph.lo, graph.hi, layer, origin, batch=n)
    try:
        return grouped(data)
    finally:
        grouped.close()


class Assistant:
    def __init__(self, m, path, a, b, base, reserve=0, guard=True, verified=False, relay=None):
        self.cool = heat()
        self.m = m
        self.origin = base
        self.w = model(path, m, verified)
        self.graphs = {i: projection(self.w, i, a, b, base) for i in range(65)}
        if reserve:
            self.graphs.update(
                {i + 128: projection(self.w, i, a, b - reserve, base) for i in range(1, 65)}
            )
        self.guard = guard
        self.free = memory()
        self.relay = relay
        layout = {((i & 127) - 1, i >> 7): g for i, g in self.graphs.items() if i}
        self.plan = Plan(
            self.w,
            layout,
            base,
            Path(m.cpu._name).parent if os.name == "nt" else Path(__file__).parent,
            getattr(m, "somar_threads", 4),
            self.cool.check,
            worker=True,
        )
        self.shift = 0
        self.switch(ADAPTIVE)

    def switch(self, adaptive):
        graphs = self.plan.switch(adaptive)
        for (layer, variant), graph in graphs.items():
            self.graphs[layer + 1 + 128 * variant + self.shift] = graph

    def zone(self):
        return self.cool.zone() if hasattr(self.cool, "zone") else -1.0

    def temp(self):
        if self.relay:
            return self.relay.temp
        return self.cool.temp() if self.cool else -1

    def run(self, s, step=False):
        temp = self.temp
        if not step:
            send(s, b"H", TICK.pack(temp(), 0, 0, self.free, self.zone()))
        while True:
            cmd, payload = recv(s)
            if cmd == b"I":
                send(s, b"I", json.dumps(self.plan.stats).encode())
                continue
            if cmd == b"U" and payload in (b"0", b"1"):
                self.switch(payload == b"1")
                send(s, b"U", b"")
                continue
            if step and cmd == b"N":
                (
                    token,
                    free,
                    self.server_temp,
                    self.linux_temp,
                    self.uses,
                    self.paused,
                    self.server_zone,
                ) = STEP.unpack(payload)
                if not -1 <= token < 152064:
                    raise ArithmeticError("remote token")
                return token, free
            if cmd == b"Q":
                return
            if cmd == b"C":
                if self.relay:
                    self.relay.check()
                send(s, b"C", TICK.pack(temp(), 0, 0, memory(), self.zone()))
                continue
            count, tail = divmod(len(payload) - KEY.size, VECTOR)
            if cmd != b"X" or tail or count not in (1, *PACKETS):
                raise ValueError("invalid graph request")
            idx = KEY.unpack_from(payload)[0]
            if not (idx <= 64 or 129 <= idx <= 192) or (not idx and count != 1):
                raise ValueError("graph index")
            if idx > 128 and idx not in self.graphs and not self.relay:
                idx -= 128
            if idx % 8 == 1:
                self.free = memory()
                if self.free < 550:
                    raise MemoryError("node memory")
            before = time.monotonic()
            if self.cool and self.guard and idx % 4 == 1 and temp() >= 71:
                self.cool.check()
            pause = time.monotonic() - before
            start = clock()
            if self.relay and idx > 128:
                self.relay.start(idx, payload[2:], 0, 0)
                local = run_ffn(self.w, self.origin, idx - 129, self.graphs[idx - 128], payload[2:])
                extra, _ = self.relay.finish(count=count)
                result = b"".join(
                    reduce_parts(self.m, "ffn", [local[j : j + VECTOR], extra[j : j + VECTOR]])
                    for j in range(0, len(local), VECTOR)
                )
            else:
                result = run_ffn(
                    self.w, self.origin, (idx & 127) - 1, self.graphs[idx], payload[2:]
                )
            send(
                s,
                b"X",
                TICK.pack(temp(), ms(start), pause if pause > 0.01 else 0, self.free, self.zone())
                + result,
            )


class Link:
    def __init__(self, s):
        self.s = s
        self.bytes = 0
        self.total = 0.0
        self.peak = -1
        self.responses = 0
        self.update(recv(s, b"H")[1])
        self.pool = self.pending = None

    def configure(self, adaptive):
        if self.pending is not None:
            raise RuntimeError("Operação em curso.")
        send(self.s, b"U", b"1" if adaptive else b"0")
        recv(self.s, b"U")
        self.async_mode(adaptive)

    def inspect(self):
        send(self.s, b"I", b"")
        return json.loads(recv(self.s, b"I")[1])

    def async_mode(self, active):
        if active and not self.pool:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SOMAR-Link")
        elif not active and self.pool:
            self.pool.shutdown(wait=True)
            self.pool = None

    def update(self, blob):
        self.temp, dt, pause, self.free, self.zone = TICK.unpack(blob)
        self.peak = max(self.peak, self.temp)
        self.total += pause
        return dt

    def check(self):
        send(self.s, b"C", b"")
        self.update(recv(self.s, b"C")[1])

    def start(self, idx, b, pos, mode):
        if self.pending is not None:
            raise RuntimeError("duplicate projection")
        if self.pool:
            self.pending = self.pool.submit(self.exchange, idx, b)
        else:
            send(self.s, b"X", KEY.pack(idx) + b)

    def exchange(self, idx, b):
        send(self.s, b"X", KEY.pack(idx) + b)
        return recv(self.s, b"X")[1]

    def finish(self, mode=0, out=False, count=1):
        future, self.pending = self.pending, None
        blob = future.result() if future else recv(self.s, b"X")[1]
        if len(blob) != TICK.size + (8 if out else VECTOR * count):
            raise ValueError("result")
        self.responses += 1
        return blob[TICK.size :], self.update(blob[: TICK.size])

    def close(self):
        self.clear()
        send(self.s, b"Q", b"")

    def clear(self):
        self.async_mode(False)


class Monitor:
    def __init__(self, peers, control=None):
        self.sensor = heat()
        self.peers = peers
        self.control = control
        self.last = 0.0
        self.remote_pause = 0.0

    @property
    def total(self):
        return (
            self.remote_pause
            + sum(p.total for p in self.peers)
            + (self.sensor.total if self.sensor else 0.0)
        )

    def temp(self):
        return self.sensor.temp() if self.sensor else -1.0

    def check(self):
        if self.control:
            self.control.check()
            if self.control.stop.is_set():
                raise InterruptedError()
        if time.monotonic() - self.last > 1:
            self.last = time.monotonic()
            if memory() < 570:
                raise MemoryError("Pouca memória no coordenador.")
        if self.sensor:
            self.sensor.check()


class Balance:
    """A full duplicate of the optional range must be ready on a Windows node."""

    def __init__(self):
        self.enabled = True
        self.shifts = self.used = self.skipped = 0
        self.last = 0.0

    def select(self, peer):
        now = time.monotonic()
        if not self.enabled and now - self.last >= 1:
            peer.check()
            self.last = now
        prev = self.enabled
        if peer.temp >= 67 or peer.temp < 0 or peer.free < 1100:
            self.enabled = False
        elif peer.temp <= 56 and peer.free >= 1400:
            self.enabled = True
        self.shifts += int(prev != self.enabled)
        self.used += int(self.enabled)
        self.skipped += int(not self.enabled)
        return int(self.enabled)


class Coordinator(Engine):
    def __init__(self, m, folder, weights, peers, span, origin, reserve=0, control=None):
        self.start, self.end = span
        self.origin = origin
        self.reserve = reserve
        if reserve and (
            len(peers) not in ((1, 2) if self.end == 108 else (2,))
            or not 0 < reserve < 108 - max(1, self.start)
        ):
            raise ValueError("backup range")
        if memory() < 1000 + (CTX * 3 // 4):
            raise MemoryError("Memória insuficiente no coordenador. Reduza o contexto.")
        self.balance = Balance()
        self.mode = "auto" if reserve else "pair"
        self.use_native = True
        self.group = "LWS" if reserve else "LW"
        cfg = SimpleNamespace(motor=folder, groups=[self.group], probe=False)
        super().__init__(m, peers, weights, "32", Monitor(peers, control), cfg)
        self.native = Transition(folder, self.norms, self.att[self.group])
        self.last_batch = {}
        self.short_att = []
        self.span = CTX
        self.folder = folder
        layout = {
            (i, j): op.g
            for i, row in enumerate(self.ffns)
            for j, op in enumerate(row[self.group])
            if not j or op.g is not row[self.group][0].g
        }
        self.plan = Plan(
            weights,
            layout,
            origin,
            folder,
            getattr(m, "somar_threads", 4),
            self.cool.check,
            worker=False,
        )
        self.apply_plan(ADAPTIVE)
        self.report = None
        self.kernel = "core"
        self.check_every = 4

    def apply_plan(self, adaptive):
        # Prefix trimming is a separate opt-in mode. Never enable it implicitly.
        self.trim = False
        self.release_views()
        graphs = self.plan.switch(adaptive)
        for i, row in enumerate(self.ffns):
            for j, op in enumerate(row[self.group]):
                op.g = graphs.get((i, j), graphs[i, 0])
        for peer in self.peers:
            peer.async_mode(adaptive)
        self.loop = NativeLoop(self)

    def release_views(self):
        if self.short_att:
            self.loop.layers[:] = self.native.layers
            for graph in self.short_att:
                graph.close()
            self.short_att.clear()
        self.span = CTX

    def select_span(self, end):
        span = active_span(end) if self.trim else CTX
        if self.short_att and end % 16 == 0 and memory() < 780:
            self.release_views()
            return
        if span == self.span:
            return
        self.release_views()
        # Keep a single active set of views, sharing the original K and V.
        if span == CTX or memory() < 850 + (span * 64 * 4608 >> 20):
            return
        try:
            for i, owner in enumerate(self.att[self.group]):
                self.short_att.append(
                    Projection(self.w, "att", 0, 4, i, span=span, shared_kv=owner.kv)
                )
            self.loop.layers[:] = Transition(self.folder, self.norms, self.short_att).layers
            self.span = span
        except MemoryError:
            self.release_views()

    def close(self):
        self.apply_plan(False)
        self.plan.close()
        super().close()

    def build(self, kind, layer, a):
        i = layer + 1 if kind == "ffn" else 0
        g = projection(self.w, i, self.start, self.end, self.origin)
        plans = [Operation(g, self.peers[:1], i)]
        if self.reserve and i:
            alt = (
                projection(self.w, i, self.start, self.end - self.reserve, self.origin)
                if self.end == 108
                else g
            )
            plans.append(Operation(alt, self.peers, i + 128))
        return {self.group: plans}

    def choose(self, i, ops):
        enabled = self.mode == "auto" and self.reserve and self.balance.select(self.peers[-1])
        return ops[self.group][int(bool(enabled))]

    def calibrate(self):
        """Choose a sustainable CPU width using measured projections, not CPU count."""
        from statistics import median

        from cache_lab import vector

        x = vector(310)
        count = sum(map(len, topology()))
        sizes = sorted({n for n in (2, 4, 6, 8, 9) if n <= count + 1})
        results = {n: [] for n in sizes}
        ref = None
        for order in (sizes, sizes[::-1]):
            for n in order:
                threads(self.m, n)
                graphs = [self.ffns[j][self.group][0].g for j in (0, 15, 32, 63)]
                graphs[0](x)
                for g in graphs:
                    self.cool.check()
                    t = clock()
                    y = g(x)
                    results[n].append(ms(t))
                    if g is graphs[0]:
                        if ref is not None and ref != y:
                            raise ArithmeticError("different FFN output")
                        ref = y
        medians = {n: round(median(v), 4) for n, v in results.items()}
        best = min(medians, key=medians.get)
        threads(self.m, best)
        return best, medians

    def one(self, group, tok, pos, emit=True):
        if self.report:
            self.report()
        if self.kernel in ("core", "asm"):
            self.select_span(pos + 1)
            return self.loop(tok, pos, emit, self.kernel == "asm")
        return evaluate(
            self, self.group, tok, pos, emit, self.native if self.use_native else None, self.choose
        )

    def prefill(self, group, tokens, pos, emit=True):
        """Run known prompt tokens layer by layer. Never speculate generated tokens."""
        n = len(tokens)
        if n not in PACKETS or not 0 <= pos <= CTX - n:
            raise ValueError("prefill shape")
        if self.trim:
            raise ValueError("Use separate trials for prompt batching and short attention.")
        if self.report:
            self.report()
        span = CTX
        start, cpu = clock(), time.process_time()
        attention = local = wait = remote = 0.0
        states = [self.rows(token) for token in tokens]
        for i, ops in enumerate(self.ffns):
            self.cool.check()
            phase = clock()
            an, fn = self.norms[i]
            att = Projection(
                self.w,
                "att",
                0,
                4,
                i,
                batch=n,
                span=span,
                shared_kv=self.att[self.group][i].kv,
            )
            try:
                y = att(b"".join(map(an, states)), pos)
            finally:
                att.close()
            states = [
                reduce_parts(self.m, "add", [x, y[j * VECTOR : (j + 1) * VECTOR]])
                for j, x in enumerate(states)
            ]
            op = self.choose(i, ops)
            data = b"".join(map(fn, states))
            attention += ms(phase)
            for peer in op.parts:
                peer.start(op.idx, data, 0, 0)
            phase = clock()
            parts = [run_ffn(self.w, self.origin, i, op.g, data)]
            local += ms(phase)
            phase = clock()
            longest = 0.0
            for peer in op.parts:
                result, device_ms = peer.finish(count=n)
                parts.append(result)
                longest = max(longest, device_ms)
            wait += ms(phase)
            remote += longest
            for j, x in enumerate(states):
                block = [p[j * VECTOR : (j + 1) * VECTOR] for p in parts]
                delta = reduce_parts(self.m, "ffn", block)
                states[j] = reduce_parts(self.m, "add", [x, delta])
        # Remote device time overlaps local FFN. It must not be added to wall time.
        self.last_batch = dict(
            tokens=n,
            span=span,
            elapsed_ms=ms(start),
            cpu_ms=1000 * (time.process_time() - cpu),
            attention_norm_ms=attention,
            local_ffn_ms=local,
            wait_ms=wait,
            remote_ffn_ms=remote,
            free_mib=memory(),
        )
        if not emit:
            return None, []
        import math

        value, _ = self.output[self.group][0](self.final(states[-1]))
        score, token = struct.unpack("<fi", value)
        if not math.isfinite(score) or not 0 <= token < 152064:
            raise ArithmeticError("logits")
        return token, []


def serve_steps(s, path, cut, reserve=0, ticket=None):
    """Host attention/KV on Server, retain chat text and prompt handling on the PC."""
    peer = Link(s)
    extra = []
    if ticket:
        from mesh_direct import dial

        extra.append(Link(dial(ticket)))
    m = Motor(Path.cwd(), 9, "haswell")
    threads(m, 9)
    weights = model(path, m, True)
    e = Coordinator(m, Path.cwd(), weights, [peer, *extra], (cut, 108), 0, reserve)
    if not ADAPTIVE:
        best, timings = e.calibrate()
        e.plan.stats.update(threads=best, ms=timings)
    plans = {
        "Server": dict(e.plan.stats, default_threads=e.plan.default, adaptive_threads=e.plan.chosen)
    }
    plans["Server"].update(
        logical=sum(map(len, topology())), cpu=os.environ.get("PROCESSOR_IDENTIFIER", "")
    )
    if extra:
        plans["Linux"] = extra[0].inspect()
    send(s, b"D", json.dumps([memory(), plans]).encode())
    partition = None
    while True:
        op, data = recv(s)
        if op == b"Q":
            break
        if op == b"I" and not data:
            send(s, b"I", json.dumps(dict(batch=e.last_batch, decode_span=e.span)).encode())
            continue
        if partition is not None and op in (b"U", b"P", b"K", b"W"):
            raise ValueError("Fixed split already active")
        if op == b"K" and not extra and not ADAPTIVE and cut == 32 and data == bytes([54]):
            from mesh_balance import Partition

            partition = Partition(e)
            partition.select([54] * 64)
            send(s, b"K", data)
            continue
        if op == b"W" and len(data) == 1 and not extra and not ADAPTIVE:
            n = data[0]
            if not 1 <= n <= 64 or n not in (e.plan.default, plans["Server"]["logical"]):
                raise ValueError("CPU width")
            threads(e.m, n)
            send(s, b"W", data)
            continue
        if op == b"Z" and not data:
            for linux in extra:
                linux.check()
            send(
                s,
                b"Z",
                struct.pack(
                    "!fff", e.cool.temp(), e.cool.sensor.zone(), extra[0].temp if extra else -1
                ),
            )
            continue
        if op == b"U" and len(data) in (2, 3) and all(v in (0, 1) for v in data):
            adaptive, trio = data[:2]
            if trio and not extra:
                raise ValueError("missing direct link")
            e.mode = "auto" if trio else "pair"
            e.apply_plan(bool(adaptive))
            if len(data) == 3:
                e.trim = bool(data[2])
            for linux in extra:
                linux.configure(bool(adaptive))
            send(s, b"U", b"")
            continue
        if op == b"P":
            count, tail = divmod(len(data) - 3, 4)
            if tail or count not in PACKETS:
                raise ValueError("prefill size")
            pos, emit, *ids = struct.unpack(f"!H?{count}I", data)
            out, _ = e.prefill(e.group, ids, pos, emit)
        elif op == b"N":
            token, pos, emit = struct.unpack("!IH?", data)
            if pos >= CTX or token >= 152064:
                raise ValueError("context")
            out, _ = e.one(e.group, token, pos, emit)
        else:
            raise ValueError("step")
        send(
            s,
            b"N",
            STEP.pack(
                -1 if out is None else out,
                memory(),
                e.cool.temp(),
                extra[0].temp if extra else -1,
                e.balance.used,
                e.cool.total,
                e.cool.sensor.zone() if hasattr(e.cool.sensor, "zone") else -1,
            ),
        )
    if partition is not None:
        partition.close()
    for linux in extra:
        linux.close()
        linux.s.close()
    e.close()
    weights.close()


class ServerCoordinator:
    def __init__(self, stream, helper, control):
        self.stream = stream
        self.helper = helper
        self.cool = Monitor([], control)
        send(stream, b"H", TICK.pack(helper.temp(), 0, 0, memory(), helper.zone()))
        self.free, self.plans = json.loads(recv(stream, b"D")[1])
        self.plans["i5"] = helper.plan.stats
        self.helper.server_zone = self.helper.server_temp = self.helper.linux_temp = -1
        self.helper.uses = self.helper.paused = 0
        self.report = None

    def configure(self, adaptive, trio, trim=None):
        self.helper.switch(adaptive)
        options = (adaptive, trio) if trim is None else (adaptive, trio, trim)
        send(self.stream, b"U", bytes(options))
        recv(self.stream, b"U")
        plan = self.plans["Server"]
        plan["threads"] = plan["adaptive_threads" if adaptive else "default_threads"]

    def set_width(self, n):
        plan = self.plans["Server"]
        if type(n) is not int or not 1 <= n <= 64 or n not in (
            plan["default_threads"], plan["logical"]
        ):
            raise ValueError("CPU width")
        send(self.stream, b"W", bytes([n]))
        if recv(self.stream, b"W")[1] != bytes([n]):
            raise ValueError("Unconfirmed width")
        plan["threads"] = n

    def inspect(self):
        send(self.stream, b"I", b"")
        return json.loads(recv(self.stream, b"I")[1])

    def heartbeat(self):
        send(self.stream, b"Z", b"")
        h = self.helper
        h.server_temp, h.server_zone, h.linux_temp = struct.unpack(
            "!fff", recv(self.stream, b"Z")[1]
        )
        if self.report:
            self.report(self.sensors())

    def sensors(self):
        data = temperatures("i5", self.helper.temp(), self.helper.zone())
        data.update(temperatures("Server", self.helper.server_temp, self.helper.server_zone))
        if "Linux" in self.plans:
            data["Linux"] = self.helper.linux_temp
        return data

    def one(self, group, tok, pos, emit=True):
        self.cool.check()
        send(self.stream, b"N", struct.pack("!IH?", tok, pos, emit))
        return self.collect(emit)

    def prefill(self, group, tokens, pos, emit=True):
        n = len(tokens)
        if n not in PACKETS or not 0 <= pos <= CTX - n:
            raise ValueError("prefill size")
        self.cool.check()
        send(self.stream, b"P", struct.pack(f"!H?{n}I", pos, emit, *tokens))
        return self.collect(emit)

    def collect(self, emit):
        token, self.free = self.helper.run(self.stream, step=True)
        self.cool.remote_pause = self.helper.paused
        if self.report:
            self.report(self.sensors())
        if emit and token < 0:
            raise ArithmeticError("invalid remote result")
        return (token if emit else None), []


def run_linux():
    _, folder, models, a, b, n, *params, mode = sys.argv
    a, b = int(a), int(b)
    path = Path(models) / MODEL
    m = Motor(folder, int(n), "haswell")
    threads(m, int(n))
    wire = Pipes(sys.stdin.buffer, sys.stdout.buffer)
    # No print/log on the binary channel.
    if mode in ("optional", "direct"):
        from mesh_store import compact_aux

        path = compact_aux(path, m, a, b)
        assistant = Assistant(m, path, a, b, a)
        assistant.graphs = {i + 128: g for i, g in assistant.graphs.items() if i}
        assistant.shift = 128
        if mode == "direct":
            from mesh_direct import serve

            return serve(*params, assistant)
    else:
        assistant = Assistant(m, path, a, b, 0)
    assistant.run(wire)


if __name__ == "__main__":
    run_linux()
