"""Calibration and held-out single-vector tests, with native GGML CPU kernels."""

import argparse
import json
import math
import os
import random
import struct
import time
from pathlib import Path
from statistics import median

from matrix import (
    MODELOS,
    D,
    Motor,
    Projection,
    clock,
    layout,
    load,
    ms,
    pin,
    reduce_parts,
    spans,
    split,
    topology,
)
from matrix_link import Peer, encode, recv, send, tls_server

# isort: split
from laboratorio_ffn import gerar, rel


def log(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


class Cooling:
    def __init__(self, limit=76, resume=58):
        self.path = next(
            p / "temp1_input"
            for p in Path("/sys/class/hwmon").glob("hwmon*")
            if (p / "name").read_text().strip() == "k10temp"
        )
        self.limit, self.resume = limit, resume
        self.total = self.peak = 0.0

    def temp(self):
        t = int(self.path.read_text()) / 1000
        if not 0 < t < 110:
            raise RuntimeError("thermal sensor")
        self.peak = max(t, self.peak)
        return t

    def check(self):
        if self.temp() < self.limit:
            return
        t = clock()
        while self.temp() > self.resume:
            if ms(t) > 120000:
                raise TimeoutError("cooldown")
            time.sleep(0.25)
        self.total += ms(t) / 1000


def configure(m, peers, who, ids, t):
    if who:
        peers[who - 1].pin(ids, t)
    else:
        pin(m, ids, t)


def profiles(cores, individual):
    if individual:
        for core in cores:
            for i in core:
                yield [i], 1
    physical = [r[0] for r in cores]
    for i in range(2, len(physical) + 1):
        yield physical[:i], i
    logical = [i for core in cores for i in core]
    if len(logical) > len(physical):
        pair = [i for core in cores[:2] for i in core]
        yield pair, len(pair)
        yield logical, len(logical)
    yield logical, len(logical) + 1


def err(kind, y, ref):
    if kind == "out":
        a, b = (struct.unpack("<fi", q) for q in (y, ref))
        return 0.0 if a == b else 1.0
    e = rel(y, ref)
    if not math.isfinite(e):
        raise ArithmeticError("nonfinite output")
    return e


class Operation:
    def __init__(self, g, parts, idx):
        self.g, self.parts, self.idx = g, parts, idx

    def __call__(self, x, pos=0, mode=0, serial=False):
        t = clock()
        packet = encode(self.g.m, mode, x)
        for p in self.parts:
            p.start(self.idx, packet, pos, mode)
        push = ms(t)
        results = []
        times = []

        def collect():
            for p in self.parts:
                y, dt = p.finish(mode, self.g.kind == "out")
                results.append(y)
                times.append(dt)

        if serial:
            collect()
        a = clock()
        local = self.g(x, pos)
        here = ms(a)
        if not serial:
            collect()
        a = clock()
        value = reduce_parts(self.g.m, self.g.kind, [local] + results)
        reduce = ms(a)
        dt = ms(t)
        return value, [dt, here, *times, push, reduce, max(0.0, dt - push - reduce - here)]


def med(rows):
    return [round(median(col), 4) for col in zip(*rows)]


def chart(times):
    return {str(k): med(v) for k, v in times.items()}


def calibrate(cpu, peers, model, path, cool, trials, history, frozen=None):
    m = cpu
    kinds = ["ffn", "out", "att"]
    names = {("blk.0." if k != "out" else "") + q[0] for k in kinds for q in layout(k, 0, 1)}
    w = load(m, path, model, names, False)
    top = [topology()] + [p.cores for p in peers]
    x = gerar(D)
    configs = {}
    profiles_out = {}
    for kind in kinds:
        log(model=model, start=kind, temp=cool.temp())
        n = spans(kind, model)
        size = sum((m.row(t.kind, a) * b) for t, a, b, _, _ in w.chunk(kind, 0, n))
        for p in peers:
            p.upload(0, w, kind, model, 0, n)
            p.plan(0, 0, 0, n)
        base = Projection(w, kind, 0, n)
        cool.check()
        ref = base(x)
        rates = []
        for i, cores in enumerate(top):
            if frozen:
                configs[i] = frozen[kind]["cpu"][i]
                configure(m, peers, i, *configs[i])
                rates.append(1 / frozen[kind]["times"]["LWS"[i]][0])
                continue
            choices = []
            for ids, nt in profiles(cores, kind == "ffn"):
                if i == 0:
                    cool.check()
                configure(m, peers, i, ids, nt)
                if i:
                    times, y = peers[i - 1].bench(0, 3, x)
                else:
                    base(x)
                    times = []
                    for _ in range(3):
                        t = clock()
                        y = base(x)
                        times.append(ms(t))
                        cool.check()
                e = err(kind, y, ref)
                if e > 1e-4:
                    raise ArithmeticError((kind, i, e))
                choices.append([round(median(times), 4), ids, nt])
            best = min(choices)
            configure(m, peers, i, best[1], best[2])
            log(
                model=model,
                kind=kind,
                cpu=i,
                full=choices,
                selected=best,
                effective_gbs=round(size / best[0] / 1e6, 3),
            )
            rates.append(1 / best[0])
            configs[i] = best[1:]
        profiles_out[kind] = [configs[i] for i in range(3)]
        plans = {}
        graphs = {}

        def plan(label, inds, shares, *, kind=kind, n=n, plans=plans, graphs=graphs):
            cuts = frozen[kind]["cuts"][label] if frozen else split(n, shares)
            ident = len(plans) + 1
            assigned = []
            for i, (a, b) in zip(inds, cuts):
                if not i:
                    if (a, b) not in graphs:
                        graphs[a, b] = Projection(w, kind, a, b)
                    graph = graphs[a, b]
                else:
                    p = peers[i - 1]
                    p.plan(ident, 0, a, b)
                    assigned.append(p)
            plans[label] = (Operation(graph, assigned, ident), cuts)

        for label, ids in [("LW", [0, 1]), ("LS", [0, 2]), ("LWS", [0, 1, 2])]:
            plan(label, ids, [rates[i] for i in ids])
        plan("even", [0, 1, 2], [1, 1, 1])
        if kind == "ffn" and frozen and model == "32":
            plan("mix34_48", [0, 1, 2], [34, 48, 18])
        if kind == "ffn" and not frozen:
            plan("reserve", [0, 1, 2], [0.22, 0.39, 0.39])
            plan("static", [0, 1, 2], [0.5, 0.25, 0.25])
            for l, wshare in [(34, 48), (38, 44), (42, 37), (47, 36), (37, 39), (33, 39)]:
                plan(f"mix{l}_{wshare}", [0, 1, 2], [l, wshare, 100 - l - wshare])
        # Alternating controls. Local timings on peers exclude their transport.
        schedule = ["L", "W", "S"] + list(plans)
        if frozen:
            focus = (
                "even"
                if kind == "out"
                else ("mix34_48" if model == "32" and kind == "ffn" else "LWS")
            )
            schedule = ["L", "W", "S", "LW", focus]
        if kind != "out" and not frozen:
            schedule += ["half", "q8", "serial"]
        results = {k: [] for k in schedule}
        errors = {k: 0.0 for k in schedule}
        for j in range(trials + 1):
            rng = random.Random((15559 if frozen else 159) + j)
            sample = struct.pack(f"<{D}f", *(rng.uniform(-1, 1) for _ in range(D)))
            rng.shuffle(schedule)
            answers = {}
            for label in schedule:
                cool.check()
                if label == "L":
                    t = clock()
                    y = base(sample)
                    data = [ms(t)]
                elif label in ("W", "S"):
                    data, y = peers[int(label == "S")].bench(0, 1, sample)
                else:
                    op = plans.get(label, plans["LWS"])[0]
                    y, data = op(
                        sample, mode={"half": 1, "q8": 2}.get(label, 0), serial=label == "serial"
                    )
                if j:
                    results[label].append(data)
                answers[label] = y
            for label, y in answers.items():
                e = err(kind, y, answers["L"])
                errors[label] = max(errors[label], e)
                if label not in ("q8", "half") and e > 1e-4:
                    raise ArithmeticError((model, kind, label, e))
        log(
            model=model,
            kind=kind,
            summary=chart(results),
            error=errors,
            cuts={k: v[1] for k, v in plans.items()},
            times={k: [round(t[0], 4) for t in v] for k, v in results.items()},
            trials=trials,
            peak=cool.peak,
            pauses=cool.total,
        )
        history[model][kind] = {
            "cpu": profiles_out[kind],
            "times": chart(results),
            "cuts": {k: v[1] for k, v in plans.items()},
        }
        base.close()
        for g in graphs.values():
            g.close()
        for p in peers:
            p.clear()
        if kind == "out" and not frozen:
            for p in peers:
                p.upload(0, w, kind, model, 0, n)
                p.clear()
            log(model=model, cache_hits=[p.hits for p in peers], payload=[p.bytes for p in peers])
    w.close()


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--listen", required=True)
    p.add_argument("--workers", nargs=2, required=True)
    p.add_argument("--port", type=int, default=49327)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    p.add_argument("--verified", type=Path)
    p.add_argument("--labels", nargs="+", choices=["14", "32"], default=["32", "14"])
    return p


def path_for(a, model):
    from pipeline_qwen import conferir

    (path,) = a.models.glob(f"Qwen2.5-{model}B-Instruct-*.gguf")
    if a.verified:
        # The optional manifest is the local output of sha256sum run just before the session.
        dim = MODELOS[model]
        line = dim.sha + "  " + str(path)
        if (
            line not in a.verified.read_text().splitlines()
            or path.stat().st_size != dim.bytes
            or path.stat().st_mtime > a.verified.stat().st_mtime
        ):
            raise ValueError("model manifest")
    else:
        conferir(path, MODELOS[model])
    return path


def session(a, job):
    m = Motor(a.motor, 2, "haswell")
    cool = Cooling()
    log(waiting=True, temp=cool.temp())
    sockets = tls_server(a.listen, a.port, a.workers, a.session)
    try:
        peers = [Peer(s, m) for s in sockets]
        log(connected=[topology()] + [p.cores for p in peers])
        job(a, m, peers, cool)
        log(completed=True, pauses=cool.total, peak=cool.peak)
    finally:
        for s in sockets:
            try:
                send(s, b"Q", b"[]")
            except OSError:
                pass
            s.close()


def pilot(a, m, peers, cool):
    hist = {}
    for p in peers:
        rtt = []
        for size in (32, 5440, 10240, 20480):
            b = os.urandom(size)
            times = []
            for _ in range(32):
                t = clock()
                send(p.s, b"E", b)
                if recv(p.s, b"E")[1] != b:
                    raise ValueError("echo")
                times.append(ms(t))
            rtt.append(round(median(times), 4))
        log(echo=rtt)
    physical = topology()
    for label in a.labels:
        pin(m, [i for core in physical for i in core], 2)
        hist[label] = {}
        calibrate(
            m,
            peers,
            label,
            path_for(a, label),
            cool,
            a.trials,
            hist,
            json.loads(a.replay.read_text())[label] if a.replay else None,
        )
        a.history.write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    a = options().parse_args()
    if a.trials < 3:
        raise ValueError("trials")
    session(a, pilot)
