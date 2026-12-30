"""Alternative FFN partitions. Attention, residual and vocabulary stay with their owners."""

from statistics import median

from matrix import Projection, reduce_parts
from native_step import NativeLoop

BASE = 32
CEILING = 54
LAYERS = 64


def checked(cuts):
    if len(cuts) != LAYERS or any(
        type(c) is not int or not BASE <= c <= CEILING for c in cuts
    ):
        raise ValueError("Invalid FFN partition")
    return tuple(cuts)


def recommend(samples, margin=0.04):
    """Prefer a fixed partition unless the layer improves in repeated measurements."""
    medians = {}
    for cut, rows in samples.items():
        checked([cut] * LAYERS)
        if len(rows) < 3 or any(len(row) != LAYERS for row in rows):
            raise ValueError("Incomplete FFN measurements")
        medians[cut] = [median(times) for times in zip(*rows)]
    fixed = min(medians, key=lambda cut: sum(medians[cut]))
    cuts = []
    for i, ref in enumerate(medians[fixed]):
        winner = min(medians, key=lambda cut: medians[cut][i])
        cuts.append(winner if medians[winner][i] < ref * (1 - margin) else fixed)
    return fixed, checked(cuts)


class Joined:
    """Keep the original 32-block map. Read only the surplus weights from a second map."""

    def __init__(self, base, w, layer, cut):
        self.m = w.m
        self.base = base
        self.extra = Projection(w, "ffn", BASE, cut, layer, BASE)

    def __call__(self, x):
        a = self.base(x)
        b = self.extra(x)
        return reduce_parts(self.m, "ffn", [a, b])

    def close(self):
        self.extra.close()


class Partition:
    """Switch both ends at an idle token boundary. Only for the original two-PC plan."""

    def __init__(self, node, supplement=None):
        self.node = node
        self.supplement = supplement
        if (
            node.plan.fast
            or getattr(node, "reserve", 0)
            or getattr(node, "relay", None)
        ):
            raise ValueError("Use unexpanded weights without a reserve")
        self.base = [node.plan.base[i, 0] for i in range(LAYERS)]
        bounds = (0, BASE) if supplement is not None else (BASE, 108)
        if any((g.lo, g.hi) != bounds for g in self.base):
            raise ValueError("Unexpected base partition")
        self.active = {}

    def select(self, cuts):
        cuts = checked(cuts)
        new = {}
        try:
            for i, cut in enumerate(cuts):
                if cut > BASE:
                    new[i] = (
                        Joined(self.base[i], self.supplement, i, cut)
                        if self.supplement is not None
                        else Projection(self.node.w, "ffn", cut, 108, i)
                    )
        except BaseException:
            for g in new.values():
                g.close()
            raise
        for i, g in enumerate(self.base):
            if self.supplement is not None:
                self.node.graphs[i + 1] = new.get(i, g)
            else:
                self.node.ffns[i][self.node.group][0].g = new.get(i, g)
        if self.supplement is None:
            self.node.loop = NativeLoop(self.node)
            if self.node.short_att:
                from native_step import Transition

                self.node.loop.layers[:] = Transition(
                    self.node.folder, self.node.norms, self.node.short_att
                ).layers
        old, self.active = self.active, new
        for g in old.values():
            g.close()

    def close(self):
        self.select([BASE] * LAYERS)


# Only performance samples from a fixed public probe are persisted, never chat content.
def decision(default, candidate, rounds):
    """ABBA. Require a 3% advantage in both orders, with identical greedy outputs."""
    import math

    if len(rounds) != 4 or any(
        type(v) not in (int, float) or not 0 < v < 120000 or not math.isfinite(v)
        for v in rounds
    ):
        raise ValueError("Invalid timings")
    a, b, c, d = rounds
    return candidate if b < 0.97 * a and c < 0.97 * d else default


def recall(path, key, now, default, candidate):
    import json

    try:
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["key"] == key and 0 <= now - item["sampled"] < 7 * 86400:
            return decision(default, candidate, item["ms"])
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
    return None


def tune(engine, vocab, folder, context, emit):
    """Compare end-to-end token steps, including attention, FFN and network."""
    import json
    import os
    import tempfile
    from pathlib import Path
    import time

    from mesh_store import SOURCE

    plan = engine.plans["Server"]
    default = plan["default_threads"]
    candidate = plan["logical"]
    if not 1 <= candidate <= 64 or candidate == default:
        return default
    key = [
        SOURCE.sha,
        1,
        context,
        default,
        candidate,
        plan["cpu"],
        os.environ.get("PROCESSOR_IDENTIFIER", ""),
        BASE,
    ]
    path = folder / f"duo-v1-{context}.json"
    now = time.time()
    best = recall(path, key, now, default, candidate)
    if best is not None:
        emit(status=f"Calibração reutilizada · {best} threads no servidor.")
        return best
    emit(status="Medindo passos completos do Qwen nos dois PCs…")
    ids = vocab.ids("Teste")[:3]
    if len(ids) != 3:
        return default

    def probe(n):
        engine.set_width(n)
        t = time.monotonic()
        tokens = [engine.one("LW", tok, i, True)[0] for i, tok in enumerate(ids)]
        return tokens, round((time.monotonic() - t) * 1000, 3)

    reference, _ = probe(default)
    times = []
    for n in (default, candidate, candidate, default):
        value, dt = probe(n)
        if reference != value:
            emit(status="A calibração divergiu. Mantendo a largura original.")
            return default
        times.append(dt)
    best = decision(default, candidate, times)
    emit(calibration={"threads": best, "ms": times})
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            f = Path(temp) / path.name
            f.write_text(
                json.dumps({"key": key, "sampled": now, "ms": times}), encoding="utf-8"
            )
            f.replace(path)
    except OSError:
        emit(status="Calibração válida apenas para esta sessão.")
    return best


SUPPLEMENT_SHA = "08888735e1eb3337ee3f2643ebad0b088d33d14c053de63dd77f1dd1901488d7"
SUPPLEMENT_BYTES = 1558576480


def supplemental(stream, cache, free, emit, check):
    """Load just the additional 22 FFN blocks. Preserve the regular profile on small PCs."""
    import hashlib
    import shutil

    from matrix_link import send
    from mesh_store import MIB, key, store

    if free < 4550:
        emit(status="Pouca RAM para os 54 blocos. Mantendo 32 no i5.")
        return None
    path = cache / key(BASE, CEILING, False)
    if path.is_file():
        emit(status="Conferindo os 22 blocos adicionais do i5…")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(4 * MIB):
                check()
                digest.update(chunk)
        if (
            path.stat().st_size != SUPPLEMENT_BYTES
            or digest.hexdigest() != SUPPLEMENT_SHA
        ):
            raise ValueError("O complemento do Qwen está inconsistente.")
        return path
    if shutil.disk_usage(cache).free < SUPPLEMENT_BYTES + 1600 * MIB:
        emit(status="Pouco espaço para o complemento. Mantendo 32 blocos no i5.")
        return None

    def progress(done, total):
        check()
        emit(
            status=f"Recebendo 22 blocos adicionais do Server · {100 * done // total}%"
        )

    check()
    send(stream, b"E", b"")
    with stream.makefile("rb") as reader:
        store(path, reader, progress, expected=(SUPPLEMENT_BYTES, SUPPLEMENT_SHA))
    return path


def activate(engine, path, emit):
    """Commit the same cut at both ends before the first user prompt."""
    from matrix_link import recv, send
    from mesh_node import memory, model

    if path is None or memory() < 2260:
        emit(status="Equilíbrio · 32 blocos no i5 e 76 no Server.")
        return BASE
    w = model(path, engine.helper.m, True)
    try:
        part = Partition(engine.helper, w)
        part.select([CEILING] * LAYERS)
        send(engine.stream, b"K", bytes([CEILING]))
        if recv(engine.stream, b"K")[1] != bytes([CEILING]):
            raise ValueError("Divergência na divisão das matrizes.")
    except BaseException:
        w.close()
        raise
    engine.partition = part
    emit(status="Equilíbrio · 54 blocos por PC.")
    return CEILING
