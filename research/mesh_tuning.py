"""Per-process Qwen 32B tuning. Keep every graph owner alive until disconnect."""

import os
from pathlib import Path
from statistics import median

from cache_decode import Packed
from cache_lab import Kernel, vector
from matrix import CTX, clock, ms, pin, topology
from matrix_decode import memory
from matrix_lab import Cooling
from mesh_thermal import WindowsHeat

MIB = 1 << 20
CORES = topology()
ADAPTIVE = os.environ.get("SOMAR_ADAPTIVE", "0") == "1"


def width(m, n, cores=None):
    cores = cores or CORES
    ids = [c[0] for c in cores] + [x for c in cores for x in c[1:]]
    pin(m, ids[:n], n)


def headroom():
    available = memory()
    if os.name != "nt":
        try:
            group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
                "::"
            )[-1].lstrip("/")
            ceiling = (group / "memory.max").read_text().strip()
            if ceiling != "max":
                used = int((group / "memory.current").read_text())
                available = min(available, (int(ceiling) - used) // MIB)
        except (OSError, ValueError):
            pass
    return available


def budget(context, available, worker):
    # Keep capacity for late page faults, scratch buffers and the OS.
    if context not in (256, 1024, 2048):
        raise ValueError("context")
    floor = 320 if worker and os.name != "nt" else 1800 + (0 if worker else context // 2)
    return max(0, min(640 if worker and os.name != "nt" else 2304, available - floor))


class Plan:
    """Graphs keyed by (layer, variant). Baseline remains available to A/B trials."""

    def __init__(self, w, graphs, origin, folder, default, guard, worker=True):
        self.base, self.fast, self.default = graphs, {}, default
        self.cores = CORES
        self.m = w.m
        self.chosen = default
        self.stats = dict(threads=default, packed=0, extraMiB=0, warm=0)
        if not ADAPTIVE:
            return
        start = clock()
        order = sorted(graphs)
        primary = [graphs[i] for i in order if i[1] == 0]
        probe = vector(311)
        count = sum(map(len, self.cores))
        sizes = sorted({x for x in (2, 4, 6, 8, 9, count, default) if x <= count + 1})
        trials = {n: [] for n in sizes}
        expected = {}
        for seq in (sizes, sizes[::-1]):
            for n in seq:
                width(self.m, n, self.cores)
                for i in (0, 0, 15, 32, 63):
                    guard()
                    t = clock()
                    y = primary[i](probe)
                    dt = ms(t)
                    if expected.setdefault(i, y) != y:
                        raise ArithmeticError("FFN inconsistente ao mudar threads.")
                    trials[n].append(dt)
        med = {k: round(median(v), 4) for k, v in trials.items()}
        self.chosen = min(med, key=med.get)
        width(self.m, self.chosen, self.cores)
        self.stats.update(threads=self.chosen, ms=med)
        # Warm FFN weights once per connection, never for each question.
        for g in primary:
            guard()
            if headroom() < (360 if worker and os.name != "nt" else 1250):
                break
            g(probe)
            self.stats["warm"] += 1
        self.stats["warmMs"] = round(ms(start), 1)
        room = budget(CTX, headroom(), worker)
        if room < 32:
            self.stats["reason"] = "RAM"
            return
        try:
            k = Kernel(w.m, Path(folder) / ("iq2.dll" if os.name == "nt" else "iq2.so"))
        except (OSError, ValueError, AttributeError):
            self.stats["reason"] = "IQ2 indisponível"
            return
        # Interleave the two spans so a reserve cannot double the RAM budget.
        used, enabled = 0, {}
        for key in order:
            guard()
            i, variant = key
            g = graphs[key]
            size = (g.hi - g.lo) * 256 * 20 * 138 * 2
            if used + size > room * MIB or budget(CTX, headroom(), worker) * MIB < size:
                break
            if enabled.get(variant) is False:
                continue
            if any(w.items[f"blk.{i}.ffn_{part}.weight"].kind != 16 for part in ("gate", "up")):
                continue
            try:
                alt = Packed(k, w, g.lo, g.hi, i, origin)
            except MemoryError:
                break
            if variant not in enabled:
                times = [[], []]
                for a, b in ((0, 1), (1, 0), (0, 1), (1, 0)):
                    for j in (a, b):
                        t = clock()
                        (g, alt)[j](probe)
                        times[j].append(ms(t))
                ratio = median(times[1]) / max(1e-6, median(times[0]))
                self.stats[f"ratio{variant}"] = round(ratio, 4)
                enabled[variant] = ratio < 0.99
            if not enabled[variant] or alt(probe) != g(probe):
                if enabled[variant]:
                    self.stats["mismatch"] = self.stats.get("mismatch", 0) + 1
                alt.close()
                continue
            used += size
            self.fast[key] = alt
        self.stats.update(
            packed=len(self.fast), extraMiB=round(used / MIB, 1), setupMs=round(ms(start), 1)
        )

    def switch(self, adaptive):
        width(self.m, self.chosen if adaptive else self.default, self.cores)
        return {**self.base, **self.fast} if adaptive else self.base

    def close(self):
        for graph in self.fast.values():
            graph.close()
        self.fast.clear()


_sensor = None


def sensor():
    global _sensor
    if _sensor is None:
        _sensor = WindowsHeat() if os.name == "nt" else Cooling(71, 56)
    return _sensor
