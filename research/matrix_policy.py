"""Select placements from paired, held-out SOMAR Matrix timings.

The result is specific to the order of peers, model, topology, link and CPU
settings in the supplied profile. It applies to the measured operation only.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

PLACEMENTS = ("L", "LW", "LWS")


class LayerPolicy:
    """Fit on paired prefix costs. Freeze before measuring the generated suffix.

    Unlike the standalone tests, every candidate here includes the cost of
    getting its output back to the attention owner. The last slot is the head.
    """

    def __init__(self, layers, saved=None):
        self.samples = [{g: [] for g in PLACEMENTS} for _ in range(layers + 1)]
        self.plan = None
        if saved is not None:
            if (
                not isinstance(saved, list)
                or len(saved) != len(self.samples)
                or any(g not in PLACEMENTS for g in saved)
            ):
                raise ValueError("invalid saved placements")
            self.plan = saved[:]

    def route(self, control, layer):
        if control in PLACEMENTS:
            return control
        if control != "A":
            raise ValueError("unknown control")
        return self.plan[layer] if self.plan is not None else "LWS"

    def observe(self, control, layer, cost):
        if self.plan is None and control in PLACEMENTS:
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("invalid layer time")
            self.samples[layer][control].append(cost)

    def freeze(self, required=0.60):
        if self.plan is not None:
            return self.plan
        n = len(self.samples[0]["L"])
        if n < 4 or not 0 < required <= 1:
            raise ValueError("need warmup and at least three paired positions")
        plan = []
        for layer in self.samples:
            if any(len(v) != n for v in layer.values()):
                raise ValueError("unpaired layer samples")
            # Skip the first position, which includes initial memory faults.
            best = "L"
            for g in PLACEMENTS[1:]:
                xp, ref = layer[g][1:], layer[best][1:]
                if median(xp) < median(ref) and sum(x < y for x, y in zip(xp, ref)) >= required * (
                    n - 1
                ):
                    best = g
            plan.append(best)
        self.plan = plan
        return plan


def choose(times, errors, required=0.60, tolerance=1e-4):
    if not 0 < required <= 1 or not 0 <= tolerance <= 1:
        raise ValueError("threshold")
    if not set("LWS") <= times.keys():
        raise ValueError("all three controls are required")
    n = len(times["L"])
    if n < 3 or any(
        len(row) != n or any(not math.isfinite(t) or t <= 0 for t in row) for row in times.values()
    ):
        raise ValueError("paired positive samples only")
    valid = {k: median(v) for k, v in times.items() if 0 <= errors.get(k, math.inf) <= tolerance}
    if not set("LWS") <= valid.keys():
        raise ValueError("invalid reference")
    solo = min("LWS", key=valid.get)
    wins = {k: sum(t < u for t, u in zip(times[k], times[solo])) for k in valid if len(k) > 1}
    eligible = [k for k, w in wins.items() if w / n >= required]
    key = min([solo] + eligible, key=valid.get)
    return {
        "reference": solo,
        "choice": key,
        "reference_ms": valid[solo],
        "median_ms": valid[key],
        "n": n,
        "wins": wins,
    }


def learn(log, profile, required=0.60):
    out = {}
    for line in log:
        r = json.loads(line)
        if "times" not in r:
            continue
        model, kind = r["model"], r["kind"]
        p = profile[model][kind]
        for key in r["times"]:
            if len(key) > 1 and r["cuts"][key] != p["cuts"][key]:
                raise ValueError("profile differs from replay")
        d = choose(r["times"], r["error"], required)
        winner = d["choice"]
        d["cuts"] = p["cuts"].get(winner)
        d["cpu"] = p["cpu"]
        out.setdefault(model, {})[kind] = d
    if not out:
        raise ValueError("no paired observations")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("--required", type=float, default=0.60)
    a = p.parse_args()
    with a.samples.open() as log:
        print(json.dumps(learn(log, json.loads(a.profile.read_text()), a.required), indent=2))
