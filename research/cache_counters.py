"""Optional Linux perf counters for this process only. No system settings changed."""

import os
import random
import shutil
import subprocess
import time
from statistics import median

from cache_graph import Gate, Kernel, Motor, options, setup
from cache_lab import log, pin, topology, vector
from matrix_lab import Cooling

EVENTS = (
    "cycles",
    "instructions",
    "L1-dcache-loads",
    "L1-dcache-load-misses",
    "cache-references",
    "cache-misses",
)


def sample(g, x, cool, elevated):
    # Start the observer after native worker creation. Block if cooling occurs.
    g(x)
    cool.check()
    start = time.monotonic()
    cmd = [
        "perf",
        "stat",
        "-x,",
        "-e",
        ",".join(EVENTS),
        "-p",
        str(os.getpid()),
        "--timeout",
        "480",
    ]
    if elevated:
        cmd = ["sudo", "-n", shutil.which("perf"), *cmd[1:]]
    with subprocess.Popen(
        cmd, stderr=subprocess.PIPE, text=True, env={**os.environ, "LC_ALL": "C"}
    ) as p:
        count = 0
        while p.poll() is None:
            if time.monotonic() - start > 5:
                raise TimeoutError("perf")
            if cool.temp() >= 71:
                p.wait()
                cool.check()
                return None
            g(x)
            count += 1
        stderr = p.stderr.read()
        if p.returncode or not count:
            raise RuntimeError(stderr[:500])
    events = {}
    for line in stderr.splitlines():
        fields = line.strip().split(",")
        if len(fields) > 2 and fields[2] in EVENTS:
            events[fields[2]] = float(fields[0])
    if len(events) != len(EVENTS):
        raise RuntimeError("unsupported counters")
    return dict(
        calls=count,
        l1_percent=100 * events["L1-dcache-load-misses"] / events["L1-dcache-loads"],
        generic_miss_percent=100 * events["cache-misses"] / events["cache-references"],
        ipc=events["instructions"] / events["cycles"],
        **events,
    )


def run(a):
    cool = Cooling(71, 56)
    m = Motor(a.motor, 1, "haswell")
    k = Kernel(m, a.lib)
    w, t, extra, _storage = setup(a, m, k, "32")
    cores = topology()
    for nt in a.threads:
        if nt < 1 or nt > len(cores):
            raise ValueError("physical cores")
        pin(m, [i[0] for i in cores[:nt]], nt)
        graphs = {"ggml": Gate(m, k, t, 27648), "nibble": Gate(m, k, t, 27648, *extra["nibble"])}
        data = {name: [] for name in graphs}
        for j in range(a.trials):
            x = vector(9000 + j)
            if graphs["ggml"](x) != graphs["nibble"](x):
                raise ArithmeticError("output")
            for name in random.Random(235 + j).sample(list(graphs), 2):
                for _ in range(4):
                    v = sample(graphs[name], x, cool, a.sudo_perf)
                    if v:
                        break
                else:
                    raise TimeoutError("temperature")
                data[name].append(v)
        for key, vs in data.items():
            log(
                threads=nt,
                method=key,
                medians={metric: median(d[metric] for d in vs) for metric in vs[0]},
                observations=vs,
            )
        for g in graphs.values():
            g.close()
    w.close()


if __name__ == "__main__":
    p = options()
    p.add_argument(
        "--sudo-perf", action="store_true", help="only run the system perf executable with sudo -n"
    )
    a = p.parse_args()
    if (
        a.trials < 1
        or os.name != "posix"
        or (a.sudo_perf and shutil.which("perf") != "/usr/bin/perf")
    ):
        p.error("perf")
    run(a)
