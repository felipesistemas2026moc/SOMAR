"""Paired, fixed-count decoding tests. Positions restart at 0 and overwrite KV."""

from types import SimpleNamespace

from cache_lab import log
from matrix import CTX, Motor, clock, ms
from matrix_speculate import qwen
from mesh_node import Coordinator, memory, model, threads


def bench(
    folder,
    path,
    peers,
    span,
    origin,
    n,
    variants,
    count=8,
    questions=("Por que chove?", "Por que neva?"),
    reserve=0,
    verified=False,
):
    t = clock()
    m = Motor(folder, n, "haswell")
    threads(m, n)
    w = model(path, m, verified)
    qwen.CTX = CTX
    v = qwen.Vocabulario(SimpleNamespace(motor=folder, modelo=path))
    e = Coordinator(m, folder, w, peers, span, origin, reserve)
    if "tuned" in variants:
        best, medians = e.calibrate()
        log(best=best, medians=medians)
    log(ready=ms(t), free=memory(), helper=[p.free for p in peers])
    for qi, text in enumerate(questions):
        expected = None
        for name in variants if qi % 2 == 0 else variants[::-1]:
            e.mode = "auto" if "auto" in name else "pair"
            e.use_native = name != "base"
            e.kernel = "core" if name in ("tuned", "core-auto") else name
            if "tuned" in variants:
                threads(m, best if name == "tuned" else n)
            inputs = v.ids(text)
            t = clock()
            pause = e.cool.total
            calls = [p.responses for p in peers]
            for pos, tok in enumerate(inputs):
                val, _ = e.one(e.group, tok, pos, pos == len(inputs) - 1)
                if pos % 4 == 3:
                    log(
                        prefix=pos + 1,
                        elapsed=ms(t),
                        free=memory(),
                        helper=[p.free for p in peers],
                        temp=[p.temp for p in peers],
                    )
            first = ms(t)
            a = e.cool.total
            ids = [val]
            samples = []
            for j in range(count - 1):
                if v.eos(v.vocab, ids[-1]):
                    break
                start = clock()
                val, row = e.one(e.group, ids[-1], len(inputs) + j)
                samples.append([ms(start), *row])
                ids.append(val)
            wall = sum(r[0] for r in samples) / 1000
            pauses = e.cool.total - a
            active = wall - pauses
            if expected is None:
                expected = ids
            log(
                result=name,
                prompt=text,
                inputs=len(inputs),
                ids=ids,
                identical=expected == ids,
                answer=v.texto(ids),
                first=round(first, 2),
                wall=round(wall, 4),
                pauses=round(pauses, 3),
                all_pauses=round(e.cool.total - pause, 3),
                rate=len(samples) / wall if wall else None,
                active=len(samples) / active if active else None,
                avg=[round(sum(r) / len(r), 4) for r in zip(*samples)],
                free=memory(),
                helper=[p.free for p in peers],
                peaks=[p.peak for p in peers],
                calls=[p.responses - x for p, x in zip(peers, calls)],
                shifts=e.balance.shifts,
            )
    e.close()
    v.fechar()
    w.close()


if __name__ == "__main__":
    import sys

    from mesh_launch import HOME, RESEARCH, acquire, remote
    from mesh_node import Link, Pipes

    cut = int(sys.argv[1])
    path = acquire(0, cut, True)
    p = remote(
        "mesh_node.py",
        [cut, 108, 4, "normal"],
        [RESEARCH / "native_step.py", RESEARCH / "mesh_node.py"],
    )
    try:
        link = Link(Pipes(p.stdout, p.stdin))
        try:
            bench(HOME, path, [link], (0, cut), 0, 6, sys.argv[2:] or ["base", "native"])
        finally:
            link.close()
    finally:
        p.stdin.close()
        p.stdout.close()
        try:
            p.wait(10)
        except TimeoutError:
            p.terminate()
