"""Fixed-cut TLS comparison, with optional exact IQ2 recoding on each Ryzen.
Launch only inside a private authenticated lab. No firewall management.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

from cache_decode import Packed, StaticOps
from cache_lab import Kernel, log
from matrix import CTX, Motor, Projection, clock, load, ms, pin, spans, topology
from matrix_decode import Engine, memory
from matrix_lab import Operation, path_for, session
from matrix_link import Worker, connect
from matrix_speculate import available_windows, qwen


def cuts(kind, label, w, s):
    n = spans(kind, label)
    left = round(n * (0.45 if kind == "out" else w))
    right = n - round(n * (0.25 if kind == "out" else s))
    if not 0 < left < right < n:
        raise ValueError("empty partition")
    return left, right, n


class ExperimentalWorker(Worker):
    """Only the opted-in last helper accepts additional packed graphs."""

    def __init__(self, m, mib, lib=None):
        self.kernel = Kernel(m, lib) if lib else None
        super().__init__(m, mib << 20)

    def projection(self, idx, w, kind, lo, hi, base):
        if idx < 128:
            return super().projection(idx, w, kind, lo, hi, base)
        size = 2 * (hi - lo) * 256 * 20 * 138 + (2 << 20)
        if not self.kernel or kind != "ffn" or self.used + size > self.limit:
            raise ValueError("packed worker")
        if available_windows() < 1536 + (size >> 20):
            raise MemoryError("worker headroom")
        self.used += size
        return Packed(self.kernel, w, lo, hi, 0, base)


class OriginalGraph:
    """The i5 keeps its original graph when the second worker changes."""

    def __init__(self, peer, key):
        self.peer, self.key = peer, key

    def start(self, idx, data, pos, mode):
        if idx != self.key + 128:
            raise ValueError("unexpected graph")
        self.peer.start(self.key, data, pos, mode)

    def finish(self, mode, out):
        return self.peer.finish(mode, out)


class Plans(Engine):
    def build(self, kind, layer, a):
        lo, hi, n = cuts(kind, self.model, a.share, a.server_share)
        idx = layer + 1 if kind == "ffn" else 0
        for p, left, right in zip(self.peers, [0, hi], [lo, n]):
            p.upload(idx, self.w, kind, self.model, left, right, layer)
            p.plan(idx, idx, left, right)
        ops = {}
        for group, end, count in [("LW", n, 1), ("LWS", hi, 2)]:
            g = Projection(self.w, kind, lo, end, layer)
            ops[group] = StaticOps([Operation(g, self.peers[:count], idx)])
        return ops

    def repack(self, a, local):
        lo, hi, n = cuts("ffn", self.model, a.share, a.server_share)
        kernel = Kernel(self.m, a.lib) if local else None
        for i, ops in enumerate(self.ffns):
            self.cool.check()
            op = ops["LWS"][0]
            if local:
                if memory() < 1750:
                    raise MemoryError("coordinator headroom")
                g = Packed(kernel, self.w, lo, hi, i)
                op.g.close()
                op.g = g
            else:
                # Original graph IDs stay valid for the output and controls.
                idx = 129 + i
                self.peers[1].plan(idx, i + 1, hi, n)
                op.parts = [OriginalGraph(self.peers[0], i + 1), self.peers[1]]
                op.idx = idx


def common_prefix(old, new):
    # The last prompt token must run to produce logits, even for identical prompts.
    n = 0
    for u, v in zip(old, new[:-1]):
        if u != v:
            break
        n += 1
    return n


def generate(e, group, ids, count, name, skip=0):
    if not 0 <= skip < len(ids) or len(ids) + count > CTX or count < 2:
        raise ValueError("context")
    e.cool.check()
    before = e.cool.total
    start = clock()
    for pos in range(skip, len(ids)):
        first, _ = e.one(group, ids[pos], pos, pos == len(ids) - 1)
        if (pos + 1 - skip) % 32 == 0:
            log(
                progress=name,
                position=pos + 1,
                elapsed_ms=ms(start),
                pauses=e.cool.total - before,
                temp=e.cool.temp(),
            )
    tt = ms(start)
    active_tt = tt - 1000 * (e.cool.total - before)
    out = [first]
    samples = []
    for j in range(count - 1):
        b = e.cool.total
        t = clock()
        v, row = e.one(group, out[-1], len(ids) + j)
        dt = ms(t)
        out.append(v)
        samples.append([dt, dt - 1000 * (e.cool.total - b), *row])
    wall, active = map(sum, list(zip(*samples))[:2])
    log(
        finished=name,
        model=e.model,
        ids=out,
        skipped=skip,
        prompt=len(ids),
        ttft=tt,
        active_ttft=active_tt,
        with_pauses=1000 * len(samples) / wall,
        tps=1000 * len(samples) / active,
        ms=samples,
        peak=e.cool.peak,
        mem=memory(),
    )
    return out


def job(a, m, peers, cool):
    if len(peers) != 2 or memory() < 10752:
        raise ValueError("expected two workers and Linux memory headroom")
    cool.limit, cool.resume = 71, 56
    pin(m, [v[0] for v in topology()][: a.threads], a.threads)
    for peer, t in zip(peers, [a.worker_threads, a.server_threads]):
        ids = (
            [v[0] for v in peer.cores]
            if t <= len(peer.cores)
            else [i for core in peer.cores for i in core]
        )
        peer.pin(ids[:t], t)
    a.groups = ["LW", "LWS"]
    a.probe = False
    path = path_for(a, a.label)
    w = load(m, path, a.label, verify=False, mapped=True)
    qwen.CTX = CTX
    vocab = qwen.Vocabulario(SimpleNamespace(motor=str(a.motor), modelo=str(path)))
    queries = [vocab.ids(text) for text in a.prompts]
    begin = clock()
    e = Plans(m, peers, w, a.label, cool, a)
    e.check_every = 4
    log(
        ready=a.label,
        load_ms=ms(begin),
        sent=[p.bytes for p in peers],
        cuts=cuts("ffn", a.label, a.share, a.server_share),
        mem=memory(),
        temperature=cool.temp(),
    )
    refs = []
    for group in a.groups:
        e.one(group, queries[0][0], 0)
    for j, prompt in enumerate([] if a.challenge else queries):
        outputs = {}
        for group in a.groups if j % 2 == 0 else reversed(a.groups):
            outputs[group] = generate(e, group, prompt, a.tokens, f"{group}-{j}")
        refs.append(outputs["LWS"])
        log(prompt_index=j, agreement=outputs["LW"] == refs[-1], pauses=cool.total)
    if a.challenge:
        from cache_challenge import assess
        from cache_challenge import prompt as task

        if a.pack:
            for local in (True, False):
                begin = clock()
                e.repack(a, local)
                log(packed="L" if local else "LS", prepare_ms=ms(begin), mem=memory())
            e.one("LWS", queries[0][0], 0)
        first, second = [vocab.ids(task(cost)) for cost in (5, 19)]
        skip = common_prefix(first, second)
        results = {}
        for name, question, offset, cost in [
            ("plan-A", first, 0, 5),
            ("plan-B-reuse", second, skip, 19),
            ("plan-B", second, 0, 19),
        ]:
            log(starting=name, length=len(question), skip=offset, temperature=cool.temp())
            ids = generate(e, "LWS", question, a.tokens, name, offset)
            results[name] = ids
            log(challenge=name, **assess(vocab.texto(ids), cost))
        if results["plan-B-reuse"] != results["plan-B"]:
            raise ArithmeticError("challenge KV mismatch")
    elif a.pack:
        for local in (True, False):
            begin = clock()
            e.repack(a, local)
            log(packed="L" if local else "LS", prepare_ms=ms(begin), mem=memory())
            e.one("LWS", queries[0][0], 0)
            for j, prompt in enumerate(queries):
                mode = "packed-L" if local else "packed-LS"
                out = generate(e, "LWS", prompt, a.tokens, f"{mode}-{j}")
                if out != refs[j]:
                    raise ArithmeticError("repacking changed greedy sequence")
    if a.prefix:
        old = []
        for j, suffix in enumerate(["chuva", "neve", "granizo"]):
            prompt = vocab.ids(a.prefix + " " + suffix + "?")
            # On each hit, run the cached variant first while the previous KV
            # is intact. Replay from zero to check a different question.
            if old:
                hit = generate(
                    e, "LWS", prompt, a.prefix_tokens, f"reuse-{j}", common_prefix(old, prompt)
                )
            ref = generate(e, "LWS", prompt, a.prefix_tokens, f"fresh-{j}")
            if old and hit != ref:
                raise ArithmeticError("KV mismatch")
            old = prompt
    e.close()
    w.close()
    vocab.fechar()
    log(done=True, peak=cool.peak, pauses=cool.total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--motor", type=Path, required=True)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--port", type=int, default=49327)
    p.add_argument("--lib", type=Path)
    p.add_argument("--listen")
    p.add_argument("--workers", nargs=2)
    p.add_argument("--connect")
    p.add_argument("--mib", type=int)
    p.add_argument("--models", type=Path)
    p.add_argument("--verified", type=Path)
    p.add_argument("--label", choices=["14", "32"])
    p.add_argument("--prompts", nargs="+", default=["Por que chove?", "Por que neva?"])
    p.add_argument("--prefix")
    p.add_argument("--prefix-tokens", type=int, default=6)
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--worker-threads", type=int, default=6)
    p.add_argument("--server-threads", type=int, default=9)
    p.add_argument("--share", type=float, default=0.38)
    p.add_argument("--server-share", type=float, default=0.25)
    p.add_argument("--pack", action="store_true")
    p.add_argument(
        "--challenge", action="store_true", help="only run the two scheduling cases on LWS"
    )
    a = p.parse_args()
    if a.challenge and a.prefix:
        p.error("run challenge separately")
    if a.connect:
        if a.listen or not a.mib or a.mib < 1 or available_windows() < a.mib + 950:
            p.error("worker budget or address")
        node = ExperimentalWorker(Motor(a.motor, 2, "haswell"), a.mib, a.lib)
        with connect(a.connect, a.port, a.session) as stream:
            node.handle(stream)
        log(done=True)
    else:
        if (
            not a.models
            or not a.label
            or not a.listen
            or not a.workers
            or len(set(a.workers)) != 2
            or not all(1 <= t <= 64 for t in [a.threads, a.worker_threads, a.server_threads])
            or (a.pack and (a.label != "32" or not a.lib))
        ):
            p.error("coordinator configuration")
        cuts("ffn", a.label, a.share, a.server_share)
        session(a, job)
