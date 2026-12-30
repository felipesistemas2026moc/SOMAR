"""Single-stream Qwen2.5 benchmark. One independent KV cache per configuration.

The coordinator maps a verified original. Workers own persistent, overlapping
FFN and vocabulary shards only. Positions are interleaved in balanced order.
Only FP32 activations are used for generation. Scores are reduced by top-1.
"""

import gc
import itertools
import json
import math
import random
import struct
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from matrix import (
    CTX,
    MODELOS,
    D,
    F,
    Graph,
    I,
    Motor,
    P,
    Projection,
    V,
    api,
    c,
    clock,
    load,
    ms,
    pin,
    reduce_parts,
    spans,
    topology,
)
from matrix_lab import Operation, log, options, path_for, session
from matrix_policy import PLACEMENTS, LayerPolicy

# isort: split
from laboratorio_ffn import rel
from pipeline_qwen import Vocabulario


class Rows(Graph):
    def __init__(self, m, w):
        super().__init__(m, 1 << 18)
        ids = self.buf(26, 1)
        self.ids = I.from_address(m.ptr(ids))
        self.finish(self.op("get_rows", [P, P], w, ids))

    def __call__(self, tok):
        if not 0 <= tok < V:
            raise ValueError("input id")
        self.ids.value = tok
        self.go()
        return c.string_at(self.y, 4 * D)


class Norm(Graph):
    def __init__(self, m, w):
        super().__init__(m, 1 << 18)
        x = self.buf(0, D)
        self.x = m.ptr(x)
        self.finish(self.op("mul", [P, P], self.op("rms_norm", [P, F], x, 1e-6), w))

    def __call__(self, x):
        if len(x) != 4 * D:
            raise ValueError("norm")
        c.memmove(self.x, x, len(x))
        self.go()
        return c.string_at(self.y, 4 * D)


def memory():
    import os

    if os.name == "nt":
        from matrix_speculate import available_windows

        return available_windows()
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024


def alloc(n, wshare, sshare):
    # Reserve a small overlap at each boundary. Every execution covers each row once.
    w, s = round(n * wshare), round(n * sshare)
    extra = max(1, n // 32)
    if min(s, w) < 1 or w + s + 2 * extra >= n:
        raise ValueError("limits")
    return [(w, s), (w + extra, s + extra)]


def placement(group, temperature):
    """Compare the same three hosts with either static boundary or the live one."""
    if group in ("BASE", "RESERVE"):
        return "LWS", int(group == "RESERVE")
    if group not in PLACEMENTS:
        raise ValueError("unknown placement")
    return group, int(temperature >= 70)


class Engine:
    def __init__(self, m, peers, w, model, cool, a):
        self.m, self.peers, self.w, self.model, self.cool = m, peers, w, model, cool
        self.dim = MODELOS[model]
        self.vector = Motor(a.motor, 1, "haswell")
        self.rows = Rows(self.vector, w.items["token_embd.weight"].data)
        self.final = Norm(self.vector, w.items["output_norm.weight"].data)
        self.norms = []
        self.shared_prefix = bool(a.probe)
        self.att = {g: [] for g in (["L"] if self.shared_prefix else a.groups)}
        self.ffns = []
        self.shifts = 0
        self.policy = None
        self.audit = None
        self.check_every = 4 if len(a.groups) > 3 else 8
        self.last_temp = 0.0
        self.next_id = 1
        self.output = self.build("out", 0, a)
        for layer in range(self.dim.camadas):
            cool.check()
            self.norms.append(
                [
                    Norm(self.vector, w.items[f"blk.{layer}.{part}_norm.weight"].data)
                    for part in ("attn", "ffn")
                ]
            )
            for g in self.att:
                self.att[g].append(Projection(w, "att", 0, 4, layer))
            self.ffns.append(self.build("ffn", layer, a))
            if (layer + 1) % 16 == 0:
                log(loaded=layer + 1, model=model, mib=memory(), sent=[p.bytes for p in peers])

    def build(self, kind, layer, a):
        n = spans(kind, self.model)
        key = layer + 1 if kind == "ffn" else 0
        local = Projection(self.w, kind, 0, n, layer)
        result = {"L": (local,)}
        if kind == "out":
            sizes = [(round(n / 3), round(n / 3)), (round(n * 0.45), round(n / 3))]
        else:
            sizes = alloc(n, a.wshare, a.sshare)
        wmax, smax = sizes[1]
        wp, sp = self.peers
        wp.upload(key, self.w, kind, self.model, 0, wmax, layer)
        sp.upload(key, self.w, kind, self.model, n - smax, n, layer)
        registered = {}
        for group in ("LW", "LWS"):
            ops = []
            for hot, (w, s) in enumerate(sizes):
                if kind == "out":
                    if hot:
                        continue
                    if group == "LW":
                        w = wmax
                if w not in registered:
                    registered[w] = self.next_id
                    self.next_id += 1
                    wp.plan(registered[w], key, 0, w)
                idx = registered[w]
                if group == "LWS":
                    sp.plan(idx, key, n - s, n)
                else:
                    s = 0
                g = Projection(self.w, kind, w, n - s, layer)
                ops.append(Operation(g, self.peers[: len(group) - 1], idx))
            result[group] = ops
        return result

    def one(self, group, tok, pos, emit=True):
        x = self.rows(tok)
        if self.audit is not None:
            self.audit[group] = []
        perf = [0.0] * 8
        policy = self.policy
        for i, ops in enumerate(self.ffns):
            if i % self.check_every == 0:
                self.cool.check()
                self.last_temp = self.cool.temp()
            t = clock()
            att, ff = self.norms[i]
            y = self.att["L" if self.shared_prefix else group][i](att(x), pos)
            x = reduce_parts(self.m, "add", [x, y])
            b = ff(x)
            perf[0] += ms(t)
            selected, hot = placement(policy.route(group, i) if policy else group, self.last_temp)
            if selected == "L":
                t = clock()
                y = ops[selected][0](b)
                elapsed = ms(t)
                perf[1] += elapsed
                perf[2] += elapsed
            else:
                self.shifts += hot
                y, row = ops[selected][hot](b)
                elapsed = row[0]
                perf[1] += elapsed
                perf[2] += row[1]
                perf[3] += row[2]
                if selected == "LWS":
                    perf[4] += row[3]
                perf[5] += row[-1]
                perf[6] += row[-2]
            if policy:
                policy.observe(group, i, elapsed)
            if self.audit is not None:
                self.audit[group].append((b, y))
            x = reduce_parts(self.m, "add", [x, y])
        out = None
        if emit or (policy and policy.plan is None):
            x = self.final(x)
            selected, _ = placement(policy.route(group, -1) if policy else group, self.last_temp)
            t = clock()
            if selected == "L":
                y = self.output[selected][0](x)
            else:
                y, _ = self.output[selected][0](x)
            perf[7] = ms(t)
            if policy:
                policy.observe(group, -1, perf[7])
            score, out = struct.unpack("<fi", y)
            if not math.isfinite(score) or not 0 <= out < V:
                raise ArithmeticError("output")
            if self.audit is not None:
                self.audit[group].append((x, out))
        return out if emit else None, perf

    def verify_position(self, number):
        """Recompute on identical inputs. Run outside the timed interval."""
        head = self.output["L"][0]
        reference = self.audit["L"]
        for group, values in self.audit.items():
            x, token = values[-1]
            self.cool.check()
            score, top = struct.unpack("<fi", head(x))
            scores = (F * V).from_address(head.scores)
            second_score, second = max((s, -i) for i, s in enumerate(scores) if i != top)
            errors, drift = [], []
            for i, (inp, y) in enumerate(values[:-1]):
                if i % 4 == 0:
                    self.cool.check()
                errors.append(rel(y, self.ffns[i]["L"][0](inp)))
                drift.append(rel(inp, reference[i][0]))
            if not all(map(math.isfinite, errors + drift)):
                raise ArithmeticError("nonfinite audit")
            log(
                audit=number,
                group=group,
                chosen=token,
                local_head=top,
                runner_up=-second,
                margin=score - second_score,
                max_ffn_error=max(errors),
                max_input_drift=max(drift),
                final_drift=rel(x, reference[-1][0]),
            )
        self.audit = None

    def close(self):
        for layer in self.ffns + [self.output]:
            for group, ops in layer.items():
                for item in ops:
                    (item if group == "L" else item.g).close()
        for v in self.att.values():
            for g in v:
                g.close()
        for norms in self.norms:
            for g in norms:
                g.close()
        self.rows.close()
        self.final.close()
        api(self.vector.b, "ggml_backend_free", None, P)(self.vector.device)
        for p in self.peers:
            p.clear()


def release(e, weights, vocab):
    e.close()
    weights.close()
    vocab.fechar()
    # Return free glibc arenas between GGUFs. Never drop the host's file cache.
    gc.collect()
    libc = c.CDLL(None)
    if hasattr(libc, "malloc_trim"):
        libc.malloc_trim(0)


def probe(e, prompt, cores, a, cool):
    """Replay a single position. All methods see the same fixed prefix.

    The last KV slot is overwritten before use in each forward pass.
    There is no sampling cache or reuse of any predicted token here.
    """
    for pos, token in enumerate(prompt[:-1]):
        e.one("L", token, pos, False)
    physical = [r[0] for r in cores]
    logical = [i for row in cores for i in row]
    configs = {len(ids): ids for ids in (physical[:2], physical, logical)}
    cases = list(itertools.product(configs, a.groups))
    rng = random.Random(3309)
    records = {case: [] for case in cases}
    ids = set()
    for turn in range(a.probe + 1):
        rng.shuffle(cases)
        for n, group in cases:
            pin(e.m, configs[n], n)
            cool.check()
            old = cool.total
            start = clock()
            tok, _ = e.one(group, prompt[-1], len(prompt) - 1)
            dt = ms(start)
            pause = (cool.total - old) * 1000
            ids.add(tok)
            if turn:
                records[n, group].append([round(dt - pause, 3), round(pause, 3)])
        log(probe_round=turn, model=e.model, temp=cool.temp(), pauses=cool.total)
    for (n, group), rows in records.items():
        log(
            probe=e.model,
            group=group,
            threads=n,
            active_ms=median(t[0] for t in rows),
            tokens=sorted(ids),
            same=len(ids) == 1,
            rows=rows,
        )


def run(a, m, peers, cool):
    cores = topology()
    plan = json.loads(a.profile.read_text())
    saved = json.loads(a.routes.read_text()) if a.routes else {}
    learned = {}
    for label in a.labels:
        t = clock()
        path = path_for(a, label)
        if memory() < a.minfree:
            raise MemoryError("host headroom")
        pin(m, [row[0] for row in cores[: a.threads]], a.threads)
        for i, p in enumerate(peers, 1):
            ids, nt = plan[label]["ffn"]["cpu"][i]
            p.pin(ids, nt)
            p.bytes = 0
        vocab = Vocabulario(SimpleNamespace(motor=str(a.motor), modelo=str(path)))
        prompt = vocab.ids(a.prompt)
        if len(prompt) + a.tokens > CTX:
            raise ValueError("context length")
        if a.adapt and len(prompt) < 5:
            raise ValueError("insufficient calibration prefix")
        setup = {
            "model": label,
            "threads": a.threads,
            "cpu": plan[label]["ffn"]["cpu"][1:],
            "shares": [a.wshare, a.sshare],
            "workers": a.workers,
            "cores": cores,
        }
        if a.routes and saved[label]["setup"] != setup:
            raise ValueError("the placement profile belongs to another setup")
        log(start=label, nt=a.threads, prompt=len(prompt), free=memory(), temperature=cool.temp())
        weights = load(m, path, label, verify=False, mapped=True)
        e = Engine(m, peers, weights, label, cool, a)
        if a.adapt or a.routes:
            e.policy = LayerPolicy(e.dim.camadas, saved[label]["plan"] if a.routes else None)
        log(
            ready=label,
            load_ms=round(ms(t), 2),
            speed_plan=alloc(spans("ffn", label), a.wshare, a.sshare),
            bytes=[p.bytes for p in peers],
            temp=cool.temp(),
            memory=memory(),
        )
        if a.probe:
            probe(e, prompt, cores, a, cool)
            release(e, weights, vocab)
            log(unloaded=label, mem=memory())
            continue
        ids = {g: [] for g in a.groups}
        stats = {g: [] for g in a.groups}
        order = list(itertools.permutations(a.groups))
        rng = random.Random(871)
        for pos in range(len(prompt) + a.tokens - 1):
            if e.policy and pos == len(prompt) - 1:
                routes = e.policy.freeze()
                log(
                    routes=label,
                    count={k: routes[:-1].count(k) for k in PLACEMENTS},
                    head=routes[-1],
                    trained=a.adapt,
                )
            if pos % len(order) == 0:
                rng.shuffle(order)
            if a.audit and pos == len(prompt) + a.audit - 2:
                e.audit = {}
            for group in order[pos % len(order)]:
                token = prompt[pos] if pos < len(prompt) else ids[group][-1]
                old = cool.total
                shifts = e.shifts
                t = clock()
                out, perf = e.one(group, token, pos, pos >= len(prompt) - 1)
                wall = ms(t)
                pause = 1000 * (cool.total - old)
                if out is not None:
                    ids[group].append(out)
                stats[group].append([wall, wall - pause, pause, e.shifts - shifts, *perf])
            if e.audit is not None:
                e.verify_position(a.audit)
            if pos == 0 or (pos + 1) % 8 == 0 or pos == len(prompt) - 1:
                log(
                    step=pos + 1,
                    n=len(ids["L"]),
                    model=label,
                    ids={g: v[-2:] for g, v in ids.items()},
                    active=[round(stats[g][-1][1], 2) for g in a.groups],
                    temp=cool.temp(),
                    pause=round(cool.total, 1),
                    mem=memory(),
                )
        for g in a.groups:
            rows = stats[g]
            dec = rows[len(prompt) :]
            sums = [sum(col) for col in zip(*rows)]
            wall, active = sum(r[0] for r in dec), sum(r[1] for r in dec)
            log(
                finished=label,
                group=g,
                ttft=sum(r[0] for r in rows[: len(prompt)]) / 1000,
                total=sums[0] / 1000,
                active=sums[1] / 1000,
                pauses=sums[2] / 1000,
                shifts=sums[3],
                decode_tps=1000 * len(dec) / wall,
                active_tps=1000 * len(dec) / active,
                median_ms=median(r[1] for r in dec),
                mean_ops_ms=[sum(c) / len(dec) for c in list(zip(*dec))[4:]],
                same=ids[g] == ids["L"],
                first_difference=next(
                    (j + 1 for j, (x, y) in enumerate(zip(ids[g], ids["L"])) if x != y), None
                ),
                ids=ids[g],
                sample=vocab.texto(ids[g])[:120],
                samples=[[round(x, 2) for x in r[:4]] for r in rows],
            )
        if a.adapt:
            if any(v != ids["L"] for v in ids.values()):
                raise ArithmeticError("divergent tokens, declining to save the route")
            learned[label] = {"setup": setup, "plan": routes}
            a.history.write_text(json.dumps(learned, indent=2))
        release(e, weights, vocab)
        log(unloaded=label, mem=memory())


if __name__ == "__main__":
    import pipeline_qwen

    pipeline_qwen.CTX = CTX
    p = options()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument(
        "--audit", type=int, default=0, help="recompute FFNs and output at one generated position"
    )
    p.add_argument("--prompt", default="Liste os números de 1 a 200 separados por vírgulas.")
    p.add_argument("--wshare", type=float, default=0.245)
    p.add_argument("--sshare", type=float, default=0.32)
    p.add_argument("--profile", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-reserve", action="store_true", help="paired fixed and dynamic FFN boundaries"
    )
    mode.add_argument("--adapt", action="store_true", help="learn placements from the prefix")
    mode.add_argument("--routes", type=Path, help="use placements from a prior --adapt run")
    p.add_argument("--minfree", type=int, default=10752)
    p.add_argument(
        "--probe", type=int, default=0, help="replay the first output position across CPU profiles"
    )
    a = p.parse_args()
    if (
        not 2 <= a.tokens <= CTX
        or not 1 <= a.threads <= 4
        or a.probe < 0
        or not 0 <= a.audit <= a.tokens
        or (a.audit and a.probe)
    ):
        raise ValueError("parameters")
    a.groups = list(PLACEMENTS)
    if a.compare_reserve:
        if a.probe:
            raise ValueError("requires independent KV states")
        a.groups = ["L", "BASE", "RESERVE", "LWS"]
    if a.adapt or a.routes:
        if a.probe or a.history.resolve() == a.profile.resolve():
            raise ValueError("use a distinct history file and a full decode")
        a.groups.append("A")
    session(a, run)
