"""Qwen 32B paired trials. The lab must explicitly start an authenticated server session."""

import argparse
import os
import re
import sys
import time
from pathlib import Path

# The desktop never selects this mode. Run the lab from its dedicated process.
if __name__ == "__main__":
    os.environ.update(
        SOMAR_ADAPTIVE="0" if "--attention-only" in sys.argv else "1",
        SOMAR_CONTEXT="1024" if {"--prefill", "--attention-only"}.intersection(sys.argv) else "256",
        OMP_WAIT_POLICY="PASSIVE",
        KMP_BLOCKTIME="0",
    )

from cache_lab import log
from mesh_node import memory

QUESTIONS = (
    "Liste em ordem os números de 1 a 100 separados por vírgulas.",
    "Liste em ordem os números de 2 a 101 separados por vírgulas.",
)


def accuracy(text, start):
    # Exclude numbers in the introduction and the possibly truncated last integer.
    lists = list(re.finditer(r"\d{1,6}(?:\s*,\s*\d{1,6})+", text))
    if not lists:
        return 0, 0
    seq = max(lists, key=lambda m: m.group().count(","))
    numbers = [int(n) for n in re.findall(r"\d{1,6}", seq.group())]
    if seq.end() == len(text) and numbers:
        numbers.pop()
    return sum(n == start + i for i, n in enumerate(numbers)), len(numbers)


def trials(engine, vocab, control, independent=False):
    arms = [(False, False), (True, True), (True, False), (False, True)]
    engine.report = None
    for round_id, question in enumerate(QUESTIONS):
        inputs = vocab.ids(question)
        for limit in (32, 64, 128) if independent else (128,):
            expected = {}
            paired = {}
            for fast, trio in arms[::-1] if round_id else arms:
                control.check()
                engine.configure(fast, trio)
                arm = f"{3 if trio else 2}-{'adaptive' if fast else 'original'}"
                log(begin=arm, repeat=round_id, target=limit, prompt=len(inputs))
                used, pause = engine.helper.uses, engine.helper.paused
                peak = {}
                low = [memory(), engine.free]

                def sample():
                    for k, val in engine.sensors().items():
                        if k == "Linux" and not trio:
                            continue
                        peak[k] = max(peak.get(k, -1), round(val, 2))
                    low[0] = min(low[0], memory())
                    low[1] = min(low[1], engine.free)

                start = time.monotonic()
                for pos, token in enumerate(inputs):
                    val, _ = engine.one("LW", token, pos, pos == len(inputs) - 1)
                    sample()
                first = time.monotonic()
                if val is None:
                    raise ArithmeticError("first token")
                ids = []
                while len(ids) < limit and not vocab.eos(vocab.vocab, val):
                    ids.append(val)
                    n = len(ids)
                    if n in (32, 64, 128) and (not independent or n == limit):
                        end = time.monotonic()
                        reference = expected.setdefault(n, ids[:])
                        line = vocab.texto(ids)
                        log(
                            arm=arm,
                            repeat=round_id,
                            n=n,
                            first=round(first - start, 3),
                            elapsed=round(end - start, 3),
                            rate=round((n - 1) / (end - first), 4),
                            peak=peak.copy(),
                            low=low[:],
                            linuxJobs=engine.helper.uses - used,
                            pause=round(engine.helper.paused - pause, 3),
                            same=reference == ids,
                            same_group=paired.setdefault((trio, n), ids[:]) == ids,
                            accuracy=accuracy(line, round_id + 1),
                            answer=line,
                        )
                    if n == limit:
                        break
                    val, _ = engine.one("LW", ids[-1], len(inputs) + n - 1)
                    sample()
                if len(ids) < limit:
                    log(early=arm, actual=len(ids), target=limit, repeat=round_id)
    log(complete=True)


def prefill_trials(engine, vocab, control):
    """Fixed prompts only. Compare the same warm session with fresh logical context."""
    from chat_engine import Dialog

    questions = (
        "Leia o registro e responda em português. A chave da sala azul é 4831. "
        "A chave da sala verde é 6672. A chave da sala branca é 1217. "
        "Qual é a chave da sala verde? Responda apenas com o número.",
        "A sequência é 12, 14, 16, 18. Qual é o número seguinte? Responda só com o número.",
        "A seguir há dados de um inventário. "
        + "".join(f"O item {j} está no setor {j % 7 + 1}. " for j in range(1, 22))
        + "O código de validação da entrega é 7351. Responda somente com o código de "
        "validação da entrega, sem incluir outro dado.",
    )
    engine.report = None
    orders = (("batch", "full", "trim"), ("trim", "full", "batch"), ("full", "batch"))
    for i, order in enumerate(orders):
        for arm in order:
            engine.configure(True, False, trim=arm == "trim")
            engine.grouped = arm == "batch"
            log(case=i, arm=arm, prompt_ids=len(vocab.ids(questions[i])))
            dialog = Dialog(engine, "LW", vocab, control)
            dialog.ask(questions[i], 12 if i == 2 else 10)
            info = engine.inspect()
            # A low-memory fallback must never be counted as a trimming trial.
            log(
                free=[memory(), engine.free],
                sensors=engine.sensors(),
                decode_span=info["decode_span"],
                batch=info["batch"] if engine.grouped else None,
                fallback=arm == "trim" and info["decode_span"] == 1024,
            )
            if min(memory(), engine.free) < 730:
                log(stopped="low memory")
                return
            if i == 2 and engine.grouped and min(memory(), engine.free) > 780:
                log(case="followup")
                dialog.ask("Qual é o setor do item 1? Responda só com o número.", 8)


def attention_trials(engine, vocab, control):
    """ABBA on identical prompts, one token at a time. Keep the weights unexpanded."""
    from chat_engine import Dialog

    engine.report = None
    engine.grouped = False
    if any(plan.get("packed", 0) for plan in engine.plans.values()):
        raise RuntimeError("Expected only original weights")
    engine.configure(False, False, trim=False)
    # Touch every layer and the vocabulary head before starting the clock.
    for pos, tok in enumerate(vocab.ids("Teste")[:4]):
        engine.one("LW", tok, pos, emit=pos == 3)
    question = "A sequência é 12, 14, 16, 18. Qual é o número seguinte? Responda só com o número."
    for index, trim in enumerate((False, True, True, False)):
        if min(memory(), engine.free) < 1100:
            log(stopped="low memory")
            return
        engine.configure(False, False, trim=trim)
        log(repeat=index, trim=trim, free=[memory(), engine.free])
        Dialog(engine, "LW", vocab, control).ask(question, 10)
        span = engine.inspect()["decode_span"]
        log(actual_span=span, valid=span == (128 if trim else 1024), free=[memory(), engine.free])
    log(complete=True)


def run(folder, independent, prefill=False, attention=False):
    from threading import Event
    from types import SimpleNamespace

    from chat_session import profile
    from mesh_chat import talk
    from mesh_client import ensure, open_link, prepare
    from mesh_launch import acquire

    cfg = profile()
    path = acquire(0, 32, False)
    prepare(folder, cfg)
    (folder / "prepared").touch()
    ctl = SimpleNamespace(stop=Event(), check=lambda: None)
    with open_link(folder, cfg) as s:
        ensure(s, cfg)
        if prefill or attention:
            talk(s, "S", path, 32, ctl, attention_trials if attention else prefill_trials)
        else:
            talk(s, "R", path, 32, ctl, lambda e, v, c: trials(e, v, c, independent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--independent", action="store_true")
    group.add_argument("--prefill", action="store_true", help="two Windows PCs, 1024 context")
    group.add_argument(
        "--attention-only", action="store_true", help="independent window test, no batching"
    )
    args = parser.parse_args()
    if not args.work.is_dir() or any(args.work.iterdir()):
        parser.error("Use an empty, session-only directory.")
    run(args.work, args.independent, args.prefill, args.attention_only)
