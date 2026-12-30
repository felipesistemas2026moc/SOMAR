"""Pairwise Qwen32 comparison. Run each arm in a fresh process and empty private directory."""

import argparse
import os
import time
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(
        SOMAR_CONTEXT="1024",
        SOMAR_ADAPTIVE="0",
        SOMAR_BALANCE="0",
        SOMAR_PREFILL="1",
        SOMAR_WINDOW="0",
        OMP_WAIT_POLICY="PASSIVE",
        KMP_BLOCKTIME="0",
    )

from cache_lab import log
from chat_session import HOME, RESEARCH, profile
from matrix import CTX
from mesh_chat import talk
from mesh_client import ensure, open_link, prepare
from mesh_launch import acquire
from mesh_layers import Consecutive, qwen
from mesh_node import memory

CASES = [
    ("Liste em ordem os números de 1 a 100 separados por vírgulas.", 32),
    (
        "A sequência é 12, 14, 16, 18. Qual é o número seguinte? Responda só com o número.",
        10,
    ),
]


def measure(engine, vocab, question, limit):
    ids = vocab.ids(question)
    start = time.monotonic()
    for i, value in enumerate(ids):
        token, _ = engine.one("LW", value, i, i == len(ids) - 1)
    first = time.monotonic()
    out = []
    while len(out) < limit and not vocab.eos(vocab.vocab, token):
        out.append(token)
        if len(out) == limit:
            break
        token, _ = engine.one("LW", token, len(ids) + len(out) - 1, True)
    end = time.monotonic()
    return dict(
        inputs=len(ids),
        first=round(first - start, 3),
        tokens=len(out),
        elapsed=round(end - start, 3),
        ids=out,
        tps=round((len(out) - 1) / (end - first), 4)
        if len(out) == limit and limit > 1
        else None,
        free=[memory(), engine.free],
        answer=vocab.texto(out),
    )


def compare(folder, arm, reverse=False, connect=None):
    if not folder.is_dir() or any(folder.iterdir()) or CTX != 1024:
        raise ValueError("Use an empty directory and a 1024-token context")
    cfg = profile()
    path = acquire(0, 32, False, emit=lambda **event: None)
    os.environ["SOMAR_BALANCE"] = "1" if arm == "balanced" else "0"
    prepare(folder, cfg)
    if arm == "layers":
        with zipfile.ZipFile(folder / "mesh.zip", "a", zipfile.ZIP_DEFLATED) as z:
            z.write(RESEARCH / "mesh_layers.py", "mesh_layers.py")
    (folder / "prepared").touch()
    with open_link(folder, cfg, connect() if connect else None) as s:
        ensure(s, cfg)
        start = time.monotonic()

        def run(engine, vocab, ctl):
            if arm != "layers":
                engine.report = None
                if arm == "fixed":
                    engine.configure(False, False, trim=False)
                    engine.set_width(8)
            log(arm=arm, setup=time.monotonic() - start)
            for i, token in enumerate(vocab.ids("Teste")[:3]):
                engine.one("LW", token, i, True)
            for q, limit in CASES[::-1] if reverse else CASES:
                log(mode=arm, **measure(engine, vocab, q, limit))
                if arm != "layers":
                    log(span=engine.inspect()["decode_span"])

        if arm == "layers":
            qwen.CTX = CTX
            v = qwen.Vocabulario(SimpleNamespace(motor=HOME, modelo=path))
            try:
                engine = Consecutive(s, HOME, 8)
                try:
                    run(engine, v, None)
                finally:
                    engine.close()
            finally:
                v.fechar()
        else:
            talk(
                s, "S", path, 32, SimpleNamespace(stop=Event(), check=lambda: None), run
            )


def interactive(arm, reverse):
    """Ask once in the native Windows dialog. Always wait for the rule to be removed."""
    import subprocess
    import tempfile
    from chat_session import QUIET

    with tempfile.TemporaryDirectory(prefix="somar-compare-") as temp:
        folder = Path(temp)
        ps = None

        def connect():
            nonlocal ps
            ps = subprocess.Popen(
                [
                    str(
                        Path(os.environ["SystemRoot"])
                        / "System32/WindowsPowerShell/v1.0/powershell.exe"
                    ),
                    "-NoProfile",
                    "-File",
                    str(RESEARCH / "mesh_server.ps1"),
                    "-Work",
                    temp,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=QUIET,
            )
            return ps

        try:
            compare(folder, arm, reverse, connect)
        finally:
            if ps is not None:
                out, _ = ps.communicate()
                log(clean=b"SERVER_CLEAN" in out and b"FIREWALL_RESTORED" in out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--folder",
        type=Path,
        help="Empty private directory for an authorized lab controller",
    )
    group.add_argument(
        "--interactive",
        action="store_true",
        help="Use Windows sign-in and a temporary scoped TCP 49328 rule during this test",
    )
    parser.add_argument("arm", choices=["layers", "fixed", "balanced"])
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.interactive:
        interactive(args.arm, args.reverse)
    else:
        compare(args.folder, args.arm, args.reverse)
