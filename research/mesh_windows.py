"""Windows participant for the trusted lab. One TLS peer, one session."""

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    context, adaptive, linux_ip = Path("options.txt").read_text().split()
    os.environ.update(SOMAR_CONTEXT=context, SOMAR_ADAPTIVE=adaptive)

from matrix_link import readbuf, recv, send, tls_server
from mesh_node import Assistant, Link, Motor, memory, threads
from mesh_store import MIB, MODEL, SOURCE


def import_model(s, path):
    if path.is_file():
        if path.stat().st_size != SOURCE.bytes:
            raise ValueError("existing model size mismatch")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE.sha:
                raise ValueError("existing model hash mismatch")
        send(s, b"V", b"hit")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(path.parent).free < SOURCE.bytes + 3000 * MIB:
        raise OSError("model storage")
    send(s, b"V", b"miss")
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".import-") as tmp:
        file = Path(tmp) / MODEL
        with file.open("xb") as f:
            raw = memoryview(bytearray(4 * MIB))
            for offset in range(0, SOURCE.bytes, len(raw)):
                b = raw[: SOURCE.bytes - offset]
                readbuf(s, b)
                h.update(b)
                f.write(b)
        if h.hexdigest() != SOURCE.sha:
            raise ValueError("invalid model")
        file.rename(path)


def serve(s, path):
    import_model(s, path)
    send(s, b"R", str(memory()).encode())
    code, payload = recv(s)
    if code == b"L" and Path("mesh_layers.py").is_file():
        from mesh_layers import serve as layers
        return layers(s, path, int(payload))
    if code == b"E" and not payload:
        from mesh_balance import BASE, CEILING
        from mesh_store import export

        with s.makefile("wb", buffering=2 << 20) as f:
            export(path, Motor(Path.cwd(), 1, "haswell"), BASE, CEILING, False, f)
        code, payload = recv(s)
        if (code, payload) != (b"A", b"32"):
            raise ValueError("Unexpected profile after supplement")
    if code == b"Q":
        return
    if code not in (b"W", b"S", b"T", b"A", b"R", b"J", b"F", b"B"):
        raise ValueError("mode")
    ticket = None
    if code == b"J" and b"\n" in payload:
        import json

        payload, ticket = payload.split(b"\n", 1)
        if json.loads(ticket)[0] != linux_ip:
            raise ValueError("wrong Linux participant")
    cut = int(payload)
    if not 10 <= cut <= 84:
        raise ValueError("partition")
    if code in (b"A", b"J"):
        from mesh_node import serve_steps

        serve_steps(s, path, cut, 18 if code == b"J" else 0, ticket)
        return
    if code in (b"S", b"R", b"F", b"B"):
        from mesh_bench import bench

        peer = Link(s)
        plans = {
            b"R": ["core", "core-auto"],
            b"S": ["base", "native"],
            b"F": ["native", "tuned"],
            b"B": ["base", "core", "asm"],
        }
        try:
            bench(
                Path.cwd(),
                path,
                [peer],
                (cut, 108),
                0,
                9 if code in (b"B", b"R") else 4,
                plans[code],
                reserve=18 if code == b"R" else 0,
                verified=True,
            )
        finally:
            peer.close()
        return
    m = Motor(Path.cwd(), 4, "haswell")
    threads(m, 4)
    reserve = 18 if code == b"T" else 0
    Assistant(m, path, cut, 108, 0, reserve, verified=True).run(s)


if __name__ == "__main__":
    folder = Path.cwd()
    with tls_server(sys.argv[1], 49328, [sys.argv[2]], folder, timeout=45)[0] as peer:
        (folder / "paired").touch()
        peer.settimeout(1100)
        serve(peer, Path(os.environ["LOCALAPPDATA"]) / "SOMAR" / "weights" / MODEL)
