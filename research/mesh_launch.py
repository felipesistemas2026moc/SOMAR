"""Start the portable SOMAR node in a private session, with no exposed RPC listener."""

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from cache_lab import log
from chat_install import HOME
from chat_session import FILES, QUIET, RESEARCH, profile, remote_command
from mesh_store import key, store, valid

CACHE = Path(os.getenv("LOCALAPPDATA", HOME)) / "SOMAR" / "weights"


def remote(action, params, extra=()):
    import io
    import tarfile

    b = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=b) as tar:
        for path in [
            *FILES,
            RESEARCH / "mesh_store.py",
            RESEARCH / "mesh_tuning.py",
            RESEARCH / "mesh_direct.py",
            HOME / "iq2.so",
            *extra,
        ]:
            tar.add(path, arcname=path.name, recursive=False)
    bundle = b.getvalue()
    cmd = (
        remote_command(len(bundle), {}, 2).split("exec_cmd()")[0]
        + """
export LD_LIBRARY_PATH="$m"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=2000
"""
        + (
            "systemd-run --user --scope --quiet -p MemoryMax=2500M -p MemorySwapMax=0 "
            if params[-1] in ("optional", "direct") or action == "mesh_store.py"
            else "systemd-run --user --scope --quiet -p MemoryMax=7500M -p MemorySwapMax=0 "
        )
        + ("env SOMAR_ADAPTIVE=1 " if os.getenv("SOMAR_ADAPTIVE") == "1" else "")
        + "python3 -B -u "
        + action
        + ' "$m" "$HOME/TrioIA/Modelos" '
        + shlex.join(list(map(str, params)))
    )
    p = subprocess.Popen(
        [
            "ssh.exe",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            profile()["ssh"],
            cmd,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=QUIET,
    )
    p.stdin.write(bundle)
    p.stdin.flush()
    return p


def acquire(lo, hi, head, emit=log, check=None):
    path = CACHE / key(lo, hi, head)
    start = time.monotonic()
    last = -1

    def progress(i, n):
        nonlocal last
        if check:
            check()
        percent = i * 100 // n
        if percent != last:
            emit(status=f"Verificando a partição do i5 · {percent}%")
            last = percent

    if not valid(path, progress):
        if check:
            check()
        emit(status="Conferindo o GGUF original e extraindo a partição…")
        p = remote("mesh_store.py", [lo, hi, int(head)])
        p.stdin.close()
        try:
            store(path, p.stdout, lambda i, n: emit(status=f"Recebendo pesos {100 * i // n}%"))
            if p.wait(15):
                raise OSError("Falha ao distribuir o GGUF")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.terminate()
                p.wait()
        emit(cache="miss", bytes=path.stat().st_size, elapsed=round(time.monotonic() - start, 2))
    else:
        emit(cache="hit", bytes=path.stat().st_size, elapsed=round(time.monotonic() - start, 2))
    return path


if __name__ == "__main__":
    acquire(int(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
