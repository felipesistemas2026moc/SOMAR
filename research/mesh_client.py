"""TLS session launch for the two Windows PCs. No password in files or arguments."""

import os
import secrets
import shutil
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from cache_lab import log
from chat_session import HOME, QUIET, RESEARCH, package, profile
from matrix_link import connect, recv, send
from mesh_bench import bench
from mesh_launch import acquire, remote
from mesh_node import Assistant, Link, Motor, Pipes, threads
from mesh_store import MIB, MODEL, SOURCE


def certificate(folder, cfg):
    exe = shutil.which("openssl") or str(
        Path(os.environ["ProgramFiles"]) / "Git/usr/bin/openssl.exe"
    )
    command = [
        exe,
        "req",
        "-batch",
        "-new",
        "-newkey",
        "rsa:2048",
        "-x509",
        "-sha256",
        "-days",
        "1",
        "-nodes",
        "-keyout",
        "key.pem",
        "-out",
        "session.pem",
        "-subj",
        "/CN=SOMAR",
        "-addext",
        "subjectAltName=IP:" + cfg["server"],
    ]
    try:
        # The controller reads stdin from the desktop throughout the session.
        # Git for Windows OpenSSL blocks if it inherits that same pipe.
        subprocess.run(
            command,
            cwd=folder,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=QUIET,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("O OpenSSL excedeu 15 s ao criar o certificado. Reconecte.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(
            "OpenSSL não encontrado. Confira a instalação do Git para Windows."
        ) from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Falha ao gerar o certificado temporário com o OpenSSL.") from exc


def prepare(folder, cfg, emit=log):
    emit(status="Criando o certificado da conexão segura…")
    certificate(folder, cfg)
    emit(status="Preparando o auxiliar do Windows Server…")
    (folder / "auth").write_text(secrets.token_hex(32))
    pkg, _ = package(folder)
    with zipfile.ZipFile(pkg, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for path in [
            folder / "key.pem",
            *(
                RESEARCH / name
                for name in (
                    "native_step.py",
                    "mesh_node.py",
                    "mesh_balance.py",
                    "mesh_tuning.py",
                    "mesh_direct.py",
                    "mesh_bench.py",
                    "mesh_store.py",
                    "mesh_windows.py",
                )
            ),
            *(HOME / name for name in ("step.dll", "llama.dll", "ggml.dll", "ggml-rpc.dll")),
        ]:
            z.write(path, path.name)
        context = int(os.environ.get("SOMAR_CONTEXT", "256"))
        if context not in (256, 1024, 2048):
            raise ValueError("context")
        z.writestr(
            "options.txt",
            f"{context} {int(os.environ.get('SOMAR_ADAPTIVE') == '1')} {cfg['linux']}",
        )
    pkg.replace(folder / "mesh.zip")


def open_link(folder, cfg, process=None):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process and process.poll() is not None:
            raise RuntimeError("Verifique a autorização do Windows Server.")
        try:
            return connect(cfg["server"], 49328, folder)
        except (TimeoutError, ConnectionRefusedError):
            time.sleep(0.45)
    raise TimeoutError("Tempo para conectar ao Windows Server esgotado.")


def ensure(s, cfg, emit=log):
    start = time.monotonic()
    reply = recv(s, b"V")[1]
    if reply == b"miss":
        p = subprocess.Popen(
            [
                "ssh.exe",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                cfg["ssh"],
                'cat "$HOME/TrioIA/Modelos/' + MODEL + '"',
            ],
            stdout=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            creationflags=QUIET,
        )
        try:
            for offset in range(0, SOURCE.bytes, 2 * MIB):
                buf = p.stdout.read(min(2 * MIB, SOURCE.bytes - offset))
                if len(buf) != min(2 * MIB, SOURCE.bytes - offset):
                    raise EOFError("modelo incompleto")
                s.sendall(buf)
                if offset % (512 * MIB) == 0:
                    emit(
                        status=f"Copiando o Qwen para o Windows Server · {100 * offset // SOURCE.bytes}%"
                    )
            if p.wait(timeout=20):
                raise RuntimeError("origem")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.terminate()
                p.wait()
    elif reply != b"hit":
        raise ValueError("cache")
    free = int(recv(s, b"R")[1])
    emit(server_cache=reply.decode(), free=free, elapsed=round(time.monotonic() - start, 2))
    return free


@contextmanager
def optional(enabled):
    if not enabled:
        yield []
        return
    p = remote(
        "mesh_node.py",
        [90, 108, 2, "optional"],
        [RESEARCH / "native_step.py", RESEARCH / "mesh_node.py"],
    )
    try:
        link = Link(Pipes(p.stdout, p.stdin))
        try:
            yield [link]
        finally:
            link.close()
    finally:
        p.stdin.close()
        p.stdout.close()
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()


def harness(folder, role):
    cfg = profile()
    cut = 48 if role == "S" else (32 if role in ("R", "F", "B") else 18)
    path = acquire(0, cut, cut == 18) if role != "copy" else None
    prepare(folder, cfg)
    (folder / "action.txt").write_text("run")
    with open_link(folder, cfg) as s:
        log(session="connected")
        ensure(s, cfg)
        if role == "copy":
            send(s, b"Q", b"")
            return
        send(s, role.encode(), str(cut).encode())
        if role in ("S", "R", "F", "B"):
            m = Motor(HOME, 6, "haswell")
            threads(m, 6)
            with optional(role == "R") as extra:
                Assistant(m, path, 0, cut, 0, relay=extra[0] if extra else None).run(s)
                if extra:
                    log(linux_jobs=extra[0].responses, temp=extra[0].peak, pause=extra[0].total)
            return
        link = Link(s)
        try:
            with optional(role == "T") as extra:
                bench(
                    HOME,
                    path,
                    [link, *extra],
                    (0, cut),
                    0,
                    6,
                    ["native", "auto"] if extra else ["base", "core", "asm"],
                    reserve=18 if extra else 0,
                )
        finally:
            link.close()


if __name__ == "__main__":
    harness(Path(sys.argv[1]), sys.argv[2])
