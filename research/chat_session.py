"""Private session coordinator for the Windows chat. No local web server or saved password."""

import hashlib
import io
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from chat_install import DLL, HOME, ROOT
from matrix_speculate import available_windows

RESEARCH = ROOT / "research"
FILES = [
    RESEARCH / (s + ".py")
    for s in (
        "chat_engine",
        "mesh_thermal",
        "cache_cluster",
        "cache_decode",
        "cache_graph",
        "cache_lab",
        "matrix",
        "matrix_link",
        "matrix_decode",
        "matrix_lab",
        "matrix_policy",
        "matrix_speculate",
    )
] + [ROOT / "gestor" / f for f in ("laboratorio_ffn.py", "pipeline_qwen.py")]
QUIET = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PYTHON = Path(sys.executable).with_name("python.exe")


def profile():
    opts = json.loads((HOME / "profile.local.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", opts["ssh"]):
        raise ValueError("Perfil SSH inválido.")
    for name in ["local", "linux", "server"]:
        ip = ipaddress.IPv4Address(opts[name])
        if not ip.is_private or ip.is_loopback:
            raise ValueError("O chat requer IPs privados da rede de teste.")
    return opts


def archive(kernel=HOME / "iq2.so"):
    b = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=b) as tar:
        for p in [*FILES, kernel]:
            tar.add(p, arcname=p.name, recursive=False)
    return b.getvalue()


def package(folder):
    # Build a session-only portable runtime from the installed Python, excluding user packages.
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("O perfil do terceiro PC usa o Python 3.13 x64.")
    py = Path(sys.base_prefix)
    dst = folder / "node.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in (
            "python.exe",
            "python313.dll",
            "python3.dll",
            "LICENSE.txt",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
        ):
            z.write(py / name, name)
        for name in (
            "_socket.pyd",
            "_ssl.pyd",
            "_ctypes.pyd",
            "libffi-8.dll",
            "libssl-3.dll",
            "libcrypto-3.dll",
            "_hashlib.pyd",
            "_bz2.pyd",
            "_lzma.pyd",
            "_decimal.pyd",
            "_queue.pyd",
            "select.pyd",
            "unicodedata.pyd",
        ):
            z.write(py / "DLLs" / name, name)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as sub:
            for root, dirs, names in os.walk(py / "Lib"):
                dirs[:] = [
                    d
                    for d in dirs
                    if d
                    not in (
                        "site-packages",
                        "test",
                        "idlelib",
                        "tkinter",
                        "ensurepip",
                        "venv",
                        "turtledemo",
                        "__pycache__",
                    )
                ]
                for name in names:
                    if name.endswith(".py"):
                        f = Path(root) / name
                        sub.write(f, f.relative_to(py / "Lib").as_posix())
        z.writestr("python313.zip", b.getvalue())
        z.writestr("python313._pth", "python313.zip\n.\n")
        for f in [
            *FILES,
            *(HOME / name for name in DLL),
            HOME / "iq2.dll",
            folder / "auth",
            folder / "session.pem",
            Path(os.environ["SystemRoot"]) / "System32" / "msvcp140.dll",
        ]:
            z.write(f, f.name)
    return dst, hashlib.sha256(dst.read_bytes()).hexdigest()


def remote_command(size, cfg, hosts, context=256):
    if context not in (256, 1024, 2048):
        raise ValueError("Contexto inválido.")
    argv = ["--hosts", str(hosts)]
    if hosts == 3:
        argv += [
            "--temporary",
            "--listen",
            cfg["linux"],
            "--peers",
            cfg["local"],
            cfg["server"],
            "--interface",
            cfg["interface"],
        ]
    else:
        argv += ["--listen", "127.0.0.1", "--peers", "127.0.0.1"]
    # Read exactly one bundle. The rest of stdin is a bounded JSON command stream.
    return (
        """set -eu
umask 077
ulimit -c 0
lab=$(mktemp -d /tmp/somar-chat.XXXXXXXXXX)
cleanup() {
    cd "$HOME"
    case "$lab" in /tmp/somar-chat.??????????) test ! -L "$lab" && rm -rf -- "$lab";; esac
}
trap cleanup EXIT
cd "$lab"
export TMPDIR="$lab"
dd iflag=fullblock bs="""
        + str(size)
        + """ count=1 status=none | tar xzf -
m="$HOME/TrioIA/TrioIA-Linux/motor"
exec_cmd() {
  cap=$(awk '/^MemAvailable:/ {print int($2/1024)-1400}' /proc/meminfo)
  if [ "$cap" -gt 10240 ]; then cap=10240; fi
  if [ "$cap" -lt 512 ]; then cap=512; fi
  systemd-run --user --scope --quiet -p MemoryMax="${cap}M" -p MemorySwapMax=0 env OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=2000 LD_LIBRARY_PATH="$m" python3 -B -u chat_engine.py --motor "$m" --models "$HOME/TrioIA/Modelos" """.replace(
            "env OMP_WAIT_POLICY", f"env SOMAR_CONTEXT={int(context)} OMP_WAIT_POLICY"
        )
        + shlex.join(argv)
        + """
}
exec_cmd
"""
    )


def open_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Session:
    def __init__(self, hosts, emit, context=256, adaptive=True):
        if (
            type(context) is not int
            or context not in (256, 1024, 2048)
            or type(adaptive) is not bool
        ):
            raise ValueError("Opções inválidas.")
        self.context, self.adaptive = context, adaptive
        self.hosts = hosts
        self.emit = emit
        self.cfg = profile()
        self.worker = self.ps = self.ssh = None
        self.closing = False
        self.clean = False
        self.lock = threading.Lock()

    def send(self, op, **fields):
        with self.lock:
            if not self.ssh or self.ssh.poll() is not None:
                return
            try:
                self.ssh.stdin.write((json.dumps(dict(op=op, **fields)) + "\n").encode())
                self.ssh.stdin.flush()
            except (OSError, ValueError):
                pass

    def close(self):
        self.closing = True
        self.send("exit")

    def _server(self, folder):
        self.emit({"status": "Preparando o auxiliar do Windows Server…"})
        pkg, digest = package(folder)
        if self.closing:
            raise InterruptedError()
        args = [
            os.path.join(
                os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
            ),
            "-NoLogo",
            "-NoProfile",
            "-File",
            str(RESEARCH / "chat_server.ps1"),
            "-Address",
            self.cfg["server"],
            "-User",
            self.cfg["user"],
            "-Coordinator",
            self.cfg["linux"],
            "-Package",
            str(pkg),
            "-Digest",
            digest,
        ]
        self.emit({"status": "Autorize o Windows Server na janela de credenciais."})
        self.ps = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=QUIET,
        )
        detail = []
        for line in self.ps.stdout:
            if line.startswith(b"SERVER_READY"):
                return
            detail.append(line.decode("utf-8", errors="replace").strip())
            if line.startswith(b"SERVER_ERROR"):
                break
        raise RuntimeError("O Windows Server não iniciou. " + " ".join(detail)[:260])

    def _local(self, folder, port):
        if self.ps:
            self.ps.stdin.write(b"CONNECT\r\n")
            self.ps.stdin.flush()
        time.sleep(0.35)
        dest = self.cfg["linux"] if self.hosts == 3 else "127.0.0.1"
        args = [
            str(PYTHON),
            "-B",
            "-u",
            str(RESEARCH / "chat_engine.py"),
            "--worker",
            dest,
            "--port",
            str(port),
            "--session",
            str(folder),
            "--motor",
            str(HOME),
        ]
        self.worker = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=QUIET,
            env={
                **os.environ,
                "TMP": str(folder),
                "TEMP": str(folder),
                "OMP_WAIT_POLICY": "PASSIVE",
                "KMP_BLOCKTIME": "0",
            },
        )

    def _connect(self, folder):
        if available_windows() < 4090:
            raise MemoryError(
                "Este PC precisa de pelo menos 4.090 MiB de RAM disponível. Feche aplicativos e tente novamente."
            )
        data = archive()
        args = [
            "ssh.exe",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=12",
            "-o",
            "ServerAliveCountMax=3",
        ]
        port = 49327
        if self.hosts == 2:
            port = open_port()
            args += ["-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:49327"]
        args += [self.cfg["ssh"], remote_command(len(data), self.cfg, self.hosts, self.context)]
        self.emit({"status": "Conectando ao Linux por SSH…"})
        self.ssh = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=QUIET,
        )
        self.ssh.stdin.write(data)
        self.ssh.stdin.flush()
        error = None
        for raw in self.ssh.stdout:
            try:
                ev = json.loads(raw)
            except (ValueError, UnicodeError):
                continue
            if "certificate" in ev:
                (folder / "session.pem").write_text(ev["certificate"], encoding="ascii")
                (folder / "auth").write_text(ev["auth"], encoding="ascii")
                if self.hosts == 3:
                    self._server(folder)
                if self.closing:
                    break
                self.emit({"status": "Estabelecendo as conexões protegidas…"})
                self.send("ready")
            elif "connect" in ev:
                self._local(folder, port)
            elif "error" in ev:
                error = ev["error"]
            else:
                self.emit(ev)
        if not self.closing:
            raise RuntimeError(
                error
                or "O coordenador parou. Confira acesso SSH, memória e disponibilidade dos computadores."
            )

    def run(self):
        with tempfile.TemporaryDirectory(prefix="somar-chat-") as tmp:
            try:
                self._connect(Path(tmp))
            except InterruptedError:
                pass
            except (
                OSError,
                RuntimeError,
                ValueError,
                MemoryError,
                subprocess.SubprocessError,
                zipfile.BadZipFile,
            ) as exc:
                self.emit({"error": str(exc)})
            finally:
                self.send("exit")
                for p in (self.ssh, self.worker, self.ps):
                    if p is None:
                        continue
                    if p.stdin:
                        try:
                            p.stdin.close()
                        except OSError:
                            pass
                    try:
                        p.wait(timeout=65)
                    except subprocess.TimeoutExpired:
                        p.terminate()
                        p.wait()
                    if p is self.ps:
                        self.clean = b"SERVER_CLEAN" in p.stdout.read()
                    p.stdout.close()
        self.emit({"ended": True, "remote_clean": self.clean if self.ps else None})
