"""One pinned, temporary TLS stream from Windows Server to the Linux FFN worker."""

import ipaddress
import json
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from matrix_link import connect, recv, send, tls_server


def private(addr):
    v = ipaddress.IPv4Address(addr)
    if not v.is_private or v.is_loopback or v.is_unspecified:
        raise ValueError("private network")
    return str(v)


def serve(ip, server, iface, worker):
    from cache_decode import Pipes
    from chat_engine import admission

    folder = Path.cwd()
    ip, server = private(ip), private(server)
    subprocess.run(
        [
            "openssl",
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
            "subjectAltName=IP:" + ip,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
        check=True,
    )
    secret = secrets.token_hex(32)
    (folder / "auth").write_text(secret)
    packet = json.dumps([ip, (folder / "session.pem").read_text(), secret]).encode()
    wire = Pipes(sys.stdin.buffer, sys.stdout.buffer)
    cfg = SimpleNamespace(
        temporary=True, hosts=3, one_peer=True, interface=iface, peers=[server], listen=ip
    )
    # Defer SSH hangup until admission has removed the scoped rule.
    dying = []
    saved = {
        sig: signal.signal(sig, lambda *_: dying.append(True))
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
    }
    peer = None
    try:
        with admission(cfg):
            send(wire, b"L", packet)
            peer = tls_server(ip, 49327, [server], folder, timeout=32)[0]
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)
    with peer:
        if dying:
            return
        peer.settimeout(1100)
        worker.run(peer)


def dial(data):
    ip, cert, auth = json.loads(data)
    if len(bytes.fromhex(auth)) != 32 or len(cert) > 8192:
        raise ValueError("session")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        folder = Path(tmp)
        (folder / "session.pem").write_text(cert, encoding="ascii")
        (folder / "auth").write_text(auth, encoding="ascii")
        for retry in range(10):
            try:
                peer = connect(private(ip), 49327, folder)
                peer.settimeout(1100)
                return peer
            except ConnectionRefusedError:
                if retry == 9:
                    raise
                time.sleep(0.15)


@contextmanager
def linux_ticket(cfg):
    from cache_decode import Pipes
    from chat_session import RESEARCH
    from mesh_launch import remote

    p = remote(
        "mesh_node.py",
        [90, 108, 4, cfg["linux"], cfg["server"], cfg["interface"], "direct"],
        [RESEARCH / "native_step.py", RESEARCH / "mesh_node.py"],
    )
    try:
        try:
            blob = recv(Pipes(p.stdout, p.stdin), b"L")[1]
        except (EOFError, ValueError) as exc:
            raise RuntimeError(
                "O Linux não preparou o canal direto. Verifique a porta 49327, o UFW e a RAM."
            ) from exc
        if json.loads(blob)[0] != cfg["linux"]:
            raise ValueError("endereço do Linux")
        yield blob
    finally:
        p.stdin.close()
        try:
            # The timed accept and firewall cleanup run even after a failed dial.
            if p.wait(60) and sys.exc_info()[0] is None:
                raise RuntimeError("Confira a sessão do Linux e a remoção da regra 49327.")
        finally:
            p.stdout.close()
