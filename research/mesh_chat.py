"""Local chat controller, separated from UI and from PowerShell credentials."""

import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from cache_lab import log
from chat_engine import CTX, Control, Dialog, qwen
from chat_session import HOME, PYTHON, QUIET, RESEARCH, Session, profile
from matrix_link import send
from mesh_client import ensure, open_link, optional, prepare
from mesh_direct import linux_ticket
from mesh_launch import CACHE, acquire
from mesh_node import (
    Assistant,
    Coordinator,
    Link,
    Motor,
    ServerCoordinator,
    memory,
    model,
    threads,
)
from mesh_thermal import temperatures

MODES = {
    4: "i5 coordena · dois Windows",
    5: "Servidor coordena · dois Windows",
    6: "i5 coordena · Linux adaptativo",
    7: "Automático · Windows",
    8: "Servidor coordena · Linux adaptativo",
}


def select(history, available):
    rows = []
    for name in ("W", "S"):
        val = history.get(name, {})
        if (
            val.get("runs", 0) >= 2
            and val.get("consistent") is True
            and val.get("seconds", 0) > 0
            and available >= val.get("minimum", 3500)
        ):
            rows.append((val["seconds"], name))
    return min(rows)[1] if rows else "W"


def resolve(choice, free):
    if choice != 7:
        return {4: "W", 5: "S", 6: "T", 8: "R"}[choice]
    path = HOME / "timings.local.json"
    return select(json.loads(path.read_text()) if path.is_file() else {}, free)


def talk(s, role, path, cut, control, trial=None):
    m = Motor(HOME, 6, "haswell")
    threads(m, 6)
    qwen.CTX = CTX
    v = qwen.Vocabulario(SimpleNamespace(motor=HOME, modelo=path))
    if role == "R":
        log(status="Preparando o canal direto entre o Server e o Linux…")
    with (
        linux_ticket(profile()) if role == "R" else nullcontext(None) as ticket,
        optional(role == "T") as extra,
    ):
        payload = str(cut).encode() + (b"\n" + ticket if ticket else b"")
        balanced = os.getenv("SOMAR_BALANCE") == "1"
        if balanced:
            from mesh_balance import supplemental

            if role != "S" or cut != 32:
                raise ValueError("Perfil incompatível com Equilíbrio.")
            extra_path = supplemental(s, CACHE, memory(), log, control.check)
        send(s, {"S": b"A", "R": b"J"}.get(role, role.encode()), payload)
        log(status="Verificando as projeções e preparando os pesos na RAM…")
        if role in ("S", "R"):
            engine = ServerCoordinator(
                s,
                Assistant(m, path, 0, cut, 0, relay=extra[0] if extra else None),
                control,
            )
        else:
            peer = Link(s)
            engine = Coordinator(
                m,
                HOME,
                model(path, m),
                [peer, *extra],
                (0, cut),
                0,
                18 if extra else 0,
                control,
            )
        last = [0.0]

        def report(data):
            if time.monotonic() - last[0] > 1:
                last[0] = time.monotonic()
                log(sensors=data)

        engine.grouped = os.environ.get("SOMAR_PREFILL") == "32"
        windowed = os.environ.get("SOMAR_WINDOW") == "1"
        if balanced:
            from mesh_balance import activate, tune

            if (
                role != "S"
                or engine.grouped
                or windowed
                or os.getenv("SOMAR_ADAPTIVE") == "1"
            ):
                raise ValueError(
                    "Equilíbrio requer o servidor Windows e pesos originais."
                )
            engine.configure(False, False, trim=False)
            folder = Path(os.environ["LOCALAPPDATA"]) / "SOMAR" / "calibration"
            width = tune(engine, v, folder, CTX, log)
            engine.configure(False, False, trim=True)
            engine.set_width(width)
            used = activate(engine, extra_path, log)
            engine.plans["i5"]["blocks"] = used
            engine.plans["Server"]["blocks"] = 108 - used
            windowed = True
        elif windowed:
            if engine.grouped:
                raise ValueError("Escolha apenas uma otimização.")
            if role in ("S", "R"):
                engine.configure(False, role == "R", trim=True)
            else:
                engine.trim = True
        if role in ("S", "R"):
            engine.report = report
            pulse = engine.heartbeat
            log(plans=engine.plans)
            log(sensors=engine.sensors())
        else:
            log(plans={"i5": engine.plan.stats, "Server": peer.inspect()})

            def notify():
                report(
                    {
                        **temperatures(
                            "i5", engine.cool.temp(), engine.cool.sensor.zone()
                        ),
                        **temperatures("Server", peer.temp, peer.zone),
                        **({"Linux": extra[0].temp} if extra else {}),
                    }
                )

            def pulse():
                for remote in engine.peers:
                    remote.check()
                notify()

            engine.report = notify
            notify()
        dialog = Dialog(engine, "LW", v, control)
        log(ready=True, role=role)
        try:
            if trial is not None:
                trial(engine, v, control)
                return
            while True:
                cmd = control.next(pulse=pulse)
                if cmd.get("op") == "reset":
                    dialog.reset()
                    log(reset=True)
                elif cmd.get("op") == "ask":
                    try:
                        dialog.ask(cmd.get("text"), cmd.get("limit"))
                    except ValueError as e:
                        log(invalid=str(e))
                    else:
                        if windowed and dialog.previous:
                            span = (
                                engine.inspect()["decode_span"]
                                if role in ("S", "R")
                                else engine.span
                            )
                            log(
                                status=f"Último passo de atenção · {span} de {CTX} posições."
                            )
                    if role == "T":
                        log(balance=vars(engine.balance), temp=extra[-1].temp)
                    elif extra:
                        log(temp=extra[-1].temp)
                else:
                    raise ValueError("comando")
        finally:
            try:
                send(s, b"Q", b"")
            finally:
                if balanced and hasattr(engine, "partition"):
                    engine.partition.close()
                    engine.partition.supplement.close()
                v.fechar()


def authorize(ps, folder, ctl):
    # Until we send "connect", this process can only display a local prompt.
    deadline = time.monotonic() + 300
    try:
        while not (folder / "prompt.done").is_file():
            ctl.check()
            if ps.poll() is not None:
                raise RuntimeError("Autorização do Windows cancelada ou indisponível.")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "A janela de autorização expirou após 5 minutos. Reconecte."
                )
            time.sleep(0.1)
        ctl.check()
    except BaseException:
        if ps.poll() is None:
            ps.terminate()
        raise
    ps.stdin.write(b"connect\n")
    ps.stdin.flush()


def main(choice):
    cfg = profile()
    ctl = Control()
    if memory() < 3400:
        raise MemoryError("Libere ao menos 3.400 MiB neste PC.")
    role = (
        "S"
        if os.getenv("SOMAR_BALANCE") == "1" and choice in (5, 7)
        else resolve(choice, memory())
    )
    cut = 32 if role in ("S", "R") else 18
    if cut == 32 and memory() < 3650:
        raise MemoryError("O auxiliar i5 precisa de 3.650 MiB para a divisão 32/76.")
    log(status="Verificando a partição do i5…", role=role)
    path = acquire(0, cut, cut == 18, check=ctl.check)
    ctl.check()

    def phase(**event):
        ctl.check()
        log(**event)

    with tempfile.TemporaryDirectory(prefix="somar-mesh-") as folder:
        folder = Path(folder)
        prepare(folder, cfg, emit=phase)
        ctl.check()
        log(status="Autorize o Windows Server na janela do Windows em até 5 minutos.")
        ps = subprocess.Popen(
            [
                str(
                    Path(os.environ["SystemRoot"])
                    / "System32/WindowsPowerShell/v1.0/powershell.exe"
                ),
                "-NoLogo",
                "-NoProfile",
                "-File",
                str(RESEARCH / "mesh_server.ps1"),
                "-Work",
                str(folder),
                "-WaitForClient",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=QUIET,
        )
        authorized = False
        try:
            authorize(ps, folder, ctl)
            authorized = True
            log(status="Conectando ao auxiliar do Windows Server…")
            with open_link(folder, cfg, ps) as s:
                ctl.check()
                log(status="Conferindo os pesos no Windows Server…")
                ensure(s, cfg)
                ctl.check()
                log(status="Preparando as 64 camadas…")
                talk(s, role, path, cut, ctl)
        finally:
            # Let PowerShell remove its scoped rule and session before returning.
            out, _ = ps.communicate()
            if authorized:
                log(clean=b"SERVER_CLEAN" in out and b"FIREWALL_RESTORED" in out)


class MeshSession(Session):
    def __init__(
        self,
        hosts,
        emit,
        context=256,
        adaptive=True,
        *,
        grouped=False,
        windowed=False,
        balanced=False,
    ):
        if type(balanced) is not bool or (
            balanced and (adaptive or grouped or windowed or hosts not in (5, 7))
        ):
            raise ValueError(
                "Equilíbrio requer Automático ou Windows · Server, sem outros modos."
            )
        if type(grouped) is not bool or (
            grouped and (not adaptive or hosts not in MODES)
        ):
            raise ValueError("O lote requer um perfil Matrix adaptativo.")
        if type(windowed) is not bool or (
            windowed and (adaptive or grouped or hosts not in MODES)
        ):
            raise ValueError(
                "Use a janela ativa separadamente do lote e do motor adaptativo."
            )
        super().__init__(hosts, emit, context, adaptive)
        self.grouped = grouped
        self.windowed = windowed
        self.balanced = balanced

    def run(self):
        clean = None
        try:
            self.ssh = subprocess.Popen(
                [
                    str(PYTHON),
                    "-B",
                    "-u",
                    str(RESEARCH / "mesh_chat.py"),
                    str(self.hosts),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=QUIET,
                env={
                    **os.environ,
                    "SOMAR_CONTEXT": str(self.context),
                    "SOMAR_ADAPTIVE": "1" if self.adaptive else "0",
                    "SOMAR_PREFILL": "32" if self.grouped else "1",
                    "SOMAR_WINDOW": "1" if self.windowed else "0",
                    "SOMAR_BALANCE": "1" if self.balanced else "0",
                    "OMP_WAIT_POLICY": "PASSIVE",
                    "KMP_BLOCKTIME": "0",
                    "PYTHONIOENCODING": "utf-8",
                },
            )
            if self.closing:
                self.send("exit")
            for line in self.ssh.stdout:
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if "clean" in event:
                    clean = event["clean"]
                self.emit(event)
            if self.ssh.wait() != 0:
                self.emit(
                    {
                        "error": "O processo terminou inesperadamente. Confira a RAM e a sessão do servidor."
                    }
                )
        except OSError as exc:
            self.emit({"error": str(exc)})
        finally:
            if self.ssh:
                self.ssh.stdin.close()
                self.ssh.stdout.close()
            self.emit({"ended": True, "remote_clean": clean})


if __name__ == "__main__":
    try:
        main(int(sys.argv[1]))
    except EOFError:
        pass
    except (
        ValueError,
        OSError,
        RuntimeError,
        MemoryError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        log(error=str(exc) or type(exc).__name__)
