"""Local control process. Browser is optional after launch. No LAN HTTP listener."""

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chat_session import Session
from matrix_decode import memory
from mesh_chat import MODES, MeshSession


class Panel:
    def __init__(self):
        self.lock = threading.RLock()
        self.session = None
        self.pending = ""  # Kept out of the JSON returned to the browser.
        self.last = time.monotonic()
        self.state = {
            "mode": "idle",
            "messages": [],
            "info": "Escolha o coordenador para iniciar.",
            "tokens": 0,
            "profile": 7,
        }
        self.closing = False

    def update(self, event):
        with self.lock:
            d = self.state
            if "error" in event:
                self.pending = ""
                d["thinking"] = False
                d["error"] = event["error"]
            if "ended" in event:
                self.session = None
                self.pending = ""
                d.update(
                    mode="idle", info="Sessão encerrada.", thinking=False, sensors={}
                )
                if event.get("remote_clean") is False:
                    d["error"] = "Confira a limpeza do Windows Server."
                return
            if d["mode"] == "closing":
                return
            if "sensors" in event:
                d["sensors"] = event["sensors"]
            if "status" in event:
                d["info"] = event["status"]
            if "temp" in event:
                d["temp"] = event["temp"]
            if "plans" in event:
                d["plans"] = event["plans"]
            if "role" in event:
                d["role"] = event["role"]
            if "ready" in event:
                d.update(mode="ready", info="Pronto para conversar.")
            if "prompt" in event and d.get("thinking"):
                d.update(info="Lendo a pergunta…", reuse=event["reuse"], tokens=0)
            if "first" in event and d.get("thinking"):
                d["info"] = "Preparando a resposta…"
            if "answer" in event and d.get("thinking"):
                self.pending = event["answer"]
                d["tokens"] = event.get("tokens", 0)
            if "finish" in event and d["mode"] == "busy":
                finish = event["finish"] if d["thinking"] else "interrompida"
                if finish in ("limite", "concluída"):
                    text = (
                        self.pending
                        if self.pending.strip()
                        else "O modelo não gerou texto."
                    )
                    d["messages"].append(["SOMAR", text])
                self.pending = ""
                note = "Limite atingido" if finish == "limite" else f"Resposta {finish}"
                d.update(
                    mode="ready",
                    thinking=False,
                    info=f"{note} em {event['elapsed']:.2f} s",
                    pauses=event.get("pauses", 0),
                )
            if "invalid" in event:
                self.pending = ""
                d.update(mode="ready", info=event["invalid"], thinking=False)
            if "balance" in event:
                d["balance"] = event["balance"]
            if "cooling" in event:
                d["info"] = "Pausa térmica" if event["cooling"] else "Retomando…"

    def action(self, body):
        with self.lock:
            self.last = time.monotonic()
            op = body.get("op")
            s = self.session
            d = self.state
            if op == "connect" and not self.closing and not s:
                mode = body.get("profile")
                if type(mode) != int or mode not in (*MODES, 2, 3):
                    raise ValueError("perfil")
                if mode != 2 and body.get("confirm") is not True:
                    raise ValueError("confirmação")
                ctx, adaptive = body.get("context", 256), body.get("adaptive", True)
                grouped = body.get("grouped", False)
                windowed = body.get("windowed", False)
                balanced = body.get("balanced", False)
                if mode in MODES:
                    s = MeshSession(
                        mode,
                        self.update,
                        ctx,
                        adaptive,
                        grouped=grouped,
                        windowed=windowed,
                        balanced=balanced,
                    )
                else:
                    s = Session(mode, self.update, ctx, adaptive)
                    grouped = windowed = balanced = False
                self.session = s
                d.clear()
                d.update(
                    profile=mode,
                    context=ctx,
                    adaptive=adaptive,
                    grouped=grouped,
                    windowed=windowed,
                    balanced=balanced,
                    messages=[],
                    mode="loading",
                    info="Conectando…",
                )
                threading.Thread(target=s.run, daemon=False).start()
            elif op == "ask" and s and d["mode"] == "ready":
                text = body.get("text", "")
                if not isinstance(text, str) or not text.strip() or len(text) > 4096:
                    raise ValueError("pergunta")
                limit = body.get("limit", 96)
                if type(limit) is not int or not 1 <= limit < d.get("context", 256):
                    raise ValueError("limite")
                self.pending = ""
                d.update(mode="busy", info="Pensando...", thinking=True, tokens=0)
                d["messages"] = d["messages"][-19:] + [["Você", text.strip()]]
                s.send("ask", text=text, limit=limit)
            elif op == "reset" and d["mode"] in ("ready", "idle"):
                d["messages"] = []
                if s:
                    s.send("reset")
            elif op == "stop" and s and d["mode"] == "busy" and d.get("thinking"):
                self.pending = ""
                d.update(thinking=False, info="Interrompendo…")
                s.send("stop")
            elif op in ("disconnect", "quit"):
                if op == "quit":
                    self.closing = True
                if s:
                    self.pending = ""
                    d.update(
                        mode="closing", info="Liberando participantes…", thinking=False
                    )
                    s.close()
            elif op != "state":
                raise ValueError("ação indisponível")
            return json.dumps(dict(d, free=memory()), ensure_ascii=False).encode()


class Local(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path not in (
            "/",
            "/ui.js",
        ):
            self.send_error(404)
            return
        page = self.path == "/"
        self.reply(
            "text/html" if page else "text/javascript",
            Path(__file__)
            .with_name("mesh_studio.html" if page else "mesh_studio.js")
            .read_bytes(),
        )

    def do_POST(self):
        if (
            self.path != "/action"
            or self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or not secrets.compare_digest(
                self.headers.get("X-Somar", "").encode(), self.server.token.encode()
            )
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 32768:
                raise ValueError("size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise TypeError("json")
            reply = self.server.panel.action(data)
        except (TypeError, ValueError, OSError, KeyError):
            self.send_error(400)
            return
        self.reply("application/json", reply)


def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Local)
    server.host = f"127.0.0.1:{server.server_port}"
    server.token = secrets.token_urlsafe(32)
    server.panel = Panel()
    server.timeout = 1
    return server


if __name__ == "__main__":
    import webbrowser

    with serve() as server:
        webbrowser.open(f"http://{server.host}/#{server.token}")
        while server.panel.session or (
            not server.panel.closing and time.monotonic() - server.panel.last < 900
        ):
            server.handle_request()
