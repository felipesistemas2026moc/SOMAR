"""SOMAR desktop client. The session exists only while connected."""

import ctypes
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from chat_session import HOME, Session
from mesh_chat import MODES, MeshSession

NAVY = "#101e34"
TEAL = "#057766"
MINT = "#64efd1"
INK = "#192c44"
GRAY = "#506780"
BG = "#f3f6fa"
PALE = "#9eb6cf"


def label(parent, text="", size=10, color=INK, bold=False, **kwargs):
    return tk.Label(
        parent,
        text=text,
        fg=color,
        bg=parent.cget("bg"),
        font=("Segoe UI", size, "bold" if bold else "normal"),
        bd=0,
        justify="left",
        anchor="w",
        **kwargs,
    )


def button(parent, text, action, bg=TEAL, fg="white", **kw):
    return tk.Button(
        parent,
        text=text,
        command=action,
        bg=bg,
        fg=fg,
        relief="flat",
        bd=0,
        cursor="hand2",
        padx=12,
        pady=9,
        activebackground="#23605f",
        activeforeground="white",
        disabledforeground="#94abba",
        font=("Segoe UI", 10, "bold"),
        **kw,
    )


class Chat:
    def __init__(self, root):
        self.root = root
        root.title("SOMAR   ·   Qwen 32B")
        root.configure(bg=BG)
        if (HOME / "somar.ico").exists():
            root.iconbitmap(str(HOME / "somar.ico"))
        width = min(1090, root.winfo_screenwidth() - 48)
        height = min(760, root.winfo_screenheight() - 96)
        root.geometry(
            f"{width}x{height}+{(root.winfo_screenwidth() - width) // 2}+{max(10, (root.winfo_screenheight() - height) // 2 - 24)}"
        )
        root.minsize(min(770, width), min(570, height))
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.events = queue.Queue()
        self.session = None
        self.state = "idle"
        self.exiting = False
        self.started = 0
        self.status = ""
        self.cold = False
        self.answer = ""
        self.thinking = False
        self.sensors = {}
        self.context = tk.StringVar(value="256")
        self.engine = tk.StringVar(value="Adaptativo")
        self.hosts = tk.IntVar(value=7 if (HOME / "timings.local.json").exists() else 3)
        self.limit = tk.StringVar(value="96")

        side = tk.Frame(root, bg=NAVY, width=246)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        brand = tk.Frame(side, bg=NAVY)
        brand.pack(fill="x", padx=18, pady=(23, 28))
        mark = tk.Canvas(brand, width=37, height=36, bg=NAVY, highlightthickness=0)
        mark.pack(side="left")
        for j, col in enumerate(("#267883", "#37b3a2", MINT)):
            y = 18 - 7 * j
            mark.create_polygon(1, y + 7, 17, y, 33, y + 7, 17, y + 14, fill=col)
        label(brand, "SOMAR", 17, "white", True).pack(side="left", padx=8)
        label(side, "COMPUTADORES", 9, PALE, True).pack(fill="x", padx=20, pady=(0, 10))
        self.choices = []
        for count, txt in [
            (7, "Automático"),
            (4, "Windows · i5"),
            (5, "Windows · Server"),
            (6, "Trio · i5"),
            (8, "Trio · Server"),
            (3, "Trio · Linux"),
            (2, "Dupla · Linux"),
        ]:
            b = tk.Radiobutton(
                side,
                text=txt,
                variable=self.hosts,
                value=count,
                command=self.describe,
                anchor="w",
                bg=NAVY,
                fg="white",
                font=("Segoe UI", 11, "bold"),
                cursor="hand2",
                selectcolor="#0b675e",
                activebackground="#233752",
                activeforeground="white",
                disabledforeground=PALE,
                relief="flat",
                bd=0,
                highlightthickness=0,
                padx=5,
                pady=4,
            )
            b.pack(fill="x", padx=13)
            self.choices.append(b)
        self.desc = label(side, size=10, color=PALE, wraplength=207)
        self.desc.pack(fill="x", padx=20, pady=(8, 12))
        self.connect = button(side, "Conectar", self.toggle, MINT, NAVY)
        self.connect.pack(fill="x", padx=20, pady=(0, 15))
        button(side, "+   Nova conversa", self.clear, "#253a54").pack(fill="x", padx=20)
        label(side, "Sessão privada  •  15 min ociosa", 9, PALE, wraplength=204).pack(
            side="bottom", padx=18, pady=18
        )
        self.network = label(side, "", 10, "#b9e8e2", wraplength=206)
        self.network.pack(fill="x", padx=20, pady=18)

        pane = tk.Frame(root, bg=BG)
        pane.pack(fill="both", expand=True, padx=24, pady=(18, 16))
        header = tk.Frame(pane, bg=BG)
        header.pack(fill="x")
        label(header, "Qwen2.5 32B", 18, INK, True).pack(side="left")
        self.led = label(header, "●   Desconectado", 10, GRAY, True)
        self.led.pack(side="right")
        options = tk.Frame(pane, bg=BG)
        options.pack(fill="x", pady=(5, 7))
        label(options, "IQ2_XXS    /    Contexto", 9, GRAY).pack(side="left")
        self.ctx_box = ttk.Combobox(
            options,
            width=6,
            state="readonly",
            values=["256", "1024", "2048"],
            textvariable=self.context,
        )
        self.ctx_box.pack(side="left", padx=7)
        label(options, "tokens      Motor", 9, GRAY).pack(side="left")
        self.engine_box = ttk.Combobox(
            options,
            width=13,
            state="readonly",
            values=[
                "Adaptativo",
                "Equilíbrio",
                "Lote 32 (beta)",
                "Janela ativa",
                "Original",
            ],
            textvariable=self.engine,
        )
        self.engine_box.pack(side="left", padx=7)
        self.engine_box.bind("<<ComboboxSelected>>", lambda _: self.describe())
        self.thermal = label(pane, "", 9, GRAY, wraplength=640)
        self.thermal.pack(fill="x", pady=(0, 3))
        self.line = label(pane, "", 10, TEAL, True, wraplength=550)
        self.line.pack(fill="x", pady=(0, 8))

        foot = tk.Frame(pane, bg=BG)
        foot.pack(fill="x", side="bottom", pady=(9, 0))
        label(foot, "Resposta máxima", 9, GRAY).pack(side="left")
        self.selector = ttk.Combobox(
            foot,
            state="readonly",
            width=5,
            values=["16", "32", "64", "96", "128", "160", "192", "256", "512", "1024"],
            textvariable=self.limit,
        )
        self.selector.pack(side="left", padx=7)
        label(foot, "tokens", 9, GRAY).pack(side="left")
        label(foot, "Shift + Enter para quebrar linha", 9, GRAY).pack(side="right")
        entry = tk.Frame(
            pane, bg="white", highlightbackground="#afc6d6", highlightthickness=1
        )
        entry.pack(side="bottom", fill="x", pady=(12, 0))
        self.send_button = button(entry, "Enviar  ↑", self.send, width=9)
        self.send_button.pack(side="right", padx=12)
        self.input = tk.Text(
            entry,
            height=3,
            wrap="word",
            undo=True,
            bg="white",
            fg=INK,
            font=("Segoe UI", 11),
            insertbackground=TEAL,
            bd=0,
            highlightthickness=0,
            padx=14,
            pady=10,
        )
        self.input.pack(side="left", fill="both", expand=True)
        self.input.bind("<Return>", self.enter)
        root.bind("<Escape>", lambda ev: self.stop())
        chat = tk.Frame(
            pane, bg="white", highlightbackground="#dfe6f0", highlightthickness=1
        )
        chat.pack(fill="both", expand=True)
        bar = ttk.Scrollbar(chat)
        bar.pack(side="right", fill="y")
        self.view = tk.Text(
            chat,
            bg="white",
            fg=INK,
            wrap="word",
            font=("Segoe UI", 11),
            bd=0,
            padx=22,
            pady=16,
            state="disabled",
            highlightthickness=0,
            yscrollcommand=bar.set,
            cursor="arrow",
            spacing2=3,
        )
        bar.config(command=self.view.yview)
        self.view.pack(fill="both", expand=True)
        for key, col in [("me", "#315db5"), ("ai", TEAL), ("warn", "#a43b29")]:
            self.view.tag_configure(
                key,
                font=("Segoe UI", 10, "bold"),
                foreground=col,
                spacing1=12,
                spacing3=5,
            )
        self.view.tag_configure(
            "info", foreground=GRAY, font=("Segoe UI", 10), spacing1=6, spacing3=5
        )
        self.view.tag_configure(
            "title",
            foreground=INK,
            font=("Segoe UI", 16, "bold"),
            spacing1=20,
            spacing3=9,
        )
        self.describe()
        self.view.tag_configure(
            "thinking",
            foreground=TEAL,
            font=("Segoe UI", 11, "italic"),
            spacing1=4,
            spacing3=6,
        )
        self.context.trace_add("write", self.offers)
        self.offers()
        self.welcome()
        self.mode("idle", "Escolha um perfil e clique em Conectar.")
        self.input.focus_set()
        root.after(90, self.poll)

    def offers(self, *_):
        values = [
            n
            for n in (16, 32, 64, 96, 128, 160, 192, 256, 512, 1024)
            if n < int(self.context.get())
        ]
        self.selector.config(values=values)
        if int(self.limit.get()) not in values:
            self.limit.set("96")

    def waiting(self, active):
        self.thinking = active
        spans = self.view.tag_ranges("thinking")
        if spans:
            self.view.config(state="normal")
            self.view.delete(*spans)
            self.view.config(state="disabled")
        if active:
            self.write("Pensando...\n", "thinking")

    def describe(self):
        self.engine_box.config(
            state="readonly" if self.hosts.get() in MODES else "disabled"
        )
        if self.hosts.get() in MODES:
            options = ["Adaptativo", "Lote 32 (beta)", "Janela ativa", "Original"]
            if self.hosts.get() in (5, 7):
                options.insert(1, "Equilíbrio")
            elif self.engine.get() == "Equilíbrio":
                self.engine.set("Adaptativo")
            self.engine_box.configure(values=options)
            notice = (
                "\nLê até 32 tokens por vez. Pode alterar a resposta."
                if self.engine.get() == "Lote 32 (beta)"
                else ""
            )
            if self.engine.get() == "Equilíbrio":
                notice = (
                    "\nServer coordena. Até 54 blocos por PC. Pode alterar a resposta."
                )
            if self.engine.get() == "Janela ativa":
                notice = "\nIgnora posições vazias se houver RAM. Preserva o contexto."
            self.desc.config(
                text=MODES[self.hosts.get()] + notice + "\nAutorize no Windows."
            )
            return
        self.desc.config(
            text=(
                "i5 + Linux + Windows Server\nRequer autorização na janela do Windows."
                if self.hosts.get() == 3
                else "i5 + Linux\nUsa a conexão SSH já configurada, sem o terceiro PC."
            )
        )

    def write(self, text, style=None):
        self.view.config(state="normal")
        self.view.insert("end", text, style or ())
        self.view.see("end")
        self.view.config(state="disabled")

    def welcome(self):
        self.view.config(state="normal")
        self.view.delete("1.0", "end")
        self.view.config(state="disabled")
        self.write("Converse com o Qwen na sua rede\n", "title")
        self.write(
            "Os computadores dividem os cálculos de uma única resposta. Com os pesos em cache, os perfis Windows podem funcionar sem o Linux.\n\n"
        )
        self.write("Experimente perguntar\n", "ai")
        self.write(
            "Como a memória cache ajuda um processador? Explique em três frases.\n"
        )
        self.write(
            "\nContextos maiores usam mais RAM. A proteção térmica depende de sensores disponíveis. As mensagens ficam na memória da sessão. Evite dados sigilosos.\n",
            "info",
        )

    def mode(self, state, status):
        self.answer = ""
        self.waiting(state == "busy")
        self.ctx_box.config(state="readonly" if state == "idle" else "disabled")
        self.engine_box.config(
            state="readonly"
            if state == "idle" and self.hosts.get() in MODES
            else "disabled"
        )
        if state == "idle":
            self.thermal.config(text="")
            self.sensors.clear()
            self.temperature = None
        self.state = state
        self.status = status
        self.started = time.monotonic()
        self.line.config(text=status)
        self.led.config(
            text="●   "
            + {
                "idle": "Desconectado",
                "loading": "Conectando",
                "ready": "Online",
                "busy": "Respondendo",
                "closing": "Encerrando",
            }[state],
            fg=TEAL if state in ("ready", "busy") else GRAY,
        )
        for option in self.choices:
            option.config(state="normal" if state == "idle" else "disabled")
        self.connect.config(
            text="Conectar" if state == "idle" else "Desconectar",
            state="disabled" if state == "closing" else "normal",
        )
        self.send_button.config(
            text="Parar" if state == "busy" else "Enviar  ↑",
            state="normal" if state in ("busy", "ready") else "disabled",
        )
        if state == "ready":
            self.input.focus_set()

    def toggle(self):
        if self.session:
            self.mode("closing", "Liberando os recursos nos participantes…")
            self.session.close()
            return
        hosts = self.hosts.get()
        if hosts in MODES and not messagebox.askokcancel(
            "SOMAR · sessão de teste",
            "Iniciar esta sessão com o Windows Server?\n\nO SOMAR usa uma regra temporária TCP 49328 no servidor apenas para este PC e o auxiliar da sessão. A regra será removida ao encerrar. O carregamento inicial pode copiar pesos do Linux para os caches locais."
            + (
                "\n\nO Linux libera TCP 49327 só para o Server durante a conexão direta."
                if hosts == 8
                else ""
            )
            + (
                "\n\nEquilíbrio pode guardar mais 1,56 GB do Qwen neste PC. "
                "A divisão pode mudar a resposta."
                if self.engine.get() == "Equilíbrio"
                else ""
            )
            + "\n\nAutorize somente na janela do Windows.",
            parent=self.root,
        ):
            return
        if hosts == 3 and not messagebox.askokcancel(
            "SOMAR · teste com três PCs",
            "Usar o i5, o Linux e o Windows Server nesta sessão?\n\nO teste libera a porta TCP 49327 no Linux somente para os dois Windows durante a conexão e remove as regras logo em seguida. Autorize o servidor na janela local do Windows.\n\nO modo de dois PCs usa apenas SSH.",
            parent=self.root,
        ):
            return
        try:
            args = (hosts, self.events.put, int(self.context.get()))
            if hosts in MODES:
                self.session = MeshSession(
                    *args,
                    adaptive=self.engine.get() in ("Adaptativo", "Lote 32 (beta)"),
                    windowed=self.engine.get() == "Janela ativa",
                    balanced=self.engine.get() == "Equilíbrio",
                    grouped=self.engine.get() == "Lote 32 (beta)",
                )
            else:
                self.session = Session(*args)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Perfil indisponível", str(exc), parent=self.root)
            return
        self.welcome()
        self.mode("loading", "Conectando…")
        threading.Thread(target=self.session.run, daemon=False).start()

    def clear(self):
        if self.state not in ("ready", "idle"):
            return
        self.welcome()
        self.input.delete("1.0", "end")
        self.input.edit_reset()
        if self.session:
            self.session.send("reset")
            self.status = "Contexto limpo. Escreva uma pergunta."

    def enter(self, ev):
        if ev.state & 1:
            return None
        if self.state == "ready":
            self.send()
        return "break"

    def stop(self):
        if self.state == "busy" and self.thinking:
            self.answer = ""
            self.waiting(False)
            self.led.config(text="●   Interrompendo")
            self.session.send("stop")
            self.send_button.config(state="disabled")
            self.status = "Interrompendo…"

    def send(self):
        if self.state == "busy":
            self.stop()
            return
        if self.state != "ready":
            return
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        if len(text) > 4096:
            messagebox.showinfo(
                "Entrada longa",
                "Reduza a pergunta para até 4.096 caracteres.",
                parent=self.root,
            )
            return
        self.last = text
        self.input.delete("1.0", "end")
        self.write("\nVOCÊ\n", "me")
        self.write(text + "\n")
        self.reuse = 0
        self.mode("busy", "Processando a pergunta…")
        self.led.config(text="●   Processando")
        self.session.send("ask", text=text, limit=int(self.limit.get()))

    def receive(self, d):
        if "error" in d:
            self.answer = ""
            self.waiting(False)
            self.write("\n" + d["error"] + "\n", "warn")
        if "ended" in d:
            self.session = None
            self.cold = False
            self.network.config(text="")
            self.mode("idle", "Sessão encerrada. Conecte para conversar.")
            if d.get("remote_clean") is False:
                self.write(
                    "Não foi possível confirmar a limpeza do auxiliar do Windows Server.\n",
                    "warn",
                )
            if self.exiting:
                self.root.destroy()
            return
        if self.state == "closing":
            return
        if "status" in d:
            self.status = d["status"]
        if "sensors" in d:
            self.sensors = dict(d["sensors"])
            self.thermal.config(
                text="     ·     ".join(
                    f"{name}  {value:.0f} °C" if value > 0 else f"{name}  sem leitura"
                    for name, value in self.sensors.items()
                )
            )
        if "role" in d:
            self.network.config(
                text={
                    "W": "Coordenação no i5",
                    "S": "Coordenação no servidor",
                    "T": "i5 + servidor + Linux",
                    "R": "Servidor + i5 + Linux",
                }[d["role"]]
            )
        if "plans" in d:
            summary = "  ·  ".join(f"{k} {v['threads']}" for k, v in d["plans"].items())
            if d["plans"].get("i5", {}).get("blocks"):
                plan = d["plans"]
                summary += f"\nBlocos FFN    {plan['i5']['blocks']} / {plan['Server']['blocks']}"
            self.network.config(
                text=self.network.cget("text").split("\n")[0]
                + "\nThreads    "
                + summary
            )
        if "balance" in d:
            self.network.config(
                text=f"Linux · {d['balance']['used']} operações\n{d['balance']['skipped']} em reserva"
            )
        if "profile" in d:
            self.network.config(
                text=(
                    f"Linux   •   {d['available']:,} MiB livres\n"
                    + (
                        f"AVX2   •   {d['pack']}/64 camadas\nServidor   •   64/64 camadas"
                        if d["profile"] == "LWS"
                        else "Dupla   •   GGML nativo"
                    )
                )
            )
        if "temp" in d:
            self.temperature = d["temp"]
        if "cooling" in d:
            self.cold = d["cooling"]
        if "ready" in d:
            self.mode("ready", "Pronto. Digite a pergunta e pressione Enter.")
        if "prompt" in d and self.thinking:
            self.prompt = d["prompt"]
            self.reuse = d["reuse"]
            if d["dropped"]:
                self.waiting(False)
                self.write(
                    "As mensagens mais antigas saíram do contexto para caber a resposta.\n",
                    "info",
                )
                self.waiting(True)
            self.status = f"Lendo {self.prompt} tokens   ·   {self.reuse} reutilizados"
        if "position" in d and self.thinking:
            self.status = (
                f"Lendo a pergunta   ·   {d['position']} de {self.prompt} tokens"
            )
        if "first" in d and self.thinking:
            self.first = d["first"]
            self.status = "Preparando a resposta…"
        if "answer" in d and self.thinking:
            # Older coordinators send cumulative text before the finish event.
            self.answer = d["answer"]
        if "invalid" in d:
            self.write(d["invalid"] + "\n", "warn")
            if not self.input.get("1.0", "end").strip():
                self.input.insert("1.0", self.last)
            self.mode("ready", "Ajuste a pergunta ou a reserva de resposta.")
        if "finish" in d and self.state == "busy":
            finish = d["finish"] if self.thinking else "interrompida"
            self.waiting(False)
            start = self.view.index("end-1c")
            if finish in ("limite", "concluída"):
                self.write("SOMAR   /   QWEN 32B\n", "ai")
                self.write(
                    self.answer if self.answer.strip() else "O modelo não gerou texto."
                )
            note = {
                "limite": "Limite atingido",
                "interrompida": "Interrompida",
                "concluída": "Concluída",
            }[finish]
            info = f"{note}  ·  {d['elapsed']:.1f} s"
            if "tokens" in d:
                info += f"  ·  {d['tokens']} tokens  ·  {self.reuse} reutilizados  ·  {d['pauses']:.1f} s de pausa"
            self.write("\n" + info + "\n", "info")
            self.mode("ready", "Pronto para a próxima pergunta.")
            self.view.yview(start)

    def poll(self):
        while not self.events.empty():
            self.receive(self.events.get_nowait())
            if self.exiting and not self.session:
                return
        status = self.status
        if self.thinking:
            self.view.tag_configure(
                "thinking",
                foreground=TEAL if int(time.monotonic() * 2) % 2 else "#447d78",
            )
        if self.cold and self.state != "closing":
            status = "Pausa térmica no Linux   ·   retomada automática a 56 °C"
        if self.state in ("busy", "loading"):
            status += f"   ·   {int(time.monotonic() - self.started)} s"
        if (
            not self.sensors
            and getattr(self, "temperature", None) is not None
            and self.state in ("busy", "ready")
        ):
            status += f"   ·   {self.temperature:.0f} °C"
        self.line.config(text=status)
        self.root.after(90, self.poll)

    def quit(self):
        if self.session:
            self.exiting = True
            if self.state != "closing":
                self.toggle()
        else:
            self.root.destroy()


if __name__ == "__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    app = tk.Tk()
    if not (HOME / "profile.local.json").is_file():
        from mesh_config import edit

        app.withdraw()
        edit(app)
        app.deiconify()
    Chat(app)
    app.mainloop()
