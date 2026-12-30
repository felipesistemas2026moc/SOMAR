"""Profile editor. Stores addresses only. Windows opens a separate credential prompt."""

import ipaddress
import json
import re
import tkinter as tk
from tkinter import messagebox, ttk

from chat_install import HOME


def validate(opts):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", opts["ssh"]):
        raise ValueError("Alias SSH inválido.")
    if not opts["interface"].isalnum() or not opts["user"] or opts["user"].startswith("-"):
        raise ValueError("Confira o usuário e a interface.")
    ips = [ipaddress.IPv4Address(opts[n]) for n in ("local", "linux", "server")]
    if len(set(ips)) != 3 or any(
        not any(
            ip in ipaddress.ip_network(net)
            for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        )
        for ip in ips
    ):
        raise ValueError("Informe três endereços IPv4 privados diferentes.")


def edit(root):
    path = HOME / "profile.local.json"
    opts = json.loads(path.read_text()) if path.is_file() else {}
    win = tk.Toplevel(root)
    win.title("SOMAR · Perfil privado")
    box = ttk.Frame(win, padding=22)
    box.pack()
    ttk.Label(box, text="Participantes da rede", font=("Segoe UI", 15, "bold")).grid(
        row=0, columnspan=2, sticky="w", pady=10
    )
    fields = {}
    for row, (key, label) in enumerate(
        [
            ("local", "IPv4 deste PC"),
            ("server", "IPv4 do Windows Server"),
            ("user", "Usuário do Windows Server"),
            ("linux", "IPv4 do Linux"),
            ("interface", "Interface do Linux"),
            ("ssh", "Alias SSH já configurado"),
        ],
        1,
    ):
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=6)
        fields[key] = f = ttk.Entry(box, width=32)
        f.insert(0, opts.get(key, ""))
        f.grid(row=row, column=1)
    ttk.Label(box, text="Não digite senhas. Use somente máquinas da rede de testes.").grid(
        row=7, columnspan=2, pady=12
    )

    def save():
        try:
            new = {k: f.get().strip() for k, f in fields.items()}
            validate(new)
            path.write_text(json.dumps(new, indent=2), encoding="utf-8")
            win.destroy()
        except (ValueError, OSError) as e:
            messagebox.showerror("Perfil", str(e), parent=win)

    ttk.Button(box, text="Salvar perfil", command=save).grid(row=8, column=1, sticky="e")
    win.grab_set()
    root.wait_window(win)


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    edit(root)
    root.destroy()
