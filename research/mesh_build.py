"""Build from the official Windows lab with a private, disposable staging area."""

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from chat_session import DLL, FILES, HOME, RESEARCH, ROOT


def put(path, target):
    target.mkdir(exist_ok=True, parents=True)
    shutil.copy2(path, target / path.name)


def stage(dest, launcher):
    py = Path(sys.base_prefix)
    r = dest / "runtime"
    for f in (
        "python.exe",
        "pythonw.exe",
        "python313.dll",
        "python3.dll",
        "LICENSE.txt",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ):
        put(py / f, r)
    for f in (py / "DLLs").iterdir():
        if f.suffix in (".pyd", ".dll") and not f.name.startswith("_test"):
            put(f, r / "DLLs")
    shutil.copytree(
        py / "Lib",
        r / "Lib",
        ignore=shutil.ignore_patterns(
            "site-packages",
            "test",
            "tests",
            "__pycache__",
            "*.pyc",
            "ensurepip",
            "venv",
            "idlelib",
            "turtledemo",
            "tkinter.test",
        ),
    )
    for name in ("tcl8", "tcl8.6", "tk8.6"):
        shutil.copytree(py / "tcl" / name, r / "tcl" / name)
    (r / "python313._pth").write_text("Lib\nDLLs\n.\n..\\research\n..\\gestor\n")
    for file in FILES + [
        RESEARCH / "chat_session.py",
        RESEARCH / "chat_install.py",
        RESEARCH / "chat_desktop.py",
        RESEARCH / "chat_server.ps1",
        RESEARCH / "native_step.py",
        RESEARCH / "step.c",
        RESEARCH / "cache_iq2.c",
        *RESEARCH.glob("mesh_*.py"),
        RESEARCH / "mesh_studio.html",
        RESEARCH / "mesh_studio.js",
        RESEARCH / "mesh_server.ps1",
    ]:
        if file.name != "mesh_build.py":
            put(file, dest / file.parent.name)
    for name in (
        *DLL,
        "ggml.dll",
        "llama.dll",
        "ggml-rpc.dll",
        "iq2.so",
        "iq2.dll",
        "step.dll",
        "step.so",
        "somar.ico",
    ):
        put(HOME / name, dest / ".somar/chat")
    for name in (
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY.md",
        "LICENSE-llama.cpp.txt",
        "LICENSE-LLVM-OpenMP.txt",
    ):
        put(ROOT / name, dest)
    with zipfile.ZipFile(ROOT / "SOMAR.exe") as z:
        for name in ("LICENSE-GCC.txt", "LICENSE-winpthread.txt"):
            (dest / name).write_bytes(z.read(name))
    put(launcher, dest)
    if any(
        p.suffix in (".gguf", ".part", ".pem", ".log", ".json") or p.name == "auth"
        for p in dest.rglob("*")
    ):
        raise ValueError("private artifacts")


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Build with Python 3.13 x64")
    work = Path(sys.argv[1]).resolve()
    iscc = Path(os.environ["LOCALAPPDATA"]) / "Programs/Inno Setup 6/ISCC.exe"
    with tempfile.TemporaryDirectory(prefix="package-", dir=work) as tmp:
        dest = Path(tmp)
        stage(dest, work / "SOMAR.exe")
        subprocess.run(
            [
                iscc,
                "/Qp",
                "/DStage=" + str(dest),
                "/O" + str(ROOT / "dist"),
                RESEARCH / "mesh_setup.iss",
            ],
            check=True,
        )
