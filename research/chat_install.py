"""Prepare the private Windows runtime from the verified SOMAR release and our build."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".somar" / "chat"
DLL = (
    "ggml-base.dll",
    "ggml-cpu-haswell.dll",
    "libomp.dll",
    "libgcc_s_seh-1.dll",
    "libstdc++-6.dll",
    "libwinpthread-1.dll",
)


def install(build, config):
    exe = ROOT / "SOMAR.exe"
    with exe.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "e485d90a5bca7064bfa2e0604f8f3065de6bca34f1e0f7a5988f1bb05658fb9d"
        ):
            raise ValueError("Use o executável original SOMAR 0.9 deste projeto.")
    HOME.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(exe) as z:
        for name in DLL:
            (HOME / name).write_bytes(z.read(name))
    for name in ("iq2.dll", "iq2.so"):
        shutil.copyfile(build / name, HOME / name)
    (HOME / "profile.local.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path)
    for name in ["ssh", "linux", "local", "server", "interface", "user"]:
        p.add_argument("--" + name, required=True)
    a = vars(p.parse_args())
    install(a.pop("build"), a)
