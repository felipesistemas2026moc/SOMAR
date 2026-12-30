"""Compact, immutable Qwen32 partitions. Files are private to each participant."""

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

from matrix import MODELOS, c, load, view

MODEL = "Qwen2.5-32B-Instruct-IQ2_XXS.gguf"
SOURCE = MODELOS["32"]
BASE = 5934912  # First tensor descriptor in this exact, SHA256-checked release.
MIB = 1 << 20


def output_cut(n):
    return round(n * 594 / 108)


def shards(w, lo, hi, head):
    """Select matching gate/up rows and down columns, keeping FP scales intact."""
    if not 0 <= lo < hi <= 108:
        raise ValueError("invalid partition")
    for name, t in w.items.items():
        nc, nr, skip = t.cols, t.rows, 0
        stride = w.m.row(t.kind, nc)
        if name == "output.weight":
            skip = output_cut(lo) * 256 * stride
            nr = (output_cut(hi) - output_cut(lo)) * 256
        elif name.endswith(("ffn_gate.weight", "ffn_up.weight")):
            skip = lo * 256 * stride
            nr = (hi - lo) * 256
        elif name.endswith("ffn_down.weight"):
            skip = w.m.row(t.kind, lo * 256) if lo else 0
            nc = (hi - lo) * 256
        elif not head:
            continue
        size = w.m.row(t.kind, nc)
        yield name, t, nc, nr, skip, stride, size


def header(w, parts):
    original = w.map[:BASE]
    if (
        original[:8] != b"GGUF\x03\x00\x00\x00"
        or w.map[BASE + 8 : BASE + 25] != b"token_embd.weight"
    ):
        raise ValueError("not the expected Qwen GGUF")
    buf = bytearray(original)
    struct.pack_into("<Q", buf, 8, len(parts))
    offset = 0
    for name, t, nc, nr, _, _, size in parts:
        name = name.encode()
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<IQ", 1 if nr == 1 else 2, nc)
        if nr > 1:
            buf += struct.pack("<Q", nr)
        buf += struct.pack("<IQ", t.kind, offset)
        offset += size * nr
        if offset % 32:
            raise ValueError("block alignment")
    buf += bytes(-len(buf) % 32)
    return buf, offset + len(buf)


def export(path, m, lo, hi, head, stream, wire=True):
    with path.open("rb") as f:
        if path.stat().st_size != SOURCE.bytes:
            raise ValueError("GGUF size")
        h = hashlib.sha256()
        while data := f.read(8 * MIB):
            h.update(data)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(
                    f.fileno(), f.tell() - len(data), len(data), os.POSIX_FADV_DONTNEED
                )
        if h.hexdigest() != SOURCE.sha:
            raise ValueError("GGUF hash")
    w = load(m, path, "32", verify=False, mapped="read" if os.name == "nt" else True)
    parts = list(shards(w, lo, hi, head))
    buf, length = header(w, parts)
    if wire:
        stream.write(struct.pack("!Q", length))
    h = hashlib.sha256()

    def emit(blob):
        h.update(blob)
        stream.write(blob)

    emit(buf)
    for name, t, nc, nr, skip, stride, size in parts:
        addr = m.ptr(t.data) + skip
        if size == stride:
            emit(view(addr, nr * size))
        else:
            for j in range(0, nr, 256):
                emit(
                    b"".join(
                        c.string_at(addr + k * stride, size) for k in range(j, min(nr, j + 256))
                    )
                )
    if wire:
        stream.write(h.digest())
    stream.flush()
    w.close()
    return length, h.hexdigest()


def key(lo, hi, head):
    if not 0 <= lo < hi <= 108:
        raise ValueError("partition")
    return f"q32-{SOURCE.sha[:12]}-v1-{lo}-{hi}-{'main' if head else 'aux'}.part"


def valid(path, progress=None):
    meta = path.with_suffix(".json")
    if not meta.is_file() or not path.is_file():
        return False
    try:
        record = json.loads(meta.read_text())
        if (
            record["file"] != path.name
            or record["source"] != SOURCE.sha
            or record["bytes"] != path.stat().st_size
        ):
            return False
        with path.open("rb") as f:
            if progress is None:
                return hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"]
            digest = hashlib.sha256()
            buf = bytearray(4 * MIB)
            while n := f.readinto(buf):
                digest.update(memoryview(buf)[:n])
                progress(f.tell(), record["bytes"])
            return digest.hexdigest() == record["sha256"]
    except (ValueError, KeyError, OSError):
        return False


def compact_aux(source, m, lo, hi):
    """Prepare only the reserve slice. Subsequent starts hash that slice alone."""
    cache = source.parent / ".somar-weights"
    cache.mkdir(mode=0o700, exist_ok=True)
    target = cache / key(lo, hi, False)
    if valid(target):
        return target
    if shutil.disk_usage(cache).free < 4 * 1024 * MIB:
        raise OSError("espaço insuficiente no Linux")
    with tempfile.TemporaryDirectory(dir=cache, prefix=".building-") as tmp:
        blob = Path(tmp) / target.name
        with blob.open("xb") as f:
            size, digest = export(source, m, lo, hi, False, f, wire=False)
        meta = blob.with_suffix(".json")
        meta.write_text(
            json.dumps({"file": target.name, "source": SOURCE.sha, "sha256": digest, "bytes": size})
        )
        if not valid(blob):
            raise OSError("cache inconsistente")
        blob.replace(target)
        meta.replace(target.with_suffix(".json"))
    return target


def store(path, reader, progress=lambda i, n: None, *, expected=None):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)

    def read(n):
        data = reader.read(n)
        if len(data) != n:
            raise EOFError("fragmento incompleto")
        return data

    n = struct.unpack("!Q", read(8))[0]
    if not 0 < n <= SOURCE.bytes or (expected and n != expected[0]):
        raise ValueError("invalid weight size")
    if shutil.disk_usage(path.parent).free < n + 1600 * MIB:
        raise OSError("Espaço insuficiente para o fragmento.")
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".receiving-") as temp:
        tmp = Path(temp) / path.name
        with tmp.open("xb") as f:
            for i in range(0, n, 4 * MIB):
                b = read(min(4 * MIB, n - i))
                h.update(b)
                f.write(b)
                if i % (256 * MIB) == 0:
                    progress(i, n)
        if read(32) != h.digest() or (expected and h.hexdigest() != expected[1]):
            raise ValueError("fragmento inconsistente")
        meta = tmp.with_suffix(".json")
        meta.write_text(
            json.dumps(
                {"file": path.name, "source": SOURCE.sha, "sha256": h.hexdigest(), "bytes": n}
            )
        )
        tmp.replace(path)
        meta.replace(path.with_suffix(".json"))
    return n


if __name__ == "__main__":
    import sys

    from matrix import Motor

    _, motor, base, lo, hi, head = sys.argv
    export(
        Path(base) / MODEL,
        Motor(motor, 1, "haswell"),
        int(lo),
        int(hi),
        bool(int(head)),
        sys.stdout.buffer,
    )
