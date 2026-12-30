"""SOMAR Matrix release tests. All fixtures are bounded and local."""

import ctypes as c
import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from mesh_chat import authorize, select
from mesh_client import prepare
from mesh_node import Balance
from mesh_store import key, output_cut, store, valid
from mesh_studio import Panel
from native_step import D, library


class Startup(unittest.TestCase):
    def test_openssl_never_shares_desktop_pipes(self):
        events = []
        with (
            patch(
                "mesh_client.subprocess.run", side_effect=subprocess.TimeoutExpired("openssl", 15)
            ) as run,
            patch("mesh_client.package") as package,
            patch("mesh_client.shutil.which", return_value="openssl"),
        ):
            with self.assertRaisesRegex(RuntimeError, "15 s"):
                prepare(Path("."), {"server": "192.168.1.1"}, lambda **e: events.append(e))
            self.assertIn("-batch", run.call_args.args[0])
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(run.call_args.kwargs[stream], subprocess.DEVNULL)
            self.assertEqual(run.call_args.kwargs["timeout"], 15)
            self.assertIn("certificado", events[0]["status"])
            package.assert_not_called()

    def test_prompt_cancel_prevents_winrm(self):
        ps, ctl = Mock(), Mock()
        ps.poll.return_value = None
        ctl.check.side_effect = EOFError()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EOFError):
                authorize(ps, Path(tmp), ctl)
        ps.terminate.assert_called_once()
        ps.stdin.write.assert_not_called()

    def test_prompt_deadline_prevents_winrm(self):
        ps = Mock()
        ps.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mesh_chat.time.monotonic", side_effect=[0, 301]),
        ):
            with self.assertRaises(TimeoutError):
                authorize(ps, Path(tmp), Mock())
        ps.terminate.assert_called_once()
        ps.stdin.write.assert_not_called()

    def test_prompt_complete(self):
        ps = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "prompt.done").touch()
            authorize(ps, Path(tmp), Mock())
        ps.terminate.assert_not_called()
        ps.stdin.write.assert_called_once_with(b"connect\n")


class Profiles(unittest.TestCase):
    def test_selection(self):
        history = {
            "S": {"runs": 2, "consistent": True, "seconds": 15, "minimum": 3650},
            "W": {"runs": 2, "consistent": True, "seconds": 30, "minimum": 3400},
        }
        self.assertEqual(select(history, 4500), "S")
        self.assertEqual(select(history, 3500), "W")
        history["S"]["consistent"] = False
        self.assertEqual(select(history, 4500), "W")

    def test_thermal_hysteresis(self):
        p = SimpleNamespace(temp=65, free=2000, check=lambda: None)
        b = Balance()
        values = []
        for v in (65, 67, 63, 57, 56, 61, 72):
            p.temp = v
            values.append(b.select(p))
        self.assertEqual(values, [1, 0, 0, 0, 1, 1, 0])
        self.assertEqual(b.shifts, 3)
        p.temp = -1
        self.assertEqual(b.select(p), 0)

    def test_partition_shape(self):
        for n in range(1, 108):
            self.assertEqual(output_cut(108) - output_cut(n) + output_cut(n), 594)
            self.assertGreater(output_cut(n), output_cut(n - 1))
        for a, b in ((0, 0), (-1, 2), (4, 110)):
            with self.assertRaises(ValueError):
                key(a, b, False)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory(prefix="mesh-test-") as tmp:
            path = Path(tmp) / key(0, 32, False)
            block = b"fixture"
            wire = struct.pack("!Q", len(block)) + block + hashlib.sha256(block).digest()
            with patch("mesh_store.shutil.disk_usage", return_value=SimpleNamespace(free=4 << 30)):
                store(path, io.BytesIO(wire))
                self.assertTrue(valid(path))
                progress = Mock()
                self.assertTrue(valid(path, progress))
                progress.assert_called_once_with(len(block), len(block))
                progress.side_effect = EOFError()
                with self.assertRaises(EOFError):
                    valid(path, progress)
                with self.assertRaises(ValueError):
                    store(path, io.BytesIO(wire[:-1] + bytes([wire[-1] ^ 1])))
                self.assertTrue(valid(path))
                path.write_bytes(b"abcdefg")
                self.assertFalse(valid(path))
                self.assertFalse(valid(path, Mock()))
                self.assertEqual(len(list(path.parent.iterdir())), 2)

    def test_studio_consent(self):
        p = Panel()
        for x in (3, 4, 5, 6, 7, 8):
            with self.assertRaises(ValueError):
                p.action({"op": "connect", "profile": x})
        with self.assertRaises(ValueError):
            p.action({"op": "connect", "profile": 12, "confirm": True})
        with self.assertRaises(ValueError):
            p.action({"op": "ask", "text": "X"})

    def test_stream(self):
        p = Panel()
        p.session = SimpleNamespace(send=lambda *_a, **_k: None)
        p.update({"ready": True})
        p.action({"op": "ask", "text": "<script>"})
        p.update({"prompt": 12, "reuse": 0})
        p.update({"answer": "bom", "tokens": 1})
        p.update({"answer": "bom dia", "tokens": 2})
        p.update({"finish": "concluída", "elapsed": 2})
        state = json.loads(p.action({"op": "state"}))
        self.assertEqual(state["messages"], [["Você", "<script>"], ["SOMAR", "bom dia"]])
        self.assertEqual(state["mode"], "ready")


@unittest.skipUnless(os.getenv("SOMAR_TEST_STEP"), "optional compiled native layer")
class NativeReduction(unittest.TestCase):
    def test_exact(self):
        dll = library(os.environ["SOMAR_TEST_STEP"])
        rng = random.Random(760)
        values = [(c.c_float * D)(*[rng.uniform(-1, 1) for _ in range(D)]) for _ in range(4)]
        for count in (1, 2, 3):
            expected = []
            for s, x, y, z in zip(*values):
                if count >= 2:
                    x = c.c_float(x + y).value
                if count >= 3:
                    x = c.c_float(x + z).value
                expected.append(c.c_float(s + x).value)
            for name in ("somar_finish", "somar_finish_asm"):
                f = getattr(dll, name)
                f.argtypes = [c.c_void_p] * 4
                buf = c.create_string_buffer(bytes(values[0]))
                self.assertEqual(f(buf, *values[1 : count + 1], *([None] * (3 - count))), 0)
                self.assertEqual(buf.raw[: 4 * D], struct.pack(f"<{D}f", *expected))


if __name__ == "__main__":
    unittest.main()
