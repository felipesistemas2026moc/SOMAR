"""SOMAR live chat tests. Optional native cases use the same CPU libraries as the lab."""

import ctypes as c
import os
import struct
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from chat_engine import ChatWorker, Dialog, LocalSlice, admission, plan, profile
from chat_session import archive, remote_command
from matrix import CTX, D, Motor, Projection, Weights


class FakeVocab:
    vocab = None

    def ids(self, text):
        return [1, 2, 3, ord(text), 4]

    def eos(self, v, token):
        return token == 151645

    def texto(self, tokens):
        return "".join(chr(t) for t in tokens)


class ChatControls(unittest.TestCase):
    def test_memory(self):
        if CTX == 2048:
            self.assertRaises(MemoryError, profile, 3, 7094)
        else:
            self.assertEqual(profile(3, 7094), ("LWS", {256: 38, 1024: 19}[CTX]))
        self.assertEqual(profile(3, 10000), ("LWS", 64))
        self.assertEqual(profile(2, 9000), ("LW", 0))
        with self.assertRaises(MemoryError):
            profile(3, 2000)

    def test_trim_by_turn(self):
        q, drop = plan([[1] * 80, [2] * 80], "a", CTX - 160, FakeVocab().ids)
        self.assertEqual(drop, 1)
        self.assertEqual(q[:80], [2] * 80)
        for text in ("", "<|im_end|>", "  "):
            with self.assertRaises(ValueError):
                plan([], text, 10, FakeVocab().ids)
        with self.assertRaises(ValueError):
            plan([], "a", CTX - 4, FakeVocab().ids)

    def test_dialog_cache_and_stop(self):
        pos = []

        def one(group, token, position, emit=True):
            pos.append(position)
            return (151645 if token == 65 else 65), None

        d = Dialog(
            SimpleNamespace(one=one, cool=SimpleNamespace(total=0.0)),
            "LW",
            FakeVocab(),
            SimpleNamespace(stop=threading.Event()),
        )
        stream = StringIO()
        with redirect_stdout(stream):
            d.ask("x", 8)
            self.assertEqual(pos, list(range(6)))
            self.assertEqual(d.previous, [1, 2, 3, 120, 4, 65])
            pos.clear()
            d.ask("y", 8)
            self.assertEqual(pos[0], 6)
            d.reset()
            d.ask("x", 1)
            self.assertEqual(len(d.previous), 5)
        self.assertIn('"answer": "A"', stream.getvalue())
        self.assertNotIn("151645", stream.getvalue())

    def test_one_decode_and_one_answer_for_the_entire_turn(self):
        expected = "ação e café\n" * 8 + "terminou"
        self.assertEqual(len(expected), 104)
        for limit, finish in ((128, "concluída"), (104, "limite"), (32, "limite")):
            with self.subTest(limit=limit):
                vocab = FakeVocab()
                vocab.texto = Mock(wraps=vocab.texto)
                # Five prompt tokens. The final prompt position predicts the first output.
                outputs = [0] * 4 + list(map(ord, expected)) + [151645]
                engine = SimpleNamespace(
                    one=Mock(side_effect=[(n, None) for n in outputs]),
                    cool=SimpleNamespace(total=0.0),
                )
                dlg = Dialog(engine, "LW", vocab, SimpleNamespace(stop=threading.Event()))
                events = []
                with patch("chat_engine.log", side_effect=lambda **d: events.append(d)):
                    dlg.ask("x", limit)
                vocab.texto.assert_called_once()
                self.assertEqual([d for d in events if "answer" in d], [events[-1]])
                self.assertEqual(events[-1]["answer"], expected[:limit])
                self.assertEqual(events[-1]["tokens"], min(limit, 104))
                self.assertEqual(events[-1]["finish"], finish)

    def test_stop_at_output_limit_discards_text_and_history(self):
        stop = threading.Event()

        def predict(group, token, pos, emit=True):
            if pos == 6:
                stop.set()
            return 65, None

        engine = SimpleNamespace(one=predict, cool=SimpleNamespace(total=0.0))
        dlg = Dialog(engine, "LW", FakeVocab(), SimpleNamespace(stop=stop))
        events = []
        with patch("chat_engine.log", side_effect=lambda **d: events.append(d)):
            dlg.ask("x", 3)
        self.assertFalse(any("answer" in d for d in events))
        self.assertEqual(events[-1]["finish"], "interrompida")
        self.assertFalse(stop.is_set())
        self.assertEqual((dlg.history, dlg.previous), ([], []))

    def test_long_question_uses_live_context_limit(self):
        with self.assertRaisesRegex(ValueError, f"{CTX} tokens"):
            plan([], "a", 16, Mock(side_effect=ValueError("64 tokens")))

    def test_rollback_on_failed_connection(self):
        cfg = SimpleNamespace(
            temporary=True,
            hosts=3,
            interface="eth0",
            listen="192.168.12.1",
            peers=["192.168.12.2", "192.168.12.3"],
        )

        def firewall(args, timeout):
            if args[-1] == "status":
                return b"Status: active"
            if "comment" in args and cfg.peers[1] in args:
                raise subprocess.CalledProcessError(1, args)
            return b""

        with patch("chat_engine.subprocess.check_output", side_effect=firewall) as fn:
            with (
                self.assertRaises(subprocess.CalledProcessError),
                redirect_stdout(StringIO()),
                admission(cfg),
            ):
                self.fail("partial admission must not connect")
            calls = [call.args[0] for call in fn.call_args_list]
            deleted = [c for c in calls if "delete" in c]
            self.assertEqual(len(deleted), 1)
            self.assertIn(cfg.peers[0], deleted[0])
            self.assertEqual(calls[-1][-1], "status")

    def test_duo_loopback(self):
        command = remote_command(2048, {}, 2)
        self.assertIn("--listen 127.0.0.1 --peers 127.0.0.1", command)
        self.assertNotIn("--temporary", command)

    def test_bundle_excludes_private_files(self):
        import io
        import tarfile
        import tempfile

        with tempfile.TemporaryDirectory(prefix="somar-test-") as scratch:
            kernel = Path(scratch) / "iq2.so"
            kernel.write_bytes(b"example")
            bundle = archive(kernel)
        with tarfile.open(fileobj=io.BytesIO(bundle)) as f:
            self.assertTrue(all("/" not in s and s.endswith((".py", ".so")) for s in f.getnames()))
            self.assertIn("chat_engine.py", f.getnames())
            self.assertIn("iq2.so", f.getnames())


@unittest.skipUnless(os.getenv("SOMAR_TEST_MOTOR"), "needs native CPU libraries")
class NativeChat(unittest.TestCase):
    def setUp(self):
        self.m = Motor(os.environ["SOMAR_TEST_MOTOR"], 1, "haswell")

    def test_eos_reenabled_only_in_chat(self):
        m = self.m
        w = Weights(m, 256 * D * 4)
        table = w.put("output.weight", 0, D, 256)
        c.memset(m.ptr(table.data), 0, D * 256 * 4)
        lo, i = divmod(151645, 256)
        c.c_float.from_address(m.ptr(table.data) + i * D * 4).value = 3
        live = ChatWorker(m, 10, None).projection(0, w, "out", lo, lo + 1, lo)
        lab = Projection(w, "out", lo, lo + 1, base=lo)
        x = struct.pack("<f", 1) + bytes(4 * D - 4)
        self.assertEqual(struct.unpack("<fi", live(x)), (3, 151645))
        self.assertNotEqual(struct.unpack("<fi", lab(x))[1], 151645)
        live.close()
        lab.close()
        w.close()

    def test_compact_down_stride(self):
        m = self.m
        for ty in (10, 16):
            w = Weights(m, 6 << 20)
            for name, n, r in [("gate", D, 768), ("up", D, 768), ("down", 768, D)]:
                t = w.put(f"blk.0.ffn_{name}.weight", ty, n, r)
                c.memset(m.ptr(t.data), 0, t.size(m))
            row = m.row(ty, 768)
            width = m.row(ty, 256)
            for i in (0, 1, 5119):
                c.memset(m.ptr(t.data) + i * row + width, 1 + i % 211, width)
            part = LocalSlice(w, 0, 1, 2)
            down = part.parts[-1][0]
            for i in (0, 1, 5119):
                self.assertEqual(
                    c.string_at(m.ptr(down.data) + i * width, width), bytes([1 + i % 211]) * width
                )
            part.close()
            w.close()
