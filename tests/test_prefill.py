"""Bounded Matrix prefill tests. No network credentials or remote participants."""

import json
import ctypes as c
import os
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from chat_engine import Dialog, prompt_blocks
from matrix import CTX, Projection, Motor, load
from matrix_link import recv, send
from mesh_chat import MeshSession
from mesh_node import (
    Coordinator,
    Link,
    TICK,
    ServerCoordinator,
    active_span,
    run_ffn,
    PACKETS,
    VECTOR,
)
from mesh_store import valid
from mesh_studio import Panel


class Schedule(unittest.TestCase):
    def test_isolation_rejects_a_mixed_trial_before_touching_kv(self):
        e = Coordinator.__new__(Coordinator)
        e.trim = True
        with self.assertRaisesRegex(ValueError, "separate trials"):
            e.prefill("LW", [1, 2, 3, 4], 0)

    def test_every_tail_and_prompt_reuse(self):
        for offset in (0, 3, 32, 97):
            for n in range(1, 151):
                blocks = list(prompt_blocks(offset, offset + n, True))
                self.assertEqual(
                    [i for a, b in blocks for i in range(a, b)], list(range(offset, offset + n))
                )
                self.assertTrue(all(b - a in (1, *PACKETS) for a, b in blocks))
                self.assertEqual(blocks[-1][1], offset + n)
        self.assertEqual(
            list(prompt_blocks(64, 68, False)), [(64, 65), (65, 66), (66, 67), (67, 68)]
        )

    def test_prefix_visibility(self):
        for end in range(1, CTX + 1):
            span = active_span(end)
            self.assertLessEqual(end, span)
            self.assertLessEqual(span, CTX)
            self.assertEqual(span % 128, 0)
        for invalid in (-1, 0, CTX + 1):
            self.assertRaises(ValueError, active_span, invalid)

    def test_dialog_batches_only_known_suffix(self):
        e = SimpleNamespace(grouped=True, cool=SimpleNamespace(total=0.0))
        e.one = Mock(return_value=(0, []))
        e.prefill = Mock(return_value=(11, []))
        v = SimpleNamespace(
            ids=lambda _: list(range(49)),
            vocab=None,
            eos=lambda _, tok: tok == 0,
            texto=lambda ids: str(ids),
        )
        d = Dialog(e, "LW", v, SimpleNamespace(stop=threading.Event()))
        d.previous = list(range(13))
        with patch("chat_engine.log") as log:
            d.ask("Q", 8)
        self.assertEqual(
            [call.args[2:] for call in e.prefill.call_args_list], [(13, False), (45, True)]
        )
        self.assertEqual(e.prefill.call_args_list[0].args[1], list(range(13, 45)))
        e.one.assert_called_once_with("LW", 11, 49)
        self.assertEqual(log.call_args.kwargs["answer"], "[11]")
        self.assertEqual(d.previous, list(range(49)) + [11])

    def test_cancel_during_group(self):
        e = SimpleNamespace(
            grouped=True,
            cool=SimpleNamespace(total=0.0),
            prefill=Mock(side_effect=InterruptedError),
        )
        d = Dialog(
            e,
            "LW",
            SimpleNamespace(ids=lambda _: list(range(32))),
            SimpleNamespace(stop=threading.Event()),
        )
        with patch("chat_engine.log") as log:
            d.ask("x", 16)
        self.assertEqual(log.call_args.kwargs["finish"], "interrompida")
        self.assertFalse(d.history or d.previous)

    def test_bad_shapes_before_native_call(self):
        for size in (0, 1, 3 * VECTOR, 4 * VECTOR - 1, 33 * VECTOR):
            with self.assertRaises(ValueError):
                run_ffn(None, 0, 0, None, bytes(size))
        self.assertRaises(ValueError, Projection, None, "att", 0, 4, batch=11)
        self.assertRaises(ValueError, Projection, None, "att", 0, 4, span=CTX + 32)
        self.assertRaises(ValueError, Projection, None, "out", 0, 4, batch=4)


class Wire(unittest.TestCase):
    def test_window_selects_the_control_weights_and_reports_real_span(self):
        e = ServerCoordinator.__new__(ServerCoordinator)
        e.helper = Mock()
        e.plans = {"Server": {"default_threads": 9, "adaptive_threads": 6}}
        a, b = socket.socketpair()
        with a, b:
            a.settimeout(2)
            b.settimeout(2)
            e.stream = a
            send(b, b"U", b"")
            e.configure(False, False, trim=True)
            self.assertEqual(recv(b), (b"U", bytes([0, 0, 1])))
            self.assertEqual(e.plans["Server"]["threads"], 9)
            send(b, b"I", b'{"decode_span":128}')
            self.assertEqual(e.inspect()["decode_span"], 128)
            self.assertEqual(recv(b), (b"I", b""))

    def test_prompt_request(self):
        e = ServerCoordinator.__new__(ServerCoordinator)
        e.cool = Mock()
        e.collect = Mock(return_value=(2, []))
        a, b = socket.socketpair()
        with a, b:
            e.stream = a
            self.assertEqual(e.prefill("LW", [11, 12, 13, 14], 5), (2, []))
            self.assertEqual(recv(b), (b"P", struct.pack("!H?4I", 5, True, 11, 12, 13, 14)))
            for count, offset in ((3, 0), (4, -1), (32, CTX - 31)):
                with self.assertRaises(ValueError):
                    e.prefill("LW", [1] * count, offset)

    def test_link_preserves_all_32_outputs_and_rejects_short_frames(self):
        left, right = socket.socketpair()
        tick = TICK.pack(55, 0.25, 0, 2300, 34)
        with left, right:
            left.settimeout(4)
            right.settimeout(4)
            send(right, b"H", tick)
            link = Link(left)
            link.async_mode(True)
            data = b"".join(bytes([i]) * VECTOR for i in range(32))
            try:
                link.start(64, data, 0, 0)
                self.assertEqual(recv(right), (b"X", b"\x00\x40" + data))
                send(right, b"X", tick + data)
                self.assertEqual(link.finish(count=32), (data, 0.25))
                link.start(1, data, 0, 0)
                recv(right)
                send(right, b"X", tick + data[:VECTOR])
                self.assertRaises(ValueError, link.finish, count=32)
            finally:
                link.clear()

    def test_studio_opt_in(self):
        p = Panel()
        with patch("mesh_studio.threading.Thread"), patch("chat_session.profile", return_value={}):
            reply = json.loads(
                p.action(dict(op="connect", profile=5, confirm=True, context=1024, grouped=True))
            )
            self.assertTrue(p.session.grouped and reply["grouped"])
            self.assertTrue(p.session.adaptive)
            self.assertFalse(MeshSession(5, None).grouped)
            self.assertRaises(ValueError, MeshSession, 5, None, adaptive=False, grouped=True)
            self.assertRaises(ValueError, MeshSession, 5, None, grouped="1")
            self.assertRaises(ValueError, MeshSession, 5, None, grouped=True, windowed=True)
            window = Panel()
            state = json.loads(
                window.action(
                    dict(
                        op="connect",
                        profile=5,
                        confirm=True,
                        context=1024,
                        adaptive=False,
                        windowed=True,
                    )
                )
            )
            self.assertTrue(state["windowed"] and window.session.windowed)
            self.assertFalse(window.session.adaptive or window.session.grouped)

    @unittest.skipUnless(os.name == "nt", "Tk desktop")
    def test_desktop_opt_in(self):
        import tkinter as tk
        from chat_desktop import Chat

        root = tk.Tk()
        root.withdraw()
        try:
            ui = Chat(root)
            self.assertEqual(ui.engine.get(), "Adaptativo")
            ui.hosts.set(5)
            ui.engine.set("Lote 32 (beta)")
            ui.context.set("1024")
            ui.describe()
            self.assertIn("Pode alterar", ui.desc.cget("text"))
            with (
                patch("chat_desktop.messagebox.askokcancel", return_value=True),
                patch("chat_desktop.threading.Thread"),
                patch("chat_session.profile", return_value={}),
            ):
                ui.toggle()
                self.assertTrue(ui.session.grouped and ui.session.adaptive)
                self.assertEqual(ui.session.context, 1024)
        finally:
            root.destroy()


@unittest.skipUnless(
    os.environ.get("SOMAR_TEST_MAIN") and os.environ.get("SOMAR_TEST_MOTOR"),
    "optional local IQ2 partition",
)
class CausalAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cache_lab import vector
        from mesh_store import key

        path = Path(os.environ["SOMAR_TEST_MAIN"])
        if path.name != key(0, 18, True) or not valid(path):
            raise ValueError("partition")
        cls.m = Motor(Path(os.environ["SOMAR_TEST_MOTOR"]), 4, "haswell")
        cls.w = load(cls.m, path, "32", verify=False, mapped="read")
        cls.inputs = [vector(10 + i) for i in range(33)]

    @classmethod
    def tearDownClass(cls):
        cls.w.close()

    def graph(self, **kw):
        g = Projection(self.w, "att", 0, 4, 0, **kw)
        self.addCleanup(g.close)
        return g

    def test_future_tokens_are_masked(self):
        a = self.graph(batch=32)
        b = self.graph(batch=32)
        x = a(b"".join(self.inputs[:32]))
        y = b(b"".join(self.inputs[:31] + self.inputs[32:]))
        self.assertEqual(x[: 31 * VECTOR], y[: 31 * VECTOR])
        self.assertNotEqual(x[31 * VECTOR :], y[31 * VECTOR :])
        self.assertRaises(ValueError, a, bytes(32 * VECTOR), CTX - 31)

    def test_native_transition_with_full_mask_and_short_view(self):
        from matrix import MASKS
        from matrix_decode import Norm
        from native_step import Layer, Transition

        e = Coordinator.__new__(Coordinator)
        e.w = self.w
        e.folder = Path(os.environ["SOMAR_TEST_MOTOR"])
        e.group, e.trim, e.short_att, e.span = "LW", True, [], CTX
        graph = self.graph()
        e.att = {e.group: [graph]}
        norms = [Norm(self.m, self.w.items[f"blk.0.{s}_norm.weight"].data) for s in ("attn", "ffn")]
        for norm in norms:
            self.addCleanup(norm.close)
        e.norms = [norms]
        e.native = Transition(e.folder, e.norms, [graph])
        e.loop = SimpleNamespace(layers=(Layer * 1)(*e.native.layers))
        ref = Transition(e.folder, e.norms, [self.graph()])
        self.addCleanup(e.release_views)
        with patch("mesh_node.memory", return_value=4096):
            for pos in (0, 1, 127, 128, CTX - 1, 0):
                e.select_span(pos + 1)
                self.assertEqual(e.span, active_span(pos + 1))
                x = self.inputs[pos % len(self.inputs)]
                ref.reset(x)
                expected = ref.prepare(0, pos)
                e.native.reset(x)
                code = e.native.dll.somar_prepare(
                    c.byref(e.loop.layers[0]), pos, MASKS[pos], e.native.state, e.native.input
                )
                self.assertEqual(code, 0)
                self.assertEqual(e.native.input.raw, expected)
        e.release_views()
        with patch("mesh_node.memory", return_value=720):
            e.select_span(1)
            self.assertEqual(e.span, CTX)

    def test_shared_kv_survives_graph_disposal_and_span_change(self):
        owner = self.graph()
        reference = self.graph()
        first = self.graph(batch=32, shared_kv=owner.kv)
        alt = self.graph(batch=32)
        # Nonzero starting positions straddle the first bucket boundary.
        data = b"".join(self.inputs[:32])
        self.assertEqual(first(data, 96), alt(data, 96))
        first.close()
        alt_single = self.graph(shared_kv=alt.kv)
        self.assertEqual(owner(self.inputs[-1], 128), alt_single(self.inputs[-1], 128))
        window = self.graph(span=128, shared_kv=reference.kv)
        expected = self.graph()
        for i, vec in enumerate(self.inputs[:4]):
            self.assertEqual(window(vec, 124 + i), expected(vec, 124 + i))
        self.assertEqual(reference(self.inputs[4], 128), expected(self.inputs[4], 128))
