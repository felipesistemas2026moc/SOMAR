"""SOMAR Matrix 1.1. Bounded, offline controls; no remote session or trained weights."""

import ctypes as c
import json
import os
import socket
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from chat_session import Session, remote_command
from matrix import D
from matrix_link import recv, send
from mesh_direct import private
from mesh_node import TICK, Link
from mesh_studio import Panel
from mesh_thermal import WindowsHeat, temperatures
from mesh_trials import accuracy
from mesh_tuning import budget
from native_step import Graph, Layer, library


class Options(unittest.TestCase):
    def test_context_controls_both_coordinators(self):
        for ctx in (256, 1024, 2048):
            with patch("chat_session.profile", return_value={}):
                s = Session(2, lambda *_: None, ctx, False)
            self.assertIn(f"SOMAR_CONTEXT={ctx} ", remote_command(3, {}, 2, s.context))
            self.assertFalse(s.adaptive)

    def test_wrong_options_fail_before_session(self):
        for args in [(0, True), (2049, True), ("256", True), (256, 1)]:
            with self.assertRaises(ValueError):
                Session(7, None, *args)

    def test_context_headroom(self):
        self.assertEqual(budget(2048, 2000, False), 0)
        self.assertLess(budget(2048, 3600, False), budget(256, 3600, False))
        self.assertEqual(budget(1024, 100, True), 0)
        self.assertRaises(ValueError, budget, 4096, 4000, False)

    def test_peer_addresses(self):
        self.assertEqual(private("192.168.5.8"), "192.168.5.8")
        for address in ("8.8.8.8", "127.0.0.1", "0.0.0.0", "bad"):
            self.assertRaises(ValueError, private, address)

    def test_precision_skips_partial_number(self):
        self.assertEqual(accuracy("1, 2, 3, 4, 5, 6, 7, 8, 9, 1", 1), (9, 9))
        self.assertEqual(accuracy("2,3,3,", 2), (2, 3))
        self.assertEqual(accuracy("De 2 a 101, separados.\n2, 3, 4, ", 2), (3, 3))
        self.assertEqual(accuracy("Sem lista", 1), (0, 0))


class Thermal(unittest.TestCase):
    def test_board_zone_is_never_cpu(self):
        self.assertEqual(temperatures("PC", -1, 36.1), {"PC": -1, "PC ACPI": 36.1})
        self.assertEqual(temperatures("PC", 55), {"PC": 55})

    def test_stale_samples(self):
        s = WindowsHeat.__new__(WindowsHeat)
        s.when = s.zone_when = 2
        s.current, s.zone_value = 52, 33
        with patch("mesh_thermal.time.monotonic", return_value=8):
            self.assertEqual((s.temp(), s.zone()), (52, 33))
        with patch("mesh_thermal.time.monotonic", return_value=25):
            self.assertEqual((s.temp(), s.zone()), (-1, -1))

    def test_hot_sensor_must_recover(self):
        s = WindowsHeat.__new__(WindowsHeat)
        s.total = 0
        s.temp = Mock(side_effect=[73, 59, 55, 55])
        with patch("mesh_thermal.time.sleep") as pause:
            s.check()
        pause.assert_called_once()
        s.temp = Mock(side_effect=[73, -1, -1])
        self.assertRaises(RuntimeError, s.check)


class Transfers(unittest.TestCase):
    def test_both_orders_and_backpressure(self):
        left, right = socket.socketpair()
        with left, right:
            left.settimeout(3)
            right.settimeout(3)
            tick = TICK.pack(42, 1, 0, 2000, 33)
            send(right, b"H", tick)
            p = Link(left)
            for async_mode in (False, True):
                p.async_mode(async_mode)
                p.start(1, b"vec", 0, 0)
                self.assertEqual(recv(right, b"X")[1], struct.pack("!H", 1) + b"vec")
                if async_mode:
                    self.assertRaises(RuntimeError, p.start, 1, b"vec", 0, 0)
                send(right, b"X", tick + bytes(4 * D))
                self.assertEqual(p.finish(), (bytes(4 * D), 1))
                self.assertEqual((p.temp, p.zone), (42, 33))
            p.close()
            self.assertEqual(recv(right), (b"Q", b""))


class Conversation(unittest.TestCase):
    def test_thinking_is_transient(self):
        p = Panel()
        p.session = Mock()
        p.update({"ready": True})
        p.state["context"] = 1024
        p.action({"op": "ask", "text": "Teste", "limit": 512})
        self.assertTrue(p.state["thinking"])
        p.session.send.assert_called_with("ask", text="Teste", limit=512)
        p.update({"prompt": 4, "reuse": 0, "dropped": 0})
        p.update({"answer": "", "tokens": 1})
        self.assertTrue(p.state["thinking"])
        p.update({"answer": "Olá", "tokens": 2})
        self.assertTrue(p.state["thinking"])
        self.assertNotIn("Olá", p.action({"op": "state"}).decode())
        self.assertEqual(p.state["messages"], [["Você", "Teste"]])
        self.assertNotIn("Pensando", json.dumps(p.state["messages"]))
        p.update({"finish": "limite", "elapsed": 1})
        self.assertFalse(p.state["thinking"])
        self.assertEqual(p.state["messages"][-1], ["SOMAR", "Olá"])
        self.assertIn("Limite atingido", p.state["info"])
        p.action({"op": "ask", "text": "Outra"})
        p.update({"answer": "incompleta", "tokens": 1})
        p.action({"op": "stop"})
        self.assertFalse(p.state["thinking"])
        p.update({"finish": "interrompida", "elapsed": 1})
        self.assertEqual(p.state["messages"][-1], ["Você", "Outra"])
        self.assertEqual(p.pending, "")
        p.action({"op": "ask", "text": "Mais uma"})
        p.update({"answer": "Nova", "tokens": 1, "finish": "concluída", "elapsed": 1})
        self.assertEqual(p.state["messages"][-1], ["SOMAR", "Nova"])
        self.assertNotIn("incompleta", p.action({"op": "state"}).decode())

    def test_discard_buffer_before_invalid_error_disconnect_or_end(self):
        for event in ({"invalid": "inválida"}, {"error": "falha"}, {"ended": True}, None):
            with self.subTest(event=event):
                p = Panel()
                p.session = Mock()
                p.update({"ready": True})
                p.action({"op": "ask", "text": "Teste"})
                p.update({"answer": "parcial", "tokens": 1})
                if event is None:
                    p.action({"op": "disconnect"})
                else:
                    p.update(event)
                p.update({"answer": "parcial tardia", "tokens": 2})
                self.assertFalse(p.state["thinking"])
                self.assertEqual(p.pending, "")
                self.assertEqual(p.state["messages"], [["Você", "Teste"]])

    def test_bad_reservation(self):
        p = Panel()
        p.session = Mock()
        p.update({"ready": True})
        for invalid in (True, -1, "128", 256):
            with self.assertRaises(ValueError):
                p.action({"op": "ask", "text": "X", "limit": invalid})
        self.assertEqual(p.state["mode"], "ready")
        p.session.send.assert_not_called()


@unittest.skipUnless(os.environ.get("SOMAR_TEST_STEP"), "optional native DLL")
class NativeContext(unittest.TestCase):
    def test_last_position_and_mask_canary(self):
        run = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p)(lambda *_: 0)
        dll = library(os.environ["SOMAR_TEST_STEP"])
        x, y = (c.c_float * D)(), (c.c_float * D)()
        graph = Graph(None, None, c.addressof(x), c.addressof(y))
        for size in (256, 1024, 2048):
            mask = (c.c_float * (size + 1))()
            mask[size] = 31
            pos, idx = c.c_int32(), c.c_int64()
            layer = Layer(
                c.cast(run, c.c_void_p),
                graph,
                graph,
                graph,
                c.addressof(pos),
                c.addressof(idx),
                c.addressof(mask),
                size,
            )
            source = (c.c_float * size)(*range(size))
            self.assertEqual(dll.somar_prepare(c.byref(layer), size - 1, source, x, y), 0)
            self.assertEqual((pos.value, idx.value, mask[size - 1]), (size - 1,) * 3)
            self.assertEqual(mask[size], 31)
            self.assertEqual(dll.somar_prepare(c.byref(layer), size, source, x, y), -1)
            layer.context = 512
            self.assertEqual(dll.somar_prepare(c.byref(layer), 1, source, x, y), -1)


@unittest.skipUnless(os.name == "nt", "Windows Tk test")
class Desktop(unittest.TestCase):
    def test_wait_token_stop_and_error(self):
        import tkinter as tk

        from chat_desktop import Chat

        root = tk.Tk()
        root.withdraw()
        try:
            ui = Chat(root)
            ui.session = Mock()
            ui.context.set("2048")
            ui.limit.set("1024")
            ui.context.set("256")
            self.assertEqual(ui.limit.get(), "96")
            ui.receive({"ready": True})
            ui.input.insert("1.0", "Oi")
            ui.send()

            def view():
                return ui.view.get("1.0", "end")

            self.assertIn("Pensando...", view())
            ui.receive({"prompt": 3, "reuse": 0, "dropped": 0})
            self.assertEqual(view().count("Pensando..."), 1)
            ui.receive({"first": 0.1})
            before = view()
            with patch.object(ui, "write", wraps=ui.write) as write:
                for n in range(1, 105):
                    ui.receive({"answer": "á" * n, "tokens": n})
                    self.assertEqual(view(), before)
                write.assert_not_called()
                ui.receive({"finish": "concluída", "elapsed": 100, "tokens": 104, "pauses": 0.0})
                self.assertEqual([c.args[0] for c in write.call_args_list if len(c.args) == 1], ["á" * 104])
            self.assertEqual(view().count("á" * 104), 1)
            self.assertNotIn("Pensando...", view())
            ui.input.insert("1.0", "Segunda")
            ui.send()
            ui.receive({"prompt": 6, "reuse": 3, "dropped": 1})
            self.assertEqual(view().count("Pensando..."), 1)
            ui.receive({"answer": "Uma só vez", "finish": "limite", "tokens": 3, "elapsed": 2, "pauses": 0})
            self.assertEqual(view().count("Uma só vez"), 1)
            self.assertIn("Limite atingido", view())
            self.assertNotIn("Pensando...", view())
            ui.input.insert("1.0", "Teste")
            ui.send()
            ui.receive({"answer": "parcial", "tokens": 1})
            ui.stop()
            ui.receive({"answer": "parcial tardia", "finish": "concluída", "elapsed": 2})
            self.assertNotIn("parcial", view())
            self.assertEqual(ui.answer, "")
            self.assertNotIn("Pensando...", view())
            ui.input.insert("1.0", "Falha")
            ui.send()
            ui.receive({"answer": "descartada", "tokens": 1})
            ui.receive({"error": "Servidor encerrou"})
            self.assertNotIn("descartada", view())
            self.assertIn("Servidor encerrou", view())
            self.assertNotIn("Pensando...", view())
            self.assertEqual(ui.answer, "")
            ui.receive({"ended": True})
            self.assertEqual(ui.state, "idle")
            self.assertNotIn("Pensando...", view())
        finally:
            root.destroy()
