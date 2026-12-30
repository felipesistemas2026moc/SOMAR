import io
import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from mesh_balance import (
    Partition,
    activate,
    checked,
    decision,
    recall,
    recommend,
    supplemental,
    tune,
)
from mesh_chat import MeshSession
from mesh_layers import schema
from matrix_link import send, recv
from mesh_node import ServerCoordinator
from mesh_store import store
from mesh_studio import Panel


class BalanceTrials(unittest.TestCase):
    def test_bounds(self):
        for value in ([], [32] * 63, [32] * 65, [31] * 64, [55] * 64, [33.0] * 64):
            self.assertRaises(ValueError, checked, value)
        self.assertEqual(checked([32, 54] * 32), (32, 54) * 32)

    def test_layer_plan(self):
        samples = {32: [[10] * 63 + [4]] * 3, 54: [[7] * 64] * 3}
        self.assertEqual(recommend(samples), (54, (54,) * 63 + (32,)))
        self.assertRaises(ValueError, recommend, {32: [[5] * 64]})

    def test_decision(self):
        self.assertEqual(decision(9, 8, [100, 95, 95, 100]), 8)
        for times in ([100, 98, 95, 100], [100, 89, 100, 90]):
            self.assertEqual(decision(9, 8, times), 9)
        for times in ([100, 99], [100, 0, 5, 70], [4, float("nan"), 2, 5]):
            self.assertRaises(ValueError, decision, 9, 8, times)

    def test_aging(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "perf.json"
            for data in ("x", "{}", "[]", '{"ms":null,"sampled":1,"key":[1]}'):
                path.write_text(data)
                self.assertIsNone(recall(path, [1], 100, 9, 8))
            path.write_text(
                json.dumps({"ms": [100, 95, 95, 100], "sampled": 1, "key": [1]})
            )
            self.assertEqual(recall(path, [1], 3, 9, 8), 8)
            for key, now in (([2], 10), ([1], 7 * 86400 + 1), ([1], 0)):
                self.assertIsNone(recall(path, key, now, 9, 8))

    def test_calibration_only_saves_timing_data(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            e = Mock(plans={"Server": dict(default_threads=9, logical=8, cpu="A")})
            v = Mock()
            v.ids.return_value = [7, 8, 9]
            e.one.return_value = (458933, [])
            with patch(
                "time.monotonic", side_effect=[0, 1, 2, 3, 4, 4.8, 6, 6.8, 8, 9]
            ):
                self.assertEqual(tune(e, v, folder, 1024, Mock()), 8)
            self.assertNotIn("458933", next(folder.iterdir()).read_text())
            e.one.reset_mock()
            self.assertEqual(tune(e, v, folder, 1024, Mock()), 8)
            e.one.assert_not_called()
            e.one.side_effect = [(1, [])] * 3 + [(2, [])] * 3
            self.assertEqual(tune(e, v, folder, 256, Mock()), 9)
            self.assertEqual(len(list(folder.iterdir())), 1)

    def test_empty_partition_and_cleanup(self):
        base = {(i, 0): SimpleNamespace(lo=0, hi=32) for i in range(64)}
        helper = SimpleNamespace(plan=SimpleNamespace(fast={}, base=base), graphs={})
        part = Partition(helper, Mock())
        with patch("mesh_balance.Joined") as joined:
            part.select([32] * 63 + [54])
            self.assertEqual(helper.graphs[64], joined.return_value)
            self.assertIs(helper.graphs[1], base[0, 0])
            part.close()
            self.assertIs(helper.graphs[64], base[63, 0])
            joined.return_value.close.assert_called_once()

    def test_no_transfer_on_low_memory(self):
        s = Mock()
        self.assertIsNone(supplemental(s, None, 3000, Mock(), Mock()))
        s.sendall.assert_not_called()
        self.assertEqual(activate(None, None, Mock()), 32)

    def test_refuse_wrong_supplement(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "demo.part"
            b = b"xyz"
            packet = struct.pack("!Q", len(b)) + b + hashlib.sha256(b).digest()
            with patch(
                "mesh_store.shutil.disk_usage",
                return_value=SimpleNamespace(free=4 << 30),
            ):
                for expected in ((4, "bad"), (3, "bad")):
                    self.assertRaises(
                        ValueError, store, p, io.BytesIO(packet), expected=expected
                    )
                    self.assertFalse(p.exists())

    def test_width_ack(self):
        e = ServerCoordinator.__new__(ServerCoordinator)
        e.plans = {"Server": dict(default_threads=9, logical=8)}
        a, b = socket.socketpair()
        with a, b:
            e.stream = a
            a.settimeout(1)
            self.assertRaises(ValueError, e.set_width, 10)
            send(b, b"W", bytes([8]))
            e.set_width(8)
            self.assertEqual(recv(b), (b"W", bytes([8])))
            self.assertEqual(e.plans["Server"]["threads"], 8)
            send(b, b"W", bytes([8]))
            self.assertRaises(ValueError, e.set_width, 9)

    def test_profile_exclusion(self):
        for options in (dict(grouped=True), dict(windowed=True), dict(balanced=1)):
            args = dict(balanced=True)
            args.update(options)
            self.assertRaises(ValueError, MeshSession, 5, Mock(), 1024, False, **args)
        for mode in (2, 3, 4, 6, 8):
            self.assertRaises(
                ValueError, MeshSession, mode, Mock(), 1024, False, balanced=True
            )
        with patch("chat_session.profile", return_value={}):
            self.assertTrue(MeshSession(7, Mock(), 1024, False, balanced=True).balanced)

    def test_studio_balance(self):
        panel = Panel()
        with (
            patch("chat_session.profile", return_value={}),
            patch.object(threading.Thread, "start"),
        ):
            panel.action(
                dict(
                    op="connect",
                    profile=5,
                    context=1024,
                    adaptive=False,
                    confirm=True,
                    balanced=True,
                )
            )
            self.assertTrue(panel.session.balanced)
            self.assertTrue(panel.state["balanced"])

    def test_layer_control_schema(self):
        names = [name for name, cols, rows in schema()]
        self.assertEqual(len(names), 1 + 20 * 12)
        self.assertEqual(len(set(names)), len(names))
        self.assertIn("blk.19.ffn_down.weight", names)
        self.assertNotIn("blk.20.ffn_down.weight", names)
