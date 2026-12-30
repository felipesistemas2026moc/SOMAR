"""Offline checks for the experimental three-CPU path, without a model or a socket listener."""

import hashlib
import itertools
import json
import math
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from matrix import D, V, combine, layout, spans, split, winner
from matrix_decode import alloc, placement
from matrix_lab import err
from matrix_link import HEADER, LIMIT, Worker, cache_valid, read, recv, send
from matrix_policy import LayerPolicy, choose, learn
from matrix_speculate import accept, schema, steps
from matrix_stream import schedule


class Matrix(unittest.TestCase):
    def test_per_layer_policy(self):
        policy = LayerPolicy(2)
        self.assertEqual(policy.route("A", 0), "LWS")
        with self.assertRaises(ValueError):
            policy.freeze()
        # Different first observation on purpose. The first position is warmup.
        for i, control in enumerate(("L", "LW", "LWS")):
            for j, triple in enumerate(((4, 5, 6), (6, 5, 4), (6, 2, 4))):
                for t in [50 - i, *([triple[i]] * 4)]:
                    policy.observe(control, j, t)
        self.assertEqual(policy.freeze(), ["L", "LWS", "LW"])
        copy = LayerPolicy(2, json.loads(json.dumps(policy.plan)))
        self.assertEqual(copy.route("A", -1), "LW")
        self.assertEqual(copy.route("LW", 0), "LW")
        policy.observe("LWS", 0, 0.1)
        self.assertEqual(policy.route("A", 0), "L")
        with self.assertRaises(ValueError):
            LayerPolicy(2, ["L", "LWS", "W"])
        with self.assertRaises(ValueError):
            LayerPolicy(2, [])

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory(prefix="somar-test-") as d:
            digest = hashlib.sha256(b"weights").hexdigest()
            path = Path(d) / digest
            self.assertFalse(cache_valid(path, 7, digest))
            path.write_bytes(b"weights")
            self.assertTrue(cache_valid(path, 7, digest))
            self.assertFalse(cache_valid(path, 4, digest))
            path.write_bytes(b"corrupt")
            self.assertFalse(cache_valid(path, 7, digest))

    def test_tensor_axes(self):
        for model, n in [("14", 54), ("32", 108)]:
            self.assertEqual(spans("ffn", model), n)
            for k in range(1, n + 1):
                partitions = split(n, [1] * k)
                self.assertEqual(partitions[0][0], 0)
                self.assertEqual(partitions[-1][1], n)
                self.assertTrue(all(r == a for (_, r), (a, _) in itertools.pairwise(partitions)))
                for left, right in partitions:
                    self.assertLess(left, right)
                    gate, up, down = layout("ffn", left, right)
                    self.assertEqual(gate[1:], up[1:])
                    self.assertEqual(gate[1:3], down[1:3][::-1])
                    self.assertEqual((gate[3], down[3]), ("row", "col"))
                    self.assertEqual(gate[-1], down[-1])
                    self.assertEqual(gate[-1], left * 256)

    def test_gqa(self):
        cuts = split(spans("att", "32"), [3, 3, 2])
        self.assertEqual(len(cuts), 3)
        for lo, hi in cuts:
            q, _, k, _, v, _, o = layout("att", lo, hi)
            self.assertEqual(q[2], k[2] * 5)
            self.assertEqual(q[2], o[1])
            self.assertEqual(k[2], v[2])
            self.assertEqual(o[1] % 256, 0)
            self.assertEqual(o[-1] % 256, 0)
        self.assertEqual(sum(layout("att", l, r)[0][2] for l, r in cuts), D)

    def test_vocab(self):
        cuts = split(spans("out", "14"), [1] * 3)
        self.assertEqual([layout("out", *p)[0][2] for p in cuts], [50688] * 3)
        self.assertEqual(cuts[-1][1] * 256, V)
        self.assertEqual(winner([(2.0, 55), (2.0, 7), (1.0, 1)]), (2.0, 7))
        x = [struct.pack("<fi", a, b) for a, b in [(-1.0, 0), (2.0, 9), (3.0, 10)]]
        self.assertEqual(combine("out", x), x[2])
        for score, idx in [(math.nan, 0), (0, V), (math.inf, 0)]:
            with self.assertRaises(ValueError):
                winner([(score, idx)])

    def test_invalid_split(self):
        for n, shares in [(1, [1, 1]), (2, []), (3, [0, 1]), (5, [math.nan])]:
            with self.assertRaises(ValueError):
                split(n, shares)
        with self.assertRaises(ValueError):
            spans("ffn", "05")
        with self.assertRaises(ValueError):
            layout("att", 1, 1)
        with self.assertRaises(ValueError):
            alloc(54, 0.75, 0.35)

    def test_reserve(self):
        self.assertEqual(placement("BASE", 75), ("LWS", 0))
        self.assertEqual(placement("RESERVE", 40), ("LWS", 1))
        self.assertEqual(placement("LWS", 69), ("LWS", 0))
        self.assertEqual(placement("LWS", 70), ("LWS", 1))
        with self.assertRaises(ValueError):
            placement("A", 50)
        for n in (54, 108):
            normal, hot = alloc(n, 0.245, 0.32)
            self.assertTrue(all(a < b for a, b in zip(normal, hot)))
            for w, s in (normal, hot):
                cuts = [(0, w), (w, n - s), (n - s, n)]
                self.assertEqual([i for l, r in cuts for i in range(l, r)], list(range(n)))
                stages = schedule(n, cuts, 4)
                self.assertEqual(
                    [i for blocks in stages for l, r in blocks for i in range(l, r)], list(range(n))
                )
        with self.assertRaises(ValueError):
            schedule(10, [(0, 7), (6, 10)], 2)

    def test_vector_sum(self):
        x = struct.pack(f"<{D}f", *([2.0] * D))
        y = struct.pack(f"<{D}f", *([6.0] * D))
        self.assertEqual(combine("ffn", [x] * 3), y)
        self.assertEqual(err("att", y, y), 0.0)
        with self.assertRaises(ValueError):
            combine("ffn", [x, x[:-4]])

    def test_speculation(self):
        self.assertEqual(accept([1, 2], [1, 2, 3]), ([1, 2, 3], 2))
        self.assertEqual(accept([1, 2], [4, 3, 2]), ([4], 0))
        self.assertEqual(accept([1, 2], [1, 3, 2]), ([1, 3], 1))
        self.assertEqual(accept([], [1]), ([1], 0))
        with self.assertRaises(ValueError):
            accept([2], [2])
        for count in range(1, 40):
            self.assertEqual(
                [x for i, data in steps(list(range(count))) for x in data], list(range(count))
            )

    def test_draft_catalog(self):
        first = list(schema(0, 14))
        second = list(schema(14, 48))
        self.assertEqual(first + second, list(schema(0, 48)))
        self.assertEqual(len({q[0] for q in first + second}), 579)
        with self.assertRaises(ValueError):
            list(schema(0, 49))

    def test_frames(self):
        a, b = socket.socketpair()
        with a, b:
            send(a, b"E", b"abc")
            self.assertEqual(recv(b), (b"E", b"abc"))
            a.sendall(HEADER.pack(b"X", LIMIT + 1))
            with self.assertRaises(ValueError):
                recv(b)
            a.close()
            with self.assertRaises(EOFError):
                read(b, 1)

    def test_corrupt_request(self):
        # Validate shape and budget before allocating any native tensors.
        worker = object.__new__(Worker)
        worker.chunks = {}
        worker.m = Mock()
        worker.m.row.return_value = 32
        worker.used = worker.limit = 0
        with self.assertRaises(MemoryError):
            worker.register(None, [0, "out", "32", 0, 1, [13], "11" * 32])
        for case in [(-1, 1, 13), (0, 595, 13), (0, 1, 4000)]:
            l, r, ty = case
            with self.assertRaises(ValueError):
                worker.register(None, [0, "out", "32", l, r, [ty], "11" * 32])

    def test_selection(self):
        times = {
            "L": [5.0] * 5,
            "W": [7.0] * 5,
            "S": [6.0] * 5,
            "LW": [4.0, 4.0, 6.0, 6.0, 4.0],
            "LWS": [2.0] * 5,
        }
        err = {k: 0.0 for k in times}
        err["LWS"] = 0.01
        self.assertEqual(choose(times, err)["choice"], "LW")
        self.assertEqual(choose(times, err, required=0.8)["choice"], "L")
        invalid = dict(times, LW=[4.0, 4.0])
        with self.assertRaises(ValueError):
            choose(invalid, err)
        row = {
            "model": "32",
            "kind": "out",
            "times": times,
            "error": err,
            "cuts": {"LW": [1, 2], "LWS": [0, 1, 2]},
        }
        profile = {"32": {"out": {"cpu": [1, 2, 3], "cuts": row["cuts"]}}}
        self.assertEqual(learn([json.dumps(row)], profile)["32"]["out"]["choice"], "LW")
        profile["32"]["out"]["cuts"] = dict(row["cuts"], LW=[2, 1])
        with self.assertRaises(ValueError):
            learn([json.dumps(row)], profile)


if __name__ == "__main__":
    unittest.main()
