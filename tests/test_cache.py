"""Offline checks. Set SOMAR_TEST_MOTOR and SOMAR_TEST_CACHE_LIB to include AVX2 tests."""

import ctypes as c
import io
import os
import random
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from cache_challenge import assess, oracle, score
from cache_cluster import OriginalGraph, common_prefix, cuts, generate
from cache_decode import Pipes, StaticOps
from cache_lab import Kernel, Motor, summarize
from matrix_link import recv, send


class CacheControls(unittest.TestCase):
    def test_challenge(self):
        self.assertEqual(oracle(5), (10, 23, "WWLLS"))
        self.assertEqual(oracle(19), (13, 33, "WWSSL"))
        self.assertEqual(score("WWSSL", 19), (13, 33, [10, 10, 13]))
        self.assertTrue(assess("WWSSL=13", 19)["correct"])
        for text in ["WWSSL=12", "WWLLS=10", "LSSLW=13", "WWSSL", "WWW=10"]:
            self.assertFalse(assess(text, 19)["correct"])

    def test_original_id(self):
        calls = []

        class Receiver:
            def start(self, *args):
                calls.append(args)

        p = Receiver()
        mapped = OriginalGraph(p, 64)
        mapped.start(192, b"data", 0, 0)
        self.assertEqual(calls, [(64, b"data", 0, 0)])
        with self.assertRaises(ValueError):
            mapped.start(129, b"data", 0, 0)

    def test_exact_coverage(self):
        for label, n in [("14", 54), ("32", 108)]:
            a, b, end = cuts("ffn", label, 0.38, 0.25)
            self.assertEqual(end, n)
            self.assertTrue(0 < a < b < end)
            self.assertEqual(
                list(range(a)) + list(range(a, b)) + list(range(b, end)), list(range(n))
            )
        for w, s in [(0, 0.2), (0.8, 0.4), (0.5, 0)]:
            with self.assertRaises(ValueError):
                cuts("ffn", "32", w, s)

    def test_prefix_never_skips_last_token(self):
        for old, new, expected in [
            ([1, 2, 3], [1, 2, 3], 2),
            ([1, 2, 3], [1, 2, 9, 3], 2),
            ([], [1, 2], 0),
            ([1, 2], [1], 0),
            ([1, 2], [1, 2, 3, 4], 2),
            ([5, 2], [1, 2], 0),
        ]:
            self.assertEqual(common_prefix(old, new), expected)
        for skip in [-1, 2, 3]:
            with self.assertRaises(ValueError):
                generate(None, "LWS", [2, 3], 4, "test", skip)

    def test_paired_symmetry(self):
        values = (8, 25, 43, -8, -25, -43)
        for x, y in [(-127, 127), (-127, -127), (3, 7), (0, 0), (17, 49)]:
            tab = [x * i + y * j for i in values[:3] for j in values]
            self.assertEqual(len(tab), 18)
            self.assertTrue(all(-32768 <= v < 32768 for v in tab))
            for i, u in enumerate(values):
                for j, v in enumerate(values):
                    slot = (i % 3) * 6 + j % 3 + 3 * ((i // 3) ^ (j // 3))
                    self.assertEqual(tab[slot] * (-1 if i > 2 else 1), x * u + y * v)

    def test_fixed_allocation(self):
        ops = StaticOps([object()])
        self.assertIs(ops[0], ops[1])
        self.assertEqual(len(list(ops)), 1)
        with self.assertRaises(IndexError):
            _ = ops[2]

    def test_transport(self):
        class Short(io.BytesIO):
            def write(self, b):
                return super().write(b[:3])

            def readinto(self, b):
                return super().readinto(b[:2])

        stream = Short()
        pipe = Pipes(stream, stream)
        send(pipe, b"X", b"payload")
        stream.seek(0)
        self.assertEqual(recv(pipe), (b"X", b"payload"))
        with self.assertRaises(EOFError):
            recv(pipe)

    def test_reject_timings(self):
        for costs in ([], [0], [1, -1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                summarize(costs)
        self.assertEqual(summarize([5, 3, 1]), 3)


@unittest.skipUnless(
    os.getenv("SOMAR_TEST_MOTOR") and os.getenv("SOMAR_TEST_CACHE_LIB"),
    "requires pinned CPU libraries",
)
class NativeCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motor = Motor(os.environ["SOMAR_TEST_MOTOR"], 1, "haswell")
        cls.lib = Kernel(cls.motor, Path(os.environ["SOMAR_TEST_CACHE_LIB"]))

    def test_invalid_weight_buffer(self):
        with self.assertRaises(ValueError):
            self.lib.convert(bytes(65), 1, 1, 1, False)
        with self.assertRaises(ValueError):
            self.lib.convert(bytes(66), 1, 1, 0, False)

    def test_entire_codebook(self):
        # All 256 * 128 combinations, varying scales and odd row/tile boundaries.
        b = bytearray()
        for i in range(1024):
            b.extend(struct.pack("<e", 0.03125 + (i % 11) / 32))
            for j in range(8):
                codes = [32 * i + 4 * j + z for z in range(4)]
                b.extend(v % 256 for v in codes)
                b.extend(
                    struct.pack(
                        "<I",
                        sum((v >> 8) << (z * 7) for z, v in enumerate(codes))
                        | ((i + j) % 16) << 28,
                    )
                )
        rows, nb = 512, 2
        rng = random.Random(3232)
        inputs = [rng.randint(-127, 127) for _ in range(512)]
        x = b"".join(
            struct.pack("<f256b16h", 0.25, *inputs[i : i + 256], *([0] * 16)) for i in (0, 256)
        )
        kernels = self.lib
        raw = bytes(b)

        def run(mem, mode, col):
            out = c.create_string_buffer(4 * rows)
            for start, end in [(0, 51), (51, rows)]:
                self.assertEqual(
                    kernels.run(kernels.dot, mem, x, out, rows, nb, start, end, mode, 37, 2, col), 0
                )
            return out.raw

        base = run(raw, 0, 0)
        self.assertNotEqual(base, bytes(len(base)))
        self.assertEqual(run(raw, 6, 0), base)
        for col in (0, 1):
            for fmt, modes in [(1, (1, 2, 4, 5)), (3, (3,))]:
                packed, _ = kernels.convert(raw, rows, nb, fmt, col)
                for mode in modes:
                    self.assertEqual(run(packed, mode, col), base, (mode, col))


if __name__ == "__main__":
    unittest.main()
