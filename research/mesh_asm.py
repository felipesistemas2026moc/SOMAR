"""Compare bitwise output and median execution cost, excluding Python calls."""

import ctypes as c
import random
import statistics
import struct
import sys
import time

from native_step import D, I, P, library


def run(folder, log=print):
    lib = library(folder)
    repeat = lib.somar_repeat
    repeat.argtypes = [P, P, P, P, P, I]
    repeat.restype = I
    rng = random.Random(109)
    funcs = [lib.somar_finish, lib.somar_finish_asm]
    for nodes in (2, 3):
        samples = [[], []]
        rounds = 21
        iterations = 4000
        for i in range(rounds):
            seed, local, peer, other = [
                struct.pack(f"<{D}f", *(rng.uniform(-1, 1) for j in range(D))) for k in range(4)
            ]
            buf = c.create_string_buffer(seed)
            outputs = []
            for idx in (0, 1) if i % 2 == 0 else (1, 0):
                c.memmove(buf, seed, len(seed))
                start = time.perf_counter_ns()
                code = repeat(
                    c.cast(funcs[idx], P),
                    buf,
                    local,
                    peer,
                    other if nodes == 3 else None,
                    iterations,
                )
                elapsed = (time.perf_counter_ns() - start) / iterations
                if code:
                    raise RuntimeError("reduction")
                outputs.append(buf.raw)
                samples[idx].append(elapsed)
            if outputs[0] != outputs[1]:
                raise ArithmeticError("assembly divergence")
        c_ns, asm_ns = map(statistics.median, samples)
        log(
            {
                "nodes": nodes,
                "pairs": rounds,
                "iterations": iterations,
                "c_ns": round(c_ns, 2),
                "asm_ns": round(asm_ns, 2),
                "asm_wins": sum(b < a for a, b in zip(*samples)),
                "ms_saved_per_token": round((c_ns - asm_ns) * 64e-6, 6),
            }
        )


if __name__ == "__main__":
    run(sys.argv[1])
