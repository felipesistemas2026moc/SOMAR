"""Self-contained scheduling challenge. The oracle never feeds the model."""

import re
from itertools import product

HOSTS = "WLS"
COSTS = ((6, 8, 10), (4, 9, 7), (8, 4, 6), (9, 4, 7), (12, 10, 5))


def costs(last):
    return COSTS[:-1] + ((12, 10, last),)


def score(assignment, last):
    if len(assignment) != 5 or set(assignment) - set(HOSTS):
        raise ValueError("assignment")
    loads = [0, 0, 0]
    for host, row in zip(assignment, costs(last)):
        i = HOSTS.index(host)
        loads[i] += row[i]
    return max(loads), sum(loads), loads


def oracle(last):
    return min(
        (*score(assignment, last)[:2], "".join(assignment))
        for assignment in product(HOSTS, repeat=5)
    )


def prompt(last):
    return (
        "PCs W,L,S em paralelo. Cada PC executa uma tarefa por vez. "
        "Atribua A,B,C,D,E uma vez cada. Minimize o maior tempo total por PC. "
        "Em empate minimize a soma. Responda somente com as cinco letras dos PCs na ordem ABCDE, "
        "sinal = e o tempo máximo. Segundos em W,L,S por tarefa: "
        + " ".join(
            key + "(" + ",".join(map(str, row)) + ")" for key, row in zip("ABCDE", costs(last))
        )
    )


def assess(text, last):
    # Fixed-length greedy decode masks the two EOS tokens. Grade only
    # the first non-empty line and retain the complete sampled text.
    best, total, answer = oracle(last)
    row = {
        "text": text,
        "optimal": answer,
        "optimal_max": best,
        "optimal_sum": total,
        "correct": False,
    }
    match = re.fullmatch(r"([WLS]{5})\s*=\s*(\d+)", text.strip().split("\n", 1)[0].strip())
    if match:
        got, reported = match.groups()
        longest, summed, loads = score(got, last)
        row.update(
            got=got,
            reported=int(reported),
            loads=loads,
            correct=(longest, summed) == (best, total) and int(reported) == longest,
        )
    return row
