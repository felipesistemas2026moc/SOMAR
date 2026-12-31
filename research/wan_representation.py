"""Causal AniSora FFN channel selection and low-rank residual replay.

Run with python -m research.wan_representation TRACE MODELS ENGINE --gpu
The full renderer remains the reference. No predictions feed back into it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import wan_delta as d
from .wan_delta import CLOCK, PREFIX, GROUP, GROUPS, K, M


def column_energy(native, down):
    """Squared norms of W_down columns, without materializing the complete FP32 matrix."""
    if down.shape != (K, GROUPS, 210) or not down.flags.c_contiguous or down.dtype != np.uint8:
        raise ValueError('Expected contiguous Q6_K down weights')
    fn = d.w.api(native.base, 'dequantize_row_q6_K', None, d.w.P, d.w.P, d.w.N)
    result = np.zeros(M, np.float64)
    strip = np.empty((64, M), np.float32)
    for i in range(0, K, 64):
        fn(down[i].ctypes.data, strip.ctypes.data, strip.size)
        result += np.einsum('ij,ij->j', strip, strip)
    return result


def scores(x, y, bias, method, norms=None):
    """Rank a neuron by temporal change or by leave-one-step-out prediction error.

    The optional W_down factor is exact for the contribution of a single
    neuron. The sum of the scores ignores cross terms between different neurons.
    """
    if len(x) != PREFIX or y.shape[:2] != x.shape[:2] or y.shape[2] != bias.size:
        raise ValueError('Use only the four calibration steps')
    a = y + bias.reshape(-1)
    h = .5*a*(1+np.tanh(.79788456*a*(1+.044715*a*a)))
    if method in ('change', 'weighted'):
        change = np.diff(h, axis=0)
        score = np.einsum('ijk,ijk->k', change, change)
    elif method == 'residual':
        score = np.zeros(h.shape[-1], np.float64)
        for i in range(PREFIX):
            previous = x.copy()
            previous[i] = 0
            coeff = d.input_coefficients(previous, x[i])
            coeff[:, i] = 0
            delta = h[i] - d.predict_cold(h, coeff)
            score += np.einsum('ij,ij->j', delta, delta)
    else:
        raise ValueError('Unknown ranking method')
    if method != 'change':
        if norms is None or norms.shape != score.shape or (norms < 0).any():
            raise ValueError('Need squared down column norms')
        score = score * norms
    if not np.isfinite(score).all():
        raise ArithmeticError('Nonfinite channel scores')
    return score


def choose(score, count, individual):
    if score.shape != (M,) or not 0 < count < GROUPS:
        raise ValueError('Expected one score per neuron and 1 to 53 groups')
    width = 1 if individual else GROUP
    energy = score.reshape(-1, width).sum(axis=1)
    order = np.argsort(-energy, kind='stable')
    return np.sort(order[:count*GROUP//width])


def heldout_share(y, bias, ids, individual):
    """Post-hoc fraction of squared activation changes. Never drives selection."""
    if len(y) != 8:
        raise ValueError('Need all eight steps to audit concentration')
    a = y + bias.reshape(-1)
    delta = np.diff(.5*a*(1+np.tanh(.79788456*a*(1+.044715*a*a))), axis=0)
    energy = np.einsum('ijk,ijk->ik', delta, delta)
    energy = energy.reshape(len(delta), -1, 1 if individual else GROUP).sum(axis=2)
    def share(e):
        return round(100*float(e[:, ids].sum())/max(float(e.sum()), 1.e-15), 4)
    return {'prefix': share(energy[:PREFIX-1]), 'heldout': share(energy[PREFIX-1:])}


def fit_skip(x, cold, ridge=.01):
    """Fit anchored differences using the dual ridge solution.

    X and cold contain only prefix steps. Store W_skip as two small factors
    R.T and C. The last calibration frame is a separate anchor per position.
    """
    if (len(x) != PREFIX or x.shape[:2] != cold.shape[:2] or x.ndim != 3
            or cold.ndim != 3 or not 0 < ridge < np.inf):
        raise ValueError('Invalid prefix or regularizer')
    r = (x[:-1] - x[-1]).reshape(-1, x.shape[-1])
    target = (cold[:-1] - cold[-1]).reshape(len(r), -1)
    gram = r.astype(np.float64) @ r.T
    gram.flat[::len(r)+1] += ridge * max(np.trace(gram)/len(r), 1.e-10)
    c = np.linalg.solve(gram, target)
    if not np.isfinite(c).all():
        raise ArithmeticError('Invalid residual factors')
    return r.T.copy(), c.astype(np.float32)


def pack_benchmark(op, ids, rounds, *, groups=False):
    """Compare validated end-to-end preparation paths. Exclude evaluation from timers."""
    if rounds < 1 or op.quantized:
        raise ValueError('Use an OpenCL replay and positive rounds')
    def prepare(fn):
        t = CLOCK()
        part = fn(ids)
        op.queue.finish()
        ms = (CLOCK()-t)*1000
        # All 8 steps, each with 48 positions. Check every output element.
        t = CLOCK()
        values = np.stack([op.product(part, i) for i in range(8)])
        return values, ms, (CLOCK()-t)*1000

    methods = ({key: lambda i, key=key: op.partition(i, layout=key)
                for key in ('host', 'indexed', 'gather')}
               if groups else {'host': op.host_partition, 'resident': op.neuron_partition})
    trials = {key: [] for key in methods}
    compute = {key: [] for key in methods}
    first = {}
    control = None
    for i in range(rounds+1):
        for key in (list(methods) if i%2 == 0 else reversed(methods)):
            result, ms, run_ms = prepare(methods[key])
            if control is None:
                control = result
            if not np.array_equal(result, control):
                raise ArithmeticError('Reordered projections disagree')
            if not i:
                first[key] = [round(ms, 3), round(run_ms, 3)]
            else:
                trials[key].append(ms)
                compute[key].append(run_ms)
    median = {k: float(np.median(t)) for k, t in trials.items()}
    total = {k: float(np.median(np.add(trials[k], compute[k]))) for k in methods}
    candidate = 'indexed' if groups else 'resident'
    def rounded(data):
        return {key: np.round(values, 4).tolist() for key, values in data.items()}
    return dict(first_ms=first, trials_ms=rounded(trials), median_ms=rounded(median),
                run_ms=rounded(compute), median_total_ms=rounded(total),
                saved_pct=round(100*(1-median[candidate]/median['host']), 2),
                saved_total_pct=round(100*(1-total[candidate]/total['host']), 2),
                equal_elements_per_trial=control.size)


def compare(op, x, y, z, count, method, rounds):
    """Keep scoring, packing, history creation and factorization on the bill."""
    if len(x) != 8 or len(y) != 8 or len(z) != 8 or rounds < 1:
        raise ValueError('Expected eight steps and positive rounds')
    # Both paths already computed four full outputs. The selection uses
    # recorded pre-bias CPU activations, including when testing OpenCL.
    prefix = np.stack([op.product(op.full, i) for i in range(PREFIX)])
    start = CLOCK()
    norm = None if method == 'change' else column_energy(op.native, op.raw[2])
    t1 = CLOCK()
    score = scores(x[:PREFIX], y[:PREFIX], op.raw[1], method, norm)
    ids = choose(score, count, not op.quantized)
    t2 = CLOCK()
    part = op.partition(ids) if op.quantized else op.neuron_partition(ids)
    t3 = CLOCK()
    # Only one partial projection needs to be packed. Recover the complementary
    # contribution by subtracting the active branch from the full prefix.
    history = prefix - np.stack([op.product(part, i) for i in range(PREFIX)])
    t4 = CLOCK()
    left, right = fit_skip(x[:PREFIX], history)
    end = CLOCK()

    def run(mode):
        out = []
        for i in range(PREFIX, len(x)):
            if mode == 'full':
                row = op.product(op.full, i)
            else:
                row = op.product(part, i)
                if mode == 'position':
                    coeff = d.input_coefficients(x[:PREFIX], x[i])
                    row += d.predict_cold(history, coeff)
                else:
                    row += history[-1] + ((x[i]-x[PREFIX-1]) @ left) @ right
            out.append(row)
        return np.stack(out)

    results, obs = d.timed_series({k: lambda k=k: run(k) for k in ('full','position','skip')}, rounds)
    control = d.error(z[PREFIX:], results['full'])
    if op.quantized and control['max'] > .002:
        raise ArithmeticError('CPU path does not reproduce capture')
    baseline = float(np.median(obs['full']))
    stats = {}
    extra = {'full': 0., 'position': 1000*(t4-start), 'skip': 1000*(end-start)}
    for name, values in obs.items():
        ms = float(np.median(values))
        stats[name] = dict(ms=round(ms, 3), prep_ms=round(extra[name], 3),
                           saved_pct=round(100*(1-ms/baseline), 2),
                           net_ms=round(ms+extra[name], 3),
                           trials_ms=[round(v, 3) for v in values],
                           **d.error(results['full'], results[name]))
    return dict(ranking=method, individual=not op.quantized, count=count, rank_limit=len(right),
                change_share_pct=heldout_share(y,op.raw[1],ids,not op.quantized),
                norms_ms=round(1000*(t1-start), 3), rank_ms=round(1000*(t2-t1), 3),
                pack_ms=round(1000*(t3-t2), 3), history_ms=round(1000*(t4-t3), 3),
                fit_ms=round(1000*(end-t4), 3), control_vs_trace=control, stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'models', 'engine'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--layer', type=int, choices=tuple(d.EXTRA), default=5)
    parser.add_argument('--count', type=int, default=27, help='Active width in multiples of 256')
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--packing-only', action='store_true')
    parser.add_argument('--groups', action='store_true', help='Compare indexed and copied GPU groups')
    methods = ('change', 'weighted', 'residual')
    parser.add_argument('--rankings', nargs='+', choices=methods, default=methods)
    a = parser.parse_args()
    if min(a.threads, a.rounds) < 1 or not 0 < a.count < GROUPS or a.gpu_index < 0:
        parser.error('Check threads, rounds, count and device index')
    if a.packing_only and not a.gpu:
        parser.error('Use --gpu to compare weight layouts')
    if a.groups and not a.packing_only:
        parser.error('Use --groups with --packing-only')
    x, y, z, q = d.read_trace(a.trace, a.layer, 8)
    native = d.w.Native(a.engine, a.threads, True, d.LAYOUT)
    native.enable_workspace()
    raw = d.weights(a.models, a.layer)
    if a.gpu:
        from .wan_delta_gpu import GPU
        op = GPU(native, raw, q, a.gpu_index)
    else:
        op = d.CPU(native, raw, q)
    if a.packing_only:
        ids = choose(scores(x[:PREFIX], y[:PREFIX], raw[1], 'change'), a.count, not a.groups)
        print(json.dumps(pack_benchmark(op, ids, a.rounds, groups=a.groups)), flush=True)
        return
    if a.gpu:
        # Compile each required shape once, independent of the chosen ranking.
        start = CLOCK()
        trial = op.neuron_partition(np.arange(a.count*GROUP))
        op.product(trial, 0)
        del trial
        print(json.dumps(dict(layout_warmup_ms=round(1000*(CLOCK()-start), 3))), flush=True)
    for method in a.rankings:
        print(json.dumps(compare(op, x, y, z, a.count, method, a.rounds)), flush=True)


if __name__ == '__main__':
    main()
