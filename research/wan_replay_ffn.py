"""Test whole-FFN reuse using a 64-column pilot of its FIRST projection.

python -m research.wan_replay_ffn TRACE MODEL_DIR ENGINE_DIR
The other three layers use captured values for error analysis only.
Weights, quantized activations and scratch are resident for CPU timings.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import wan_live as w
from .wan_forecast import LAYERS, read_trace, relative_rows
from .wan_replay import CPU, IDS, K, LAYOUT, M, load_weights


def replay(rows, full, probe, limit):
    """Refresh each row and its anchor together on rejection."""
    outputs, masks = [], []
    anchor = None
    for step, count in enumerate(rows):
        ids = np.arange(count)
        keep = np.zeros(count, bool)
        if limit is not None:
            pilot = probe(step)
            if anchor is None:
                anchor = pilot.copy()
            else:
                keep = relative_rows(pilot, anchor) <= limit
                anchor[~keep] = pilot[~keep]
        if keep.any():
            result = outputs[-1].copy()
            if not keep.all():
                result[~keep] = full(step, ids[~keep])
        else:
            result = full(step, None)
        outputs.append(result)
        masks.append(keep)
    return outputs, masks


def scores(reference, results, masks, limit):
    orig, pred = np.concatenate(reference), np.concatenate(results)
    used = np.concatenate(masks)
    err = relative_rows(orig, pred)
    if not np.isfinite(err).all() or not np.array_equal(orig[~used],pred[~used]):
        raise ArithmeticError('Mismatch on fully computed rows')
    return dict(kept=int(used.sum()), l2_pct=round(float(100*np.linalg.norm(orig-pred)/np.linalg.norm(orig)),3),
                p95_pct=round(float(100*np.percentile(err,95)),3),
                above=int((err[used]>limit).sum()) if limit is not None else 0)


def measure(trace, models, engine, rounds, threads):
    limits = [None,.05,.1,.15,.2,.3]
    for layer in LAYERS:
        _,y,z,_ = read_trace(trace, layer, 8)
        counts = [len(frame) for frame in y]
        def observed(step, ids):
            return z[step] if ids is None else z[step,ids]
        def probe(step):
            return y[step][:,IDS]
        print(json.dumps(dict(layer=layer, offline_ffn={
            str(t):scores(z,*replay(counts,observed,probe,t),t) for t in limits[1:]})), flush=True)

    _, _, z, q = read_trace(trace,5,8)
    counts = [len(frame) for frame in q]
    up = load_weights(models)
    with (models / LAYOUT.file).open('rb') as f:
        table = w.ranges_for_fastwan(f, LAYOUT)
        if table[1138][0] != 'blocks.5.ffn.2.weight':
            raise ValueError('Wrong second projection')
        f.seek(table[1136][1]-4*M)
        bias = f.read(4*M)
        down = w.read_matrix(f, table[1138], LAYOUT)
    if (hashlib.sha256(bias).hexdigest() != '97c753acdbdc2bc7d566b48d9df2a8e2f85b76181594ce1b2b8c890ce64cc3f2'
            or hashlib.sha256(down).hexdigest() != '6be86e657ff2fc64bd29af6e07eb38c1716391267c0f9b073d529b51ed51d66b'):
        raise ValueError('Unrecognized FFN weights')
    native = w.Native(engine, threads, True, LAYOUT)
    native.enable_workspace()
    pilot = CPU(native,up)

    def compute(step, ids):
        x = q[step] if ids is None else q[step,ids]
        # Very small remainders switch GGML's reduction order before Q8_K.
        # Fill the last group with copies to preserve the reference path.
        rows = len(x)
        if rows < 8:
            x = np.concatenate((x, np.repeat(x[-1:], 8-rows, axis=0)))
        out = np.empty((len(x), K), np.float32)
        native.project(up,x.ctypes.data,out.ctypes.data,K,M,len(x),bias,down)
        return out[:rows]

    def sample(step):
        return pilot(q[step],True)

    elapsed = {limit:[] for limit in limits}
    details = {}
    for trial in range(rounds+1):
        for limit in (limits if trial%2 else reversed(limits)):
            start = perf_counter()
            data, masks = replay(counts, compute, sample, limit)
            ms = 1000*(perf_counter()-start)
            if trial:
                elapsed[limit].append(ms)
            else:
                details[limit] = scores(z,data,masks,limit)
    for t,values in elapsed.items():
        print(json.dumps(dict(limit=t,block=5,median_ms=round(float(np.median(values)),3),
                              trials_ms=[round(v,2) for v in values],**details[t])),flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for key in ('trace','models','engine'):
        args.add_argument(key,type=Path)
    args.add_argument('--rounds',type=int,default=5)
    args.add_argument('--threads',type=int,default=6)
    opts = args.parse_args()
    if min(opts.rounds,opts.threads) <= 0:
        args.error('Use positive counts')
    measure(opts.trace,opts.models,opts.engine,opts.rounds,opts.threads)
