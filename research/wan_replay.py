"""Replay one AniSora projection. No denoising or production cache writes.

python -m research.wan_replay TRACE MODEL_DIR ENGINE_DIR [--gpu]
Weights are resident. Include input transfers, pilot, fallback, output transfers
and CPU decisions. GPU uses OpenCL FP32 with dequantized Q4_K/Q8_K operands.
CPU uses GGML directly. Compare each variant ONLY with its own backend.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import wan_live as w
from .wan_forecast import PILOT_WIDTH, read_trace, relative_rows

LAYOUT = w.ANI_LAYOUT
K, M = LAYOUT.width, LAYOUT.hidden
IDS = np.arange(PILOT_WIDTH) * M // PILOT_WIDTH
WEIGHTS = {
    0: (16, 'a58a5f80bc06f46b7079b04d4e422212f1f772669d7efe183cdb05334d15f826'),
    5: (1136, 'ab92754b04a6a8a25409487c0893b0457a63afcb6b548a843e6c3c0fa0775163'),
    19: (368, '559f413bd9853f79dbb97b00c43f60723b87a0c39285dcd8841c165685d8d8ae'),
    39: (1072, 'a5725c07099b83f7a9170dc61e1eef617db68b33aa5b03d7494460657e23ffa7'),
}


def load_weights(model_dir, layer=5):
    slot, digest = WEIGHTS[layer]
    with (model_dir / LAYOUT.file).open('rb') as f:
        table = w.ranges_for_fastwan(f, LAYOUT)
        if table[slot][0] != f'blocks.{layer}.ffn.0.weight':
            raise ValueError('Wrong projection')
        weights = w.read_matrix(f, table[slot], LAYOUT)
    if hashlib.sha256(weights).hexdigest() != digest:
        raise ValueError(f'Unexpected block {layer} weights')
    return weights


class CPU:
    def __init__(self, native, weights):
        self.native = native
        stride = LAYOUT.weight_length(K, 1)
        self.full = weights
        self.pilot = b''.join(weights[i*stride:(i+1)*stride] for i in IDS)

    def __call__(self, packed, pilot=False):
        result = np.empty((len(packed), PILOT_WIDTH if pilot else M), np.float32)
        self.native.project(self.pilot if pilot else self.full, packed.ctypes.data,
                            result.ctypes.data, K, result.shape[1], len(packed))
        return result


# Each work item computes four adjacent columns for a group of rows.
# No approximate math flags. One FP32 FMA per element per inner iteration.
SOURCE = """
__kernel void product(__global const float *x, __global const float4 *w,
                      __global float4 *y, const int rows) {
    const int col = get_global_id(0), row = get_global_id(1)*GROUP;
    const int pitch = get_global_size(0);
    float4 acc[GROUP];
    for(int r=0;r<GROUP;++r) acc[r]=(float4)(0.f);
    for(int i=0;i<WIDTH;++i){
        const float4 value = w[i*pitch+col];
        for(int r=0;r<GROUP;++r)
            acc[r]=fma((float4)(x[min(row+r,rows-1)*WIDTH+i]),value,acc[r]);
    }
    for(int r=0;r<GROUP;++r)
        if(row+r<rows) y[(row+r)*pitch+col]=acc[r];
}
"""


def unpack(native, kind, packed, rows):
    arr = np.empty((rows, K), np.float32)
    fn = w.api(native.base, 'dequantize_row_'+kind, None, w.P, w.P, w.N)
    fn(packed, arr.ctypes.data, arr.size)
    return arr


STRIP = """
// One 64-column strip per workgroup. Weights are prepacked as [strip,K,16,4].
__kernel void strip(__global const float8 *x, __global const float4 *w,
                    __global float4 *y, const int rows){
    int c=get_global_id(0), t=get_global_id(1), tx=get_local_id(0);
    int pitch=get_global_size(0);
    int offset=get_group_id(0)*WIDTH*16+tx;
    float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
    #pragma unroll 4
    for (int i=0;i<WIDTH;++i){
        float4 b=w[offset+i*16];
        float8 a=x[t*WIDTH+i];
        a0=fma((float4)a.s0,b,a0);
        a1=fma((float4)a.s1,b,a1);
        a2=fma((float4)a.s2,b,a2);
        a3=fma((float4)a.s3,b,a3);
        a4=fma((float4)a.s4,b,a4);
        a5=fma((float4)a.s5,b,a5);
        a6=fma((float4)a.s6,b,a6);
        a7=fma((float4)a.s7,b,a7);
    }
    int off=t*8*pitch+c;
    y[off]=a0; y[off+pitch]=a1;
    y[off+2*pitch]=a2; y[off+3*pitch]=a3;
    y[off+4*pitch]=a4; y[off+5*pitch]=a5;
    y[off+6*pitch]=a6; y[off+7*pitch]=a7;
}"""


class GPU:
    def __init__(self, native, weights, rows, device_index):
        import pyopencl as cl
        self.cl = cl
        devices = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
        if not 0 <= device_index < len(devices):
            raise RuntimeError('OpenCL GPU unavailable')
        device = devices[device_index]
        print(json.dumps(dict(device=device.name, driver=device.driver_version)), flush=True)
        ctx = cl.Context([device])
        self.queue = cl.CommandQueue(ctx)
        flags = cl.mem_flags
        self.rows = rows
        padded = (rows + 7) // 8 * 8
        self.x = cl.Buffer(ctx, flags.READ_ONLY, padded*K*4)
        self.y = cl.Buffer(ctx, flags.WRITE_ONLY, padded*M*4)
        raw = unpack(native, 'q4_K', weights, M)
        self.weights = {}
        for pilot, matrix in [(True, raw[IDS]), (False, raw)]:
            self.weights[pilot] = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR,
                                            hostbuf=np.ascontiguousarray(matrix.T))
        self.kernels = {}
        for group in (1, 4, 8):
            program = cl.Program(ctx, SOURCE).build(options=[f'-DGROUP={group}', f'-DWIDTH={K}'])
            self.kernels[group] = cl.Kernel(program, 'product')
        self.group = 4
        # A separate allocation for benchmarking only. Production would store
        # one layout. The packed variant reads each 64-column strip in order.
        self.strip_weights = {}
        for pilot, matrix in [(True, raw[IDS]), (False, raw)]:
            data = np.ascontiguousarray(matrix.reshape(-1,64,K).transpose(0,2,1))
            self.strip_weights[pilot] = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR,
                                                 hostbuf=data)
        program = cl.Program(ctx, STRIP).build(options=[f'-DWIDTH={K}'])
        self.strip = cl.Kernel(program, 'strip')

    def __call__(self, x, pilot=False):
        if x.dtype != np.float32 or not x.flags.c_contiguous or x.shape[1:] != (K,) or not 0 < len(x) <= self.rows:
            raise ValueError('Invalid OpenCL input')
        width = PILOT_WIDTH if pilot else M
        out = np.empty((len(x), width), np.float32)
        g = self.group
        if g == 'strip':
            chunks = (len(x)+7)//8
            if len(x)%8:
                x = np.pad(x, ((0,8-len(x)%8),(0,0)))
            packed = np.ascontiguousarray(x.reshape(-1,8,K).transpose(0,2,1))
            local = max(i for i in range(1, min(6,chunks)+1) if chunks % i == 0)
            self.cl.enqueue_copy(self.queue, self.x, packed, is_blocking=False)
            self.strip(self.queue, (width//4,chunks), (16,local), self.x,
                       self.strip_weights[pilot], self.y, np.int32(len(out)))
            self.cl.enqueue_copy(self.queue, out, self.y, is_blocking=True)
            return out
        shape = (width//4, (len(x)+g-1)//g)
        self.cl.enqueue_copy(self.queue, self.x, x, is_blocking=False)
        self.kernels[g](self.queue, shape, (16, 1), self.x, self.weights[pilot], self.y,
                        np.int32(len(x)))
        self.cl.enqueue_copy(self.queue, out, self.y, is_blocking=True)
        return out


def replay(op, frames, threshold, ids=IDS, *, anchored=True):
    """Compare against the pilot at the last full update of each individual row.

    The rolling control compares to last step's pilot, even for stale rows.
    Captured inputs stay fixed, so this is not a test of downstream drift.
    """
    outputs = []
    reused = []
    anchor = None
    for x in frames:
        if not outputs or threshold is None:
            y = op(x)
            keep = np.zeros(len(x), dtype=bool)
        else:
            pilot = op(x, True)
            previous = outputs[-1]
            keep = relative_rows(pilot, anchor if anchored else previous[:, ids]) <= threshold
            if keep.any():
                y = previous.copy()
                if not keep.all():
                    y[~keep] = op(x[~keep])
                y[np.ix_(keep, ids)] = pilot[keep]
            else:
                y = op(x)
        if threshold is not None and anchored:
            if anchor is None:
                anchor = y[:, ids].copy()
            else:
                anchor[~keep] = y[np.ix_(~keep, ids)]
        if not np.isfinite(y).all():
            raise ArithmeticError('Invalid output')
        outputs.append(y)
        reused.append(keep)
    return outputs, reused


def assess(reference, outputs, masks, threshold, ids=IDS):
    ref = np.concatenate(reference)
    out = np.concatenate(outputs)
    hidden = np.ones(ref.shape[1], bool)
    hidden[ids] = False
    error = relative_rows(ref[:, hidden], out[:, hidden])
    accepted = np.concatenate(masks)
    # GGML can select a different accumulation order for a smaller tail.
    # Keep the observed drift in the report even when below tolerance.
    drift = relative_rows(ref[~accepted], out[~accepted]).max(initial=0.)
    if not np.isfinite(drift) or drift > 1.e-6:
        raise ArithmeticError('Fallback differs from the reference')
    return dict(rows=len(out), kept=int(accepted.sum()), max_fallback_l2=float(drift),
                over_limit=int((error[accepted] > threshold).sum()) if threshold is not None else 0,
                p95_pct=float(np.percentile(error, 95)*100), max_pct=float(error.max()*100),
                l2_pct=float(100*np.linalg.norm(out-ref)/np.linalg.norm(ref)))


def benchmark(op, frames, expected, rounds, group, anchored):
    reference, _ = replay(op, frames, None)
    delta = np.linalg.norm(np.stack(reference)-expected)/np.linalg.norm(expected)
    if not np.isfinite(delta) or delta > 1.e-4:
        raise ArithmeticError(f'Wrong projection, relative error {delta}')
    print(json.dumps(dict(reference_l2=float(delta), steps=len(frames), rows=len(frames[0]),
                          anchored=anchored)), flush=True)
    if isinstance(op, GPU):
        timings = {1: [], 4: [], 8: [], 'strip': []}
        for r in range(rounds+1):
            for g in (list(timings) if r%2 else list(reversed(timings))):
                op.group = g
                start = perf_counter()
                y = op(frames[-1])
                elapsed = perf_counter() - start
                if not np.array_equal(reference[-1], y):
                    raise ArithmeticError('Grouping changed the answer')
                if r:
                    timings[g].append(1000*elapsed)
        print(json.dumps(dict(group_ms={g:round(float(np.median(t)),3) for g,t in timings.items()})), flush=True)
        op.group = group
    thresholds = [None, .01, .05, .10, .15, .20, .30]
    times = {limit: [] for limit in thresholds}
    metrics = {}
    for r in range(rounds+1):
        for limit in (thresholds if r%2 else reversed(thresholds)):
            start = perf_counter()
            result, accepted = replay(op, frames, limit, anchored=anchored)
            elapsed = perf_counter() - start
            if r:
                times[limit].append(elapsed*1000)
            else:
                metrics[limit] = assess(reference, result, accepted, limit)
    for limit, durations in times.items():
        print(json.dumps(dict(limit=limit, median_ms=round(float(np.median(durations)), 3),
                              trials_ms=[round(d,2) for d in durations], **metrics[limit])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('trace', 'models', 'engine'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--rolling', action='store_true', help='Control using previous-step pilots')
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--steps', type=int, default=8, choices=range(2, 9))
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--group', default='strip', choices=('1','4','8','strip'))
    args = parser.parse_args()
    if min(args.rounds, args.threads) <= 0:
        parser.error('Need positive rounds and threads')
    _, expected, _, packed = read_trace(args.trace, 5, args.steps)
    weights = load_weights(args.models)
    native = w.Native(args.engine, args.threads, True, LAYOUT)
    if args.gpu:
        frames = unpack(native, 'q8_K', packed.ctypes.data, len(packed)*packed.shape[1])
        frames = frames.reshape(args.steps, -1, K)
        op = GPU(native, weights, len(frames[0]), args.gpu_index)
    else:
        frames = packed
        op = CPU(native, weights)
    benchmark(op, frames, expected, args.rounds,
              'strip' if args.group == 'strip' else int(args.group), not args.rolling)


if __name__ == '__main__':
    main()
