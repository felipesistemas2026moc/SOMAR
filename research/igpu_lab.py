"""Offline Qwen IQ2_XXS projection test. Optional NumPy and PyOpenCL, Windows x64.
Uses only verified local 0-18 main and 0-32 auxiliary partitions.
Steady state excludes conversion. The GPU uses prequantized Q8_K inputs, whereas
the CPU graphs also quantize them. Host-side packing time is reported separately.
"""

import argparse
import ctypes as c
import os
from statistics import median
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pyopencl as cl

from cache_graph import Gate
from cache_lab import Kernel, log
from chat_session import HOME
from matrix import D, CTX, Motor, Projection, clock, ms, load, view, reduce_parts, topology
from matrix_decode import Norm, Rows, memory
from mesh_store import key, valid
from mesh_tuning import width
import pipeline_qwen as qwen

kernel = r"""
#pragma OPENCL FP_CONTRACT OFF
__kernel void gate(__global const char4 *w,__global const uchar *s,__global const float *h,
 __global const char4 *x,__global const float *xs,__global float *y,int nr,int offset){
 int i=get_global_id(0)+offset;
 int lane=i%8;
 int r=i/8;
 #ifdef STRIDED
 int ix=lane*nr+r;
 #else
 int ix=i;
 #endif
 float acc=0;
 for(int b=0;b<20;b++) {
   int total=0;
   #pragma unroll
   for(int t=0;t<8;t++){
     int j=8*b+t;
     #ifdef NIBBLES
     // Two adjacent subblocks share a byte. Reconstruct +/-8,25,43 exactly.
     int4 bits=convert_int4(as_uchar4(w[(j/2)*(nr*8)+ix]));
     int4 code=(bits >> (4*(j&1))) & 15;
     int4 level=code&3;
     int4 u=(8+17*level+(level>>1))*(1-2*(code>>2));
     #else
     int4 u=convert_int4(w[j*(nr*8)+ix]);
     #endif
     int4 v=convert_int4(x[8*j+lane]);
     int4 p=u*v;
     total+=(p.x+p.y+p.z+p.w)*(int)s[j*nr+r];
   }
   acc=fma(h[b*nr+r]*xs[b],(float)total,acc);
 }
 __local float lr[256];
 int l=get_local_id(0);
 lr[l]=acc;
 barrier(CLK_LOCAL_MEM_FENCE);
 if(!lane){
   float4 a=vload4(0,lr+l)+vload4(0,lr+l+4);
   y[r]=0.125f*((a.x+a.z)+(a.y+a.w));
 }
}
"""


def partition(m, n, main):
    path = Path(os.environ["LOCALAPPDATA"]) / "SOMAR" / "weights" / key(0, n, main)
    if not valid(path):
        raise ValueError("Missing or invalid local partition")
    return load(m, path, "32", verify=False, mapped="read"), path


def activations(m, count):
    w, path = partition(m, 18, True)
    qwen.CTX = CTX
    v = qwen.Vocabulario(SimpleNamespace(motor=HOME, modelo=path))
    try:
        text = (
            "Analise o desempenho da rede de computadores. "
            + "".join(
                f"No passo {j} aplicamos a matriz e somamos {j % 7} ao resultado. "
                for j in range(85)
            )
            + "Qual é a soma final?"
        )
        ids = v.ids(text)
    finally:
        v.fechar()
    net = Motor(HOME, 1, "haswell")
    rows = Rows(net, w.items["token_embd.weight"].data)
    an, fn = [Norm(net, w.items[f"blk.0.{part}_norm.weight"].data) for part in ("attn", "ffn")]
    att = Projection(w, "att", 0, 4, 0)
    selected = {}
    try:
        for pos, tok in enumerate(ids[:count]):
            x = rows(tok)
            y = att(an(x), pos)
            if pos in {0, 1, 7, 35, 250, 500, count - 1}:
                selected[pos] = fn(reduce_parts(m, "add", [x, y]))
    finally:
        for g in (rows, an, fn, att):
            g.close()
        w.close()
    return selected


def benchmark(args):
    if CTX != 2048 or memory() < 1100:
        raise ValueError("Use SOMAR_CONTEXT=2048 with at least 1100 MiB free")
    dev = next(d for p in cl.get_platforms() for d in p.get_devices() if args.device in d.name)
    if not dev.host_unified_memory or not (
        dev.svm_capabilities & cl.device_svm_capabilities.FINE_GRAIN_BUFFER
    ):
        raise ValueError("Requires unified memory and fine-grained SVM buffers")
    log(
        device=dev.name,
        driver=dev.driver_version,
        units=dev.max_compute_units,
        svm=dev.svm_capabilities,
        topology=topology(),
        strided=args.strided,
        packed=args.packed,
    )
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    def shm(shape, dtype):
        return cl.fsvm_empty(ctx, shape, dtype, alignment=128, queue=q)

    flags = ["-DSTRIDED"] if args.strided else []
    if args.packed:
        flags.append("-DNIBBLES")
    prg = cl.Program(ctx, kernel).build(options=flags)
    gate = prg.gate
    m = Motor(HOME, 6, "haswell")
    cores = len(topology())
    width(m, cores)
    vectors = activations(m, args.positions)
    k = Kernel(m, HOME / "iq2.dll")
    aux, _ = partition(m, 32, False)
    t = aux.items["blk.0.ffn_gate.weight"]
    nr = t.rows
    if (t.kind, nr, t.cols) != (16, 8192, 5120):
        raise ValueError("IQ2_XXS shape")
    t0 = clock()
    dst, _ = k.convert(view(m.ptr(t.data), nr * 20 * 66), nr, 20, 3, False)
    a = np.frombuffer(dst, "u1").reshape(nr, 20, 138)
    groups = 4 if args.packed else 8
    wi = shm((20, groups, 8, nr, 4) if args.strided else (20, groups, nr, 8, 4), "i1")
    ss = shm((20, 8, nr), "u1")
    hh = shm((20, nr), "f")
    x = shm((20, 8, 8, 4), "i1")
    xs = shm(20, "f")
    y = shm(nr, "f")
    hh[:] = a[:, :, :2].view("f2").reshape(nr, 20).T
    ss[:] = a[:, :, 2:10].transpose(1, 2, 0)
    lut = np.array([8, 25, 43, -8, -25, -43], dtype="i1")
    axes = (1, 2, 0, 3) if args.strided else (1, 0, 2, 3)
    codes = np.array([0, 1, 2, 4, 5, 6], dtype="i1")
    for i in range(20):
        b = a[:, i, 10:].reshape(nr, 4, 8, 4)
        if args.packed:
            wi[i] = (codes[b & 15] | (codes[b >> 4] << 4)).transpose(axes)
        else:
            wi[i, ::2] = lut[b & 15].transpose(axes)
            wi[i, 1::2] = lut[b >> 4].transpose(axes)
    log(
        setup_ms=ms(t0),
        gpu_weight_bytes=wi.nbytes + ss.nbytes + hh.nbytes,
        source_bytes=nr * 20 * 66,
        rows=nr,
        cols=D,
    )
    svm = [cl.SVM(b) for b in (wi, ss, hh, x, xs, y)]

    def submit(buffers, off, size):
        return gate(q, ((nr - off) * 8,), (size,), *buffers, np.int32(nr), np.int32(off * 8))

    def exact(out, ref):
        if not np.array_equal(out, ref):
            raise ArithmeticError("Projection mismatch")

    base = Gate(m, k, t, nr)
    fast = Gate(m, k, t, nr, 3, c.addressof(dst))
    for v in vectors.values():
        act = np.zeros((20, 292), dtype="u1")
        k.quant(v, act.ctypes.data, D)
        x[:] = act[:, 4:260].view("i1").reshape(x.shape)
        xs[:] = act[:, :4].view("f").ravel()
        ref = np.frombuffer(base(v), "f")
        submit(svm, 0, args.group).wait()
        exact(np.frombuffer(fast(v), "f"), ref)
        exact(y, ref)
    log(exact_positions=list(vectors))

    def measure(action, runs=13):
        times = []
        gpu = []
        for _ in range(runs + 2):
            t0 = clock()
            ev = action()
            if ev is not None:
                ev.wait()
            times.append(ms(t0))
            if ev is not None:
                gpu.append((ev.profile.end - ev.profile.start) / 1e6)
        return dict(ms=median(times[2:]), kernel_ms=median(gpu[2:]) if gpu else None, repeats=runs)

    for size in (8, 16, 32, 64, 128, 256) if args.test == "groups" else ():
        if size > dev.max_work_group_size:
            continue
        log(mode="svm", group=size, **measure(lambda: submit(svm, 0, size)))
        exact(y, ref)
    mf = cl.mem_flags
    buf = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b) for b in (wi, ss, hh, x, xs)]
    buf.append(cl.Buffer(ctx, mf.WRITE_ONLY, y.nbytes))
    host = np.empty_like(ref)

    def copied():
        for i, b in [(3, x), (4, xs)]:
            cl.enqueue_copy(q, buf[i], b, is_blocking=False)
        ev = submit(buf, 0, args.group)
        cl.enqueue_copy(q, host, buf[5], is_blocking=True)
        return ev

    if args.test == "transfer":
        for turn in range(4):
            pair = ("svm", "copy") if turn % 2 == 0 else ("copy", "svm")
            for mode in pair:
                op = copied if mode == "copy" else lambda: submit(svm, 0, args.group)
                log(mode=mode, group=args.group, turn=turn, **measure(op, 21))
                exact(host if mode == "copy" else y, ref)
    if args.test == "weights":
        log(mode="copy", group=args.group, **measure(copied, 41))
        exact(host, ref)
    for nt in (1, 2, 3, 4, 5, 6, 7, 8, 12, 24, 6) if args.test == "threads" else ():
        width(m, nt)

        def cpu():
            base(v)

        log(mode="ggml", threads=nt, **measure(cpu, 31))
        exact(np.frombuffer(base(v), "f"), ref)
    for nt in (cores,) if args.test == "hybrid" else ():
        width(m, nt)
        for count in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 0):
            off = nr - 128 * count
            part = Gate(m, k, t, off)

            def hybrid():
                ev = submit(svm, off, args.group) if count else None
                if ev is not None:
                    q.flush()
                y[:off] = np.frombuffer(part(v), "f")
                return ev

            log(
                mode="hybrid",
                threads=nt,
                gpu_rows=nr - off,
                group=args.group,
                **measure(hybrid, 21),
            )
            exact(y, ref)
            part.close()
    q.finish()
    base.close()
    fast.close()
    aux.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="UHD Graphics 630")
    parser.add_argument("--group", type=int, choices=[8, 16, 32, 64, 128, 256], default=256)
    parser.add_argument("--positions", type=int, choices=[36, 256, 1024], default=1024)
    parser.add_argument(
        "--test", required=True, choices=["transfer", "groups", "weights", "threads", "hybrid"]
    )
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--strided", action="store_true")
    layout.add_argument("--packed", action="store_true")
    opts = parser.parse_args()
    if (opts.packed or opts.strided) and opts.test != "weights":
        parser.error("Measure each new weight layout separately with --test weights.")
    benchmark(opts)
