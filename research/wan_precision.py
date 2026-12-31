"""OpenCL precision study on all eight input batches of an AniSora block.

Test changes one at a time. Keep output and transfers in FP32. FP16 modes
convert preloaded weights once and charge each activation cast to its run.
Use the same strip layout and device as wan_replay. No inference writeback.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import wan_live as w
from .wan_forecast import read_trace, relative_rows
from .wan_replay import K, M, LAYOUT, WEIGHTS, IDS, load_weights, unpack, replay

SOURCE = """
#if MODE != 0
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#if MODE == 0
typedef float4 weight;
#else
typedef half4 weight;
#endif
#if MODE > 1
typedef half8 activation;
#else
typedef float8 activation;
#endif
#if MODE >= 3
typedef half4 accum;
#else
typedef float4 accum;
#endif

__kernel void gemm(__global const activation *x, __global const weight *w,
                   __global float4 *result){
    const int c=get_global_id(0), t=get_global_id(1);
    const int pitch=get_global_size(0);
    const int offset=get_group_id(0)*WIDTH*16+get_local_id(0);
    float4 out[8];
    for(int j=0;j<8;++j) out[j]=0.f;
    for(int base=0;base<WIDTH;base+=TILE){
        accum block[8];
        for(int j=0;j<8;++j) block[j]=(accum)0;
        #pragma unroll 4
        for(int i=base;i<base+TILE;++i){
            weight b=w[offset+i*16];
            activation a=x[t*WIDTH+i];
            #pragma unroll
            for(int j=0;j<8;++j){
#if MODE >= 3
                block[j]=fma((half4)(a[j]),b,block[j]);
#else
                block[j]=fma((float4)(a[j]),convert_float4(b),block[j]);
#endif
            }
        }
        for(int j=0;j<8;++j) out[j]+=convert_float4(block[j]);
    }
    for(int j=0;j<8;++j) result[(t*8+j)*pitch+c]=out[j];
}
"""


def run(trace, models, engine, rounds, gpu_index, layer=5, short=False, reuse=False):
    import pyopencl as cl
    devices = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
    dev = devices[gpu_index]
    if 'cl_khr_fp16' not in dev.extensions.split():
        raise RuntimeError('Need native OpenCL half-precision support')
    print(json.dumps(dict(layer=layer,device=dev.name,driver=dev.driver_version)),flush=True)
    _,y,_,q = read_trace(trace,layer,8)
    if y.shape != (8,48,M):
        raise ValueError('Expected exactly eight 48-position samples')
    native = w.Native(engine,1,True,LAYOUT)
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    flags = cl.mem_flags
    write = flags.READ_ONLY | flags.COPY_HOST_PTR
    raw = unpack(native,'q4_K',load_weights(models,layer),M)
    x = unpack(native,'q8_K',q.ctypes.data,384).reshape(8,48,K)
    packed = np.ascontiguousarray(raw.reshape(-1,64,K).transpose(0,2,1))
    if reuse:
        check = cl.Buffer(ctx,write,hostbuf=np.ascontiguousarray(raw[IDS].T,dtype=np.float16))
    del raw
    weights = [cl.Buffer(ctx,write,hostbuf=p) for p in (packed,packed.astype(np.float16))]
    del packed
    inp = cl.Buffer(ctx,flags.READ_ONLY,48*K*4)
    dest = cl.Buffer(ctx,flags.WRITE_ONLY,48*M*4)
    options = [(0,K),(2,K),(3,K)] if short else [(0,K),(1,K),(2,K),(3,K),(3,256),(3,64)]
    functions = {}
    for mode,tile in options:
        if K%tile:
            raise ValueError('Incomplete tile')
        prg = cl.Program(ctx,SOURCE).build(options=[f'-DWIDTH={K}',f'-DMODE={mode}',f'-DTILE={tile}'])
        functions[mode,tile] = cl.Kernel(prg,'gemm')
    out = np.empty_like(y)
    times = {key:[] for key in options}
    errors = {}
    reference = None
    for trial in range(rounds+1):
        for key in (options if trial%2 == 0 else reversed(options)):
            mode,tile = key
            start = perf_counter()
            for i,rows in enumerate(x):
                a = np.ascontiguousarray(rows.reshape(6,8,K).transpose(0,2,1),
                                         dtype=np.float16 if mode>1 else np.float32)
                cl.enqueue_copy(queue,inp,a,is_blocking=False)
                functions[key](queue,(M//4,6),(16,6),inp,weights[int(mode>0)],dest)
                cl.enqueue_copy(queue,out[i],dest,is_blocking=True)
            elapsed = 1000*(perf_counter()-start)
            if not np.isfinite(out).all():
                raise ArithmeticError(f'Overflow in {key}')
            if trial:
                times[key].append(elapsed)
            else:
                if mode==0:
                    reference=out.copy()
                    ref_error = np.linalg.norm(y-reference)/np.linalg.norm(y)
                    if not np.isfinite(ref_error) or ref_error>1e-4:
                        raise ArithmeticError('FP32 baseline differs from captured output')
                err = relative_rows(reference.reshape(-1,M),out.reshape(-1,M))
                errors[key]=dict(l2_pct=float(100*np.linalg.norm(reference-out)/np.linalg.norm(reference)),
                                 p95_pct=float(100*np.percentile(err,95)),max_pct=float(100*err.max()))
    for key,timing in times.items():
        print(json.dumps(dict(mode=key[0],tile=key[1],median_ms=round(float(np.median(timing)),3),
                              trials_ms=[round(t,2) for t in timing],**errors[key])),flush=True)
    if not reuse:
        return

    def half_product(rows, pilot=False):
        width = len(IDS) if pilot else M
        count = len(rows)
        chunks = (count+7)//8
        if len(rows)%8:
            rows = np.pad(rows,((0,8-len(rows)%8),(0,0)))
        packed_x = np.ascontiguousarray(rows.reshape(chunks,8,K).transpose(0,2,1),dtype=np.float16)
        result = np.empty((count,width),np.float32)
        cl.enqueue_copy(queue,inp,packed_x,is_blocking=False)
        functions[3,K](queue,(width//4,chunks),(16,chunks),inp,check if pilot else weights[1],dest)
        cl.enqueue_copy(queue,result,dest,is_blocking=True)
        return result

    limits = (None,.10,.15,.20,.30)
    records = {t:[] for t in limits}
    stats = {}
    for trial in range(rounds+1):
        for limit in (limits if trial%2 == 0 else reversed(limits)):
            start = perf_counter()
            answers,kept = replay(half_product,x,limit)
            elapsed = 1000*(perf_counter()-start)
            if trial:
                records[limit].append(elapsed)
            else:
                pred = np.stack(answers)
                mask = np.stack(kept)
                if limit is None:
                    control = pred
                if not np.array_equal(pred[~mask],control[~mask]):
                    raise ArithmeticError('FP16 fallback differs from control')
                stats[limit] = dict(reused=int(mask.sum()),
                                    vs_fp32_pct=float(100*np.linalg.norm(pred-reference)/np.linalg.norm(reference)))
    for limit,values in records.items():
        print(json.dumps(dict(limit=limit,median_ms=round(float(np.median(values)),3),
                              trials_ms=[round(t,2) for t in values],**stats[limit])),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace','models','engine'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--gpu-index',type=int,default=0)
    parser.add_argument('--layer',type=int,choices=tuple(WEIGHTS),default=5)
    parser.add_argument('--short',action='store_true',help='FP32, mixed and FP16 only')
    parser.add_argument('--reuse',action='store_true',help='Also measure FP16 with pilot reuse')
    args = parser.parse_args()
    if args.rounds<1 or args.gpu_index<0:
        parser.error('Check rounds and device index')
    run(args.trace,args.models,args.engine,args.rounds,args.gpu_index,args.layer,args.short,args.reuse)
