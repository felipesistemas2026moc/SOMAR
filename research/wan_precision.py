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
                   __global float4 *result
#ifdef INDEXED
                   , __global const int *groups
#endif
                   ){
    const int c=get_global_id(0), t=get_global_id(1);
    const int pitch=get_global_size(0);
#if INDEXED == 1
    // A 256-channel group occupies four consecutive output tiles.
    const int tile=get_group_id(0);
    const int offset=(groups[tile/4]*4+tile%4)*WIDTH*16+get_local_id(0);
#elif INDEXED == 2
    const int offset=get_group_id(0)*FULL_WIDTH*16+get_local_id(0);
#else
    const int offset=get_group_id(0)*WIDTH*16+get_local_id(0);
#endif
    float4 out[8];
    for(int j=0;j<8;++j) out[j]=0.f;
    for(int base=0;base<WIDTH;base+=TILE){
        accum block[8];
        for(int j=0;j<8;++j) block[j]=(accum)0;
#if INDEXED == 2
        for(int start=base;start<base+TILE;start+=256){
            int shift=groups[start/256]*256-start;
            #pragma unroll 4
            for(int i=start;i<start+256;++i){
                weight b=w[offset+(i+shift)*16];
#else
        #pragma unroll 4
        for(int i=base;i<base+TILE;++i){
            weight b=w[offset+i*16];
#endif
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
#if INDEXED == 2
        }
#endif
        for(int j=0;j<8;++j) out[j]+=convert_float4(block[j]);
    }
    for(int j=0;j<8;++j) result[(t*8+j)*pitch+c]=out[j];
}
"""


def select_mode(pilot,tolerance):
    """Pick the fastest finite pilot below a relative L2 budget expressed in percent."""
    if not 0<=tolerance<100 or (0,K) not in pilot:
        raise ValueError('Need FP32 control and a finite error budget below 100%')
    return min((key for key,(_,err) in pilot.items() if err<=tolerance),
               key=lambda key:pilot[key][0])


def run(trace, models, engine, rounds, gpu_index, layer=5, short=False, reuse=False,
        calibrate_percent=None):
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

    def multiply(key,rows,result):
        mode=key[0]
        a=np.ascontiguousarray(rows.reshape(6,8,K).transpose(0,2,1),
                               dtype=np.float16 if mode>1 else np.float32)
        cl.enqueue_copy(queue,inp,a,is_blocking=False)
        functions[key](queue,(M//4,6),(16,6),inp,weights[int(mode>0)],dest)
        cl.enqueue_copy(queue,result,dest,is_blocking=True)

    adaptive=[]
    for trial in range(rounds+1):
        methods=options if calibrate_percent is None else options+[None]
        for key in (methods if trial%2 == 0 else reversed(methods)):
            if key is None:
                start=perf_counter()
                pilot={}
                tmp=np.empty_like(out[0])
                for candidate in options:
                    dest_row=out[0] if candidate[0]==0 else tmp
                    tick=perf_counter()
                    multiply(candidate,x[0],dest_row)
                    measurement=perf_counter()-tick
                    err=100.*np.linalg.norm(dest_row-out[0])/max(1.e-20,np.linalg.norm(out[0]))
                    pilot[candidate]=(measurement,err)
                choice=select_mode(pilot,calibrate_percent)
                setup=perf_counter()-start
                for i in range(1,len(x)):
                    multiply(choice,x[i],out[i])
                elapsed=1000*(perf_counter()-start)
                if not np.isfinite(out).all():
                    raise ArithmeticError('Invalid adaptive output')
                if trial:
                    err=float(100*np.linalg.norm(out[1:]-reference[1:])/np.linalg.norm(reference[1:]))
                    adaptive.append(dict(mode=choice[0],tile=choice[1],ms=round(elapsed,3),
                                         pilot_ms=round(setup*1000,3),heldout_l2_pct=err))
                continue
            mode,tile = key
            start = perf_counter()
            for i,rows in enumerate(x):
                multiply(key,rows,out[i])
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
    if adaptive:
        print(json.dumps(dict(adaptive=adaptive,median_ms=float(np.median([v['ms'] for v in adaptive])))),flush=True)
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
    parser.add_argument('--calibrate-percent',type=float,help='Select precision using step zero only')
    args = parser.parse_args()
    if args.rounds<1 or args.gpu_index<0:
        parser.error('Check rounds and device index')
    run(args.trace,args.models,args.engine,args.rounds,args.gpu_index,args.layer,args.short,args.reuse,
        args.calibrate_percent)
