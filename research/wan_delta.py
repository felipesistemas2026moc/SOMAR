"""Offline, causal FFN replay using 54 complete Q8_K channel groups per step.

python -m research.wan_delta TRACE MODELS ENGINE [--layer 5] [--gpu]
Use the eight-step capture described in docs/VIDEO.md. No render writeback.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import wan_live as w
from .wan_forecast import input_coefficients, read_trace, relative_rows
from .wan_replay import K, M, LAYOUT, WEIGHTS, load_weights

GROUP = 256
GROUPS = M // GROUP
PREFIX = 4
CLOCK = time.perf_counter
EXTRA = {
    0: ('0da01aace39003e002b86a760003b684c8f0d58fd77f25aee2c51433a8602bcd',
        '04a24d1b5926cebaf9c25457d45eae0c86afd1b63cb64ba1d39cfb91c3031339'),
    5: ('97c753acdbdc2bc7d566b48d9df2a8e2f85b76181594ce1b2b8c890ce64cc3f2',
        '6be86e657ff2fc64bd29af6e07eb38c1716391267c0f9b073d529b51ed51d66b'),
    19: ('e9a064b954a4a2ae45d143e47f47ca443715fe162e4f1a5e72907f17a04abac8',
         '9d78c4ab26341b6efcb6d049c87fe54bcaffb4ee5f507f0e3eb313b35db6ea0c'),
    39: ('f1ae4d51e53a9ea66156741daba938c8142d350c9b79e7cd671aa1c632eda1d1',
         '66f5926c66f7fe4446c40338e2cf96efbf7eb582be6c96db6cb56c107db3f864'),
}


def weights(models, layer):
    up = load_weights(models, layer)
    slot = WEIGHTS[layer][0]
    with (models / LAYOUT.file).open('rb') as f:
        table = w.ranges_for_fastwan(f, LAYOUT)
        if table[slot+2][0] != f'blocks.{layer}.ffn.2.weight':
            raise ValueError('Unexpected down projection')
        f.seek(table[slot][1]-4*M)
        bias = f.read(4*M)
        down = w.read_matrix(f, table[slot+2], LAYOUT)
    if tuple(hashlib.sha256(buf).hexdigest() for buf in (bias,down)) != EXTRA[layer]:
        raise ValueError('Unexpected FFN weights')
    # Layout matches the pinned Q4_K and Q6_K tensors, including metadata.
    return (np.frombuffer(up,np.uint8).reshape(GROUPS,GROUP*20*144),
            np.frombuffer(bias,'<f4').reshape(GROUPS,GROUP),
            np.frombuffer(down,np.uint8).reshape(K,GROUPS,210))


def select_channels(y, bias, count, *, neurons=False):
    """Rank by changes in post-activation energy, using only the four-step prefix."""
    if len(y) != PREFIX or not 0<count<GROUPS or y.shape[2] != M:
        raise ValueError('Expected four prefix steps and a partial set of groups')
    a = y + bias.reshape(-1)
    a = .5*a*(1+np.tanh(.79788456*a*(1+.044715*a*a)))
    group_width=1 if neurons else GROUP
    change = np.diff(a,axis=0).reshape(-1,M//group_width,group_width)
    energy = np.einsum('nbi,nbi->b',change,change)
    order = np.argsort(-energy,kind='stable')
    cut=count*GROUP//group_width
    return np.sort(order[:cut]),np.sort(order[cut:])


def predict_cold(prefix, coefficients):
    if len(prefix) != PREFIX or coefficients.shape != (len(prefix[0]),PREFIX):
        raise ValueError('Bad history or coefficients')
    return np.einsum('ri,irc->rc',coefficients,prefix)


def spatial_projection(x,past,current):
    """Match by input similarity across positions within the same latent frame."""
    if x.shape[1]!=48 or past.shape[1]!=48 or len(current)!=48:
        raise ValueError('Expected 3 time slices of 16 positions')
    prev=x.reshape(PREFIX,3,16,-1)
    now=current.reshape(3,16,-1)
    similarity=prev @ now.transpose(0,2,1)
    similarity/=np.maximum(np.linalg.norm(prev,axis=-1,keepdims=True),1e-15)
    best=similarity.argmax(axis=2)
    ids=(best+16*np.arange(3)[None,:,None]).reshape(PREFIX,48)
    take=(np.arange(PREFIX)[:,None],ids)
    return predict_cold(past[take],input_coefficients(x[take],current))


def error(ref, candidate):
    if ref.shape!=candidate.shape or not np.isfinite(candidate).all():
        raise ArithmeticError('Malformed result')
    rows=relative_rows(ref.reshape(-1,K),candidate.reshape(-1,K))
    return dict(l2=round(float(100*np.linalg.norm(candidate-ref)/max(np.linalg.norm(ref),1e-12)),5),
                p95=round(float(100*np.percentile(rows,95)),4),max=round(float(100*rows.max()),4))


class CPU:
    quantized=True
    def __init__(self,native,raw,packed):
        self.native,self.raw,self.packed=native,raw,packed
        if packed.dtype!=np.uint8 or not packed.flags.c_contiguous or packed.shape[2]!=20*292:
            raise ValueError('Expected contiguous Q8_K rows')
        self.rows=packed.shape[1]
        self.full=raw

    def partition(self,ids):
        up,bias,down=self.raw
        if len(ids)==0 or min(ids)<0 or max(ids)>=GROUPS:
            raise ValueError('Invalid FFN group')
        return (np.ascontiguousarray(up[ids]),np.ascontiguousarray(bias[ids]),
                np.ascontiguousarray(np.take(down,ids,axis=1)))

    def product(self,parts,step):
        up,bias,down=parts
        out=np.empty((self.rows,K),np.float32)
        self.native.project(up.ctypes.data,self.packed[step].ctypes.data,out.ctypes.data,
                            K,len(up)*GROUP,self.rows,bias.ctypes.data,down.ctypes.data)
        return out


def timed_series(methods,rounds):
    obs={name:[] for name in methods}
    output={}
    for r in range(rounds+1):
        order=list(methods)
        if r%2: order.reverse()
        for name in order:
            t=CLOCK()
            value=methods[name]()
            dt=1000*(CLOCK()-t)
            if r:
                obs[name].append(dt)
                if not np.array_equal(output[name],value):
                    raise ArithmeticError('Unstable repeated calculation: '+name)
            else:
                output[name]=value
    return output,obs


def compare(op,x,y,reference,count,rounds,rank=True,neurons=False):
    """Warm cost and one-time costs are reported separately. No future output in a decision."""
    prefix=np.stack([op.product(op.full,i) for i in range(PREFIX)])
    t=CLOCK()
    if neurons and (op.quantized or not rank):
        raise ValueError('Reorder only after dequantizing both projections')
    if rank:
        hot,cold=select_channels(y[:PREFIX],op.raw[1],count,neurons=neurons)
    else:
        hot,cold=np.arange(count),np.arange(count,GROUPS)
    rank_ms=1000*(CLOCK()-t)
    t=CLOCK()
    partition=op.neuron_partition if neurons else op.partition
    hp=partition(hot)
    pack_hot=1000*(CLOCK()-t)
    t=CLOCK()
    cp=partition(cold)
    pack_cold=1000*(CLOCK()-t)
    t=CLOCK()
    history=[op.product(cp,i) for i in range(PREFIX-1)]
    seed_start=CLOCK()
    history.append(op.product(cp,PREFIX-1))
    last_seed_ms=1000*(CLOCK()-seed_start)
    history=np.stack(history)
    seed_ms=1000*(CLOCK()-t)

    def series(mode):
        result=[]
        for i in range(PREFIX,len(x)):
            if mode=='full':
                row=op.product(op.full,i)
            elif mode=='spatial':
                row=spatial_projection(x[:PREFIX],prefix,x[i])
            elif mode=='forecast_only':
                coeff=input_coefficients(x[:PREFIX],x[i])
                row=predict_cold(prefix,coeff)
            else:
                row=op.product(hp,i)
                if mode=='split':
                    row+=op.product(cp,i)
                elif mode=='delta':
                    # The cold rows stay anchored at step 3. Equivalent to adding
                    # the hot contribution's change to the last complete result.
                    row+=history[-1]
                elif mode=='predict':
                    coeff=input_coefficients(x[:PREFIX],x[i])
                    row+=predict_cold(history,coeff)
                elif mode!='sparse':
                    raise ValueError(mode)
            result.append(row)
        return np.stack(result)

    modes=['full','split','sparse','delta','predict','forecast_only']
    if len(x[0])==48:
        modes.append('spatial')
    results,obs=timed_series({mode:lambda mode=mode:series(mode) for mode in modes},rounds)
    truth=results['full']
    baseline=np.median(obs['full'])
    agreement=error(reference[PREFIX:],truth)
    if op.quantized and agreement['max']>.002:
        raise ArithmeticError('Packed CPU output mismatches captured trace')
    stats={}
    for mode,measurements in obs.items():
        median=float(np.median(measurements))
        stats[mode]=dict(ms=round(median,3),save_pct=round(float(100*(1-median/baseline)),2),
                         **error(truth,results[mode]),trials=[round(t,2) for t in measurements])
    return dict(count=count,ranked=rank,neurons=neurons,rank_ms=round(rank_ms,2),pack_hot_ms=round(pack_hot,2),
                pack_cold_ms=round(pack_cold,2),seed_ms=round(seed_ms,2),
                last_seed_ms=round(last_seed_ms,2),
                control_vs_trace=agreement,stats=stats)


def concentration(op,ref):
    """Post-hoc diagnosis of independent per-group change energy. Never used by selector."""
    retained=np.zeros((len(ref),op.rows,K),np.float32)
    scores=[]
    for g in range(GROUPS):
        part=op.partition(np.array([g]))
        z=np.stack([op.product(part,i) for i in range(len(ref))])
        retained+=z
        delta=np.diff(z,axis=0)
        scores.append(np.einsum('tnk,tnk->t',delta,delta))
    scores=np.array(scores,dtype=np.float64)
    top=np.sort(scores,axis=0)[::-1]
    ratios=top.cumsum(axis=0)/np.maximum(scores.sum(axis=0),1.e-30)
    return dict(full_sum=error(ref,retained),
                share_pct={str(g):round(float(100*np.median(ratios[g-1])),3) for g in (6,14,27,41)},
                groups90=[int(i) for i in (ratios<.90).sum(axis=0)+1])


def trajectory(op,x,count,rounds):
    """All eight calls including refreshes. Fixed group layout chosen before step zero.

    Store information only at full evaluations. A refreshed row here cannot undo
    errors from prior denoising steps in a real generation with feedback.
    """
    if len(x)!=8 or not 0<count<GROUPS:
        raise ValueError('Expected eight steps and a partial partition')
    t=CLOCK()
    hot=op.partition(np.arange(count))
    cold=op.partition(np.arange(count,GROUPS))
    pack=1000*(CLOCK()-t)

    def run(kind):
        results=[]
        anchors=[]
        past=[]
        for step in range(8):
            if kind=='full':
                results.append(op.product(op.full,step))
                continue
            row=op.product(hot,step)
            if kind=='split' or step in (0,1,3,5,7):
                other=op.product(cold,step)
                past.append(other)
                anchors.append(step)
            elif kind=='refresh':
                other=past[-1]
            else:
                # Fit a small linear map on the available fully computed positions.
                # Pad with zeros so the regressor always has a four-column Gram matrix.
                length=len(past)
                xx=np.zeros((PREFIX,*x[0].shape),np.float32)
                xx[:length]=x[anchors]
                coeff=input_coefficients(xx,x[step])
                other=np.einsum('ri,irc->rc',coeff[:,:length],np.stack(past))
            results.append(row+other)
        return np.stack(results)
    out,times=timed_series({k:lambda k=k:run(k) for k in ('full','split','refresh','predict')},rounds)
    base=float(np.median(times['full']))
    result={}
    for key,obs in times.items():
        dt=float(np.median(obs))
        result[key]=dict(ms=round(dt,3),save=round(100*(1-dt/base),2),
                         save_first=round(100*(1-(dt+(0 if key=='full' else pack))/base),2),
                         **error(out['full'],out[key]),trials=[round(v,2) for v in obs])
    return dict(pack_ms=round(pack,3),count=count,stats=result)


def gated(op,x,rounds,limits=(.05,.10,.15)):
    """Measure full eight-step paths with an input-only test and immediate fallback.

    Fit the four most recent exact observations at each position. Require two
    full observations and one exact refresh after every approximation. Never
    use a future activation or a target output to estimate the residual.
    """
    def run(limit):
        past=[]
        outputs=[]
        skipped=[]
        for i,row in enumerate(x):
            forecast=None
            if limit is not None and len(past)>=2 and i<7 and past[-1]==i-1:
                ids=past[-PREFIX:]
                xx=np.zeros((PREFIX,*row.shape),np.float32)
                xx[:len(ids)]=x[ids]
                coeff=input_coefficients(xx,row)
                residual=predict_cold(xx,coeff)-row
                if np.linalg.norm(residual) <= limit*np.linalg.norm(row):
                    forecast=np.einsum('ri,irc->rc',coeff[:,:len(ids)],
                                       np.stack([outputs[j] for j in ids]))
            if forecast is None:
                outputs.append(op.product(op.full,i))
                past.append(i)
            else:
                outputs.append(forecast)
                skipped.append(i)
        choices[limit]=skipped
        return np.stack(outputs)

    choices={}
    out,times=timed_series({limit:lambda limit=limit:run(limit) for limit in (None,*limits)},rounds)
    base=float(np.median(times[None]))
    results={}
    for key,obs in times.items():
        dt=float(np.median(obs))
        results[str(key)]=dict(ms=round(dt,3),save=round(100*(1-dt/base),2),
                               skipped=choices[key],**error(out[None],out[key]),
                               trials=[round(v,2) for v in obs])
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('trace','models','engine'):
        p.add_argument(key,type=Path)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--layer',type=int,choices=tuple(EXTRA),default=5)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--counts',type=int,nargs='+',default=[14,27,41])
    p.add_argument('--diagnose',action='store_true')
    p.add_argument('--ordered',action='store_true')
    p.add_argument('--trajectory',action='store_true',help='Measure eight calls with interleaved refreshes')
    p.add_argument('--warm-layout',action='store_true',help='Report and exclude first GPU layout compilation')
    p.add_argument('--gated',action='store_true',help='Eight calls with automatic input residual fallback')
    p.add_argument('--gpu',action='store_true',help='Mixed precision, local GPU via OpenCL')
    p.add_argument('--gpu-index',type=int,default=0)
    p.add_argument('--neurons',action='store_true',help='Reorder individual neurons after dequantization')
    layout=p.add_mutually_exclusive_group()
    layout.add_argument('--indexed',action='store_true',help='Address resident groups directly in OpenCL')
    layout.add_argument('--host-pack',action='store_true',help='Reproduce the original OpenCL group packing')
    a=p.parse_args()
    if a.warm_layout and (not a.gpu or not a.trajectory or a.gated):
        p.error('Use --warm-layout with --gpu --trajectory')
    if (a.indexed or a.host_pack) and (not a.gpu or a.neurons or a.gated):
        p.error('Use --indexed or --host-pack for OpenCL groups only')
    if a.neurons and (not a.gpu or a.ordered or a.trajectory or a.gated):
        p.error('Use --neurons with --gpu and the ranked four-step evaluation')
    if min(a.threads,a.rounds)<1 or any(not 0<c<GROUPS for c in a.counts):
        p.error('Use positive rounds and threads and groups between 1 and 53')
    x,y,z,q=read_trace(a.trace,a.layer,8)
    native=w.Native(a.engine,a.threads,True,LAYOUT)
    native.enable_workspace()
    raw=weights(a.models,a.layer)
    op=CPU(native,raw,q)
    if a.gpu:
        from .wan_delta_gpu import GPU
        if a.diagnose:
            p.error('Use CPU for the 54-way concentration diagnostic')
        op=GPU(native,raw,q,a.gpu_index,indexed=a.indexed,host_pack=a.host_pack)
    if a.diagnose:
        print(json.dumps(concentration(op,z)),flush=True)
    if a.gated:
        print(json.dumps(gated(op,x,a.rounds)),flush=True)
        return
    for count in a.counts:
        if a.warm_layout:
            start=CLOCK()
            for width in sorted({count,GROUPS-count}):
                op.product(op.partition(np.arange(width)),0)
            print(json.dumps(dict(count=count,layout_warmup_ms=round(1000*(CLOCK()-start),3))),flush=True)
        result=(trajectory(op,x,count,a.rounds) if a.trajectory
                else compare(op,x,y,z,count,a.rounds,not a.ordered,a.neurons))
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
