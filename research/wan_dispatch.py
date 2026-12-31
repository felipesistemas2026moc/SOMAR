"""Isolated dispatch calibration. Requires trusted GGML and a private scratch share.

Run as python -m research.wan_dispatch REPORT --collect --models MODELS
--engine CPU_LIBS --share SCRATCH. Pass only REPORT to repeat offline scoring.
For an independent check use --confirm instead of --collect, with a new
seed and a new report. No production process loads this predictor.
"""
import argparse
import ctypes as c
import hashlib
import json
import random
import statistics
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np

from . import wan_live as w, wan_video
from .wan_stream import project_stream

TILES = (0,240,432,720,1152)
TRAIN = (144,432,720,1008,1440,1872,2448,2880)
TEST = (576,2160,3168)


def benchmark(engine,models,share,report,threads,seed,*,confirm=False):
    spec=w.ANI_LAYOUT
    k,m=spec.width,spec.hidden
    stride=w.length(k,1,spec.activation)
    if not 1<=threads<=64 or not share.is_dir():
        raise ValueError('Invalid worker configuration')
    def check_ram():
        if wan_video.free_mib()<1450:
            raise MemoryError('Preserve local RAM')
    check_ram()
    native=w.Native(engine,threads,True,spec)
    native.enable_workspace()
    with (models/spec.file).open('rb') as f:
        table=w.ranges_for_fastwan(f,spec)
        up,down=table[1136],table[1138]
        if [up[0],down[0]]!=['blocks.5.ffn.0.weight','blocks.5.ffn.2.weight']:
            raise ValueError('Model mismatch')
        f.seek(up[1]-4*m)
        bias=w.exact_read(f,4*m)
        a,b=[w.read_matrix(f,entry,spec) for entry in (up,down)]
    if [hashlib.sha256(data).hexdigest() for data in (a,b,bias)]!=[
            'ab92754b04a6a8a25409487c0893b0457a63afcb6b548a843e6c3c0fa0775163',
            '6be86e657ff2fc64bd29af6e07eb38c1716391267c0f9b073d529b51ed51d66b',
            '97c753acdbdc2bc7d566b48d9df2a8e2f85b76181594ce1b2b8c890ce64cc3f2']:
        raise ValueError('Unexpected weights')
    order=random.Random(seed)
    with report.open('x',encoding='utf-8') as fp:
        phases=[('train',TRAIN,2),('test',TEST,3)]
        if confirm:
            phases=[('confirm',(576,),1)]
        for phase,sizes,reps in phases:
            groups=list(sizes)
            order.shuffle(groups)
            for rows in groups:
                check_ram()
                x=np.random.default_rng(seed+rows).standard_normal((rows,k),dtype=np.float32)
                packed=native.pack(x.ctypes.data,x.size)
                del x
                buf=c.create_string_buffer(rows*stride)
                out=c.create_string_buffer(rows*4*k)
                native.project(a,c.addressof(packed),c.addressof(out),k,m,rows,bias,b,reference=True)
                expected=hashlib.sha256(out).digest()
                def project(i,n):
                    native.project(a,c.addressof(buf)+i*stride,c.addressof(out)+i*4*k,
                                   k,m,n,bias,b)
                modes=[240,432,720] if confirm else list(TILES)
                order.shuffle(modes)
                for rep in range(reps):
                    if rep==2:
                        order.shuffle(modes)
                    for tile in modes[::1 if rep!=1 else -1]:
                        check_ram()
                        # Separate input per trial. The timer covers the worker side,
                        # including file open/close, reads, FFN compute and writes.
                        with tempfile.TemporaryDirectory(dir=share,prefix='dispatch-') as folder:
                            src,dst=Path(folder)/'x',Path(folder)/'y'
                            with src.open('xb') as f:
                                f.write(packed)
                            c.memset(c.addressof(out),0,len(out))
                            start=perf_counter()
                            with src.open('rb',buffering=0) as fi,dst.open('xb',buffering=0) as fo:
                                project_stream(fi,fo,buf,out,rows,tile or rows,project,overlap=bool(tile))
                            elapsed=perf_counter()-start
                            with dst.open('rb') as f:
                                if hashlib.file_digest(f,'sha256').digest()!=expected:
                                    raise ArithmeticError('Changed output')
                        record=dict(phase=phase,rows=rows,rep=rep,tile=tile,seconds=elapsed,
                                    exact=True,threads=threads,seed=seed)
                        print(json.dumps(record),file=fp,flush=True)
                print(phase,rows,reps*len(modes),'verified',flush=True)
                del packed,buf,out


def features(rows):
    """Only information available before dispatch. One feature vector per option."""
    if not isinstance(rows,int) or rows<=0:
        raise ValueError('Invalid number of positions')
    result=[]
    for tile in TILES:
        size=min(rows,tile or rows)
        chunks=(rows+size-1)//size
        result.append([np.log2(rows/720),np.log2(size/720),1/chunks,
                       np.log2(chunks),float(bool(tile)),(chunks*size-rows)/rows])
    return np.array(result,dtype=float)


def read_records(lines):
    groups={}
    config=set()
    for line in lines:
        r=json.loads(line)
        phase,n,t,rep,s=[r[key] for key in ('phase','rows','tile','rep','seconds')]
        if (phase not in ('train','test') or n not in (TRAIN if phase=='train' else TEST)
                or t not in TILES or type(rep)!=int or not 0<=rep<(2 if phase=='train' else 3)
                or r['exact'] is not True or not np.isfinite(s) or s<=0):
            raise ValueError('Invalid or unverified trial')
        config.add((r['threads'],r['seed']))
        group=groups.setdefault((n,t),{})
        if rep in group:
            raise ValueError('Duplicate trial')
        group[rep]=s
    if len(config)!=1 or set(TRAIN)&set(TEST):
        raise ValueError('Conflicting experiments or holdout leakage')
    table={}
    for n in TRAIN+TEST:
        times=[groups.get((n,t),{}) for t in TILES]
        if any(len(v)!=(2 if n in TRAIN else 3) for v in times):
            raise ValueError('Incomplete experiment')
        table[n]=np.array([statistics.median(v.values()) for v in times])
    return table


def fit(table):
    """Learn relative runtime from training shapes alone. One hidden layer, eight units."""
    x=np.vstack([features(n) for n in TRAIN])
    center=x.mean(axis=0)
    scale=x.std(axis=0).clip(min=1e-6)
    x=(x-center)/scale
    y=np.log(np.stack([table[n] for n in TRAIN]))
    y=(y-y.mean(axis=1,keepdims=True)).reshape(-1,1)
    rng=np.random.default_rng(301)
    params=[rng.normal(0,.3,(x.shape[1],8)),np.zeros(8),rng.normal(0,.1,(8,1)),np.zeros(1)]
    m=[np.zeros_like(v) for v in params]
    v=[np.zeros_like(t) for t in params]
    for i in range(1,401):
        a,b,c,d=params
        h=np.tanh(x@a+b)
        e=np.clip(h@c+d-y,-.25,.25)/len(y)
        grad=(e@c.T)*(1-h*h)
        for j,g in enumerate((x.T@grad,grad.sum(axis=0),h.T@e,e.sum(axis=0))):
            g+=.0005*params[j]
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.01*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    return center,scale,*params


def predict(params,rows):
    center,scale,a,b,c,d=params
    x=(features(rows)-center)/scale
    return (np.tanh(x@a+b)@c+d).ravel()


def evaluate(table):
    """Offline replay only. Never use held-out timings for plan selection."""
    training={n:table[n] for n in TRAIN}
    fitted=fit(training)
    fixed=int(np.argmin(np.sum(list(training.values()),axis=0)))
    cases={}
    for n in TEST:
        neighbor=min(TRAIN,key=lambda t:abs(np.log(t/n)))
        chosen=int(np.argmin(predict(fitted,n)))
        options={'serial':0,'fixed720':TILES.index(720),'best_fixed':fixed,
                 'nearest':int(np.argmin(training[neighbor])),'neural':chosen}
        options['oracle']=int(np.argmin(table[n]))
        cases[n]={k:dict(tile=TILES[i],seconds=float(table[n][i])) for k,i in options.items()}
    total={k:sum(cases[n][k]['seconds'] for n in TEST) for k in cases[TEST[0]]}
    return dict(cases=cases,total=total)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--collect',action='store_true')
    mode.add_argument('--confirm',action='store_true',help='Repeat the 576-row comparison with --seed')
    p.add_argument('--engine',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--share',type=Path)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--seed',type=int,default=7357)
    opts=p.parse_args()
    if opts.collect or opts.confirm:
        if not all((opts.engine,opts.models,opts.share)):
            p.error('Supply --engine, --models and --share for calibration')
        benchmark(opts.engine,opts.models,opts.share,opts.report,opts.threads,opts.seed,confirm=opts.confirm)
    with opts.report.open(encoding='utf-8') as f:
        if opts.confirm:
            print(f.read())
        else:
            print(json.dumps(evaluate(read_records(f)),indent=2))
