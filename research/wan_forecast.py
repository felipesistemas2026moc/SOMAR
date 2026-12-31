"""Shadow evaluation of temporal predictors on AniSora FFN traces.

Capture one shot with wan_live --basis-dir DIR --forecast-trace. Analyze with
python -m research.wan_forecast DIR. Predictions never enter the denoiser.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import wan_basis, wan_live

LAYERS=(0,5,19,39)
HISTORY=4
TRAIN_STEPS=5
PILOT_WIDTH=64
# Extrapolating in sampler step index, not equally spaced physical time.
COEFFICIENTS={
    'reuse': [0,0,0,1],
    'linear_fit': [-.5,0,.5,1],
    'quadratic_fit': [.75,-1.25,-.75,2.25],
    'difference_1': [0,0,-1,2],
    'difference_2': [0,1,-3,3],
    'difference_3': [-1,4,-6,4],
}


def read_trace(root,layer,steps):
    """The file order must match a single run. Never sort by modification time."""
    arrays=[]
    codes=[]
    for step in range(steps):
        path=Path(root)/f's{step:02}-b{layer:02}.bin'
        sample=wan_basis.load_sample(path)
        size=wan_live.length(sample[0].shape[1],1,wan_live.ANI_LAYOUT.activation)
        packed=np.fromfile(path.with_suffix('.q8'),dtype=np.uint8)
        if len(packed)!=size*len(sample[0]):
            raise ValueError('Incomplete Q8_K data')
        codes.append(packed.reshape(len(sample[0]),size))
        arrays.append(sample)
    return (*[np.stack(frames) for frames in zip(*arrays)],np.stack(codes))


def repetition(codes):
    """Count identical inputs including all quantization metadata within one layer."""
    steps,rows,width=codes.shape
    if width%292:
        raise ValueError('Expected full Q8_K blocks')
    blocks=codes.reshape(steps,rows,-1,292)
    mask=(blocks[1:]==blocks[:-1]).all(axis=3)
    # Bytes are compared for equality. No reuse based solely on a hash.
    seen=set()
    hits=0
    for row in codes.reshape(-1,width):
        key=row.tobytes()
        hits+=int(key in seen)
        seen.add(key)
    return dict(any_previous=hits,rows=steps*rows,consecutive_rows=int(mask.all(axis=2).sum()),
                consecutive_blocks=int(mask.sum()),blocks_compared=mask.size)


def kalman_weights():
    """Local level and velocity filter. Derive its linear weights for four inputs."""
    F=np.array([[1.,1.],[0.,1.]])
    covariance=np.diag([1.,1.])
    state=np.zeros((2,HISTORY))
    state[0,0]=1.
    for measurement in np.eye(HISTORY)[1:]:
        state=F@state
        covariance=F@covariance@F.T+np.diag([.04,.01])
        gain=covariance[:,0]/(covariance[0,0]+.25)
        state+=np.outer(gain,measurement-state[0])
        covariance-=np.outer(gain,covariance[0])
    return (F@state)[0]


def combine(history,weights):
    return (np.asarray(weights,dtype=np.float32) @ history.reshape(HISTORY,-1)).reshape(history.shape[1:])


def coordinate_features(history):
    # Only values from earlier steps enter the normalizer.
    scale=np.sqrt(np.mean(history*history,axis=0)+1e-12)
    return history/scale,scale


def fit_temporal(series):
    """Fit an autoregression and a tiny shared MLP from the first five steps."""
    if series.shape[0]!=TRAIN_STEPS or not np.isfinite(series).all():
        raise ValueError('Pass exactly the finite training prefix')
    rng=np.random.default_rng(7357)
    # Exclude odd positions from fitting and reserve them for evaluation.
    examples=series[:,::2].reshape(TRAIN_STEPS,-1)
    picks=rng.choice(examples.shape[1],min(8192,examples.shape[1]),replace=False)
    x,scale=coordinate_features(examples[:HISTORY,picks])
    x=x.T.astype(np.float32)
    target=examples[HISTORY,picks]/scale
    linear=np.linalg.solve(x.T@x+np.eye(HISTORY)*1e-3,x.T@target).astype(np.float32)
    # Learn a bounded correction to persistence, using a one-hidden-layer network.
    params=[rng.normal(0,.3,(HISTORY,8)).astype(np.float32),np.zeros(8,np.float32),
            rng.normal(0,.08,8).astype(np.float32),np.zeros(1,np.float32)]
    m=[np.zeros_like(v) for v in params]
    v=[np.zeros_like(z) for z in params]
    for step in range(1,161):
        a,b,c,d=params
        h=np.tanh(x@a+b)
        e=np.clip(x[:,-1]+h@c+d-target,-2.,2.)/len(x)
        grad=(e[:,None]*c)*(1-h*h)
        for j,g in enumerate((x.T@grad,grad.sum(axis=0),h.T@e,e.sum())):
            g=g+.0001*params[j]
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.015*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return linear,params


def mlp(history,params):
    a,b,c,d=params
    h,scale=coordinate_features(history)
    pred=np.tanh(h.reshape(HISTORY,-1).T@a+b)@c+d
    return history[-1]+scale*pred.reshape(scale.shape)


def input_coefficients(previous,current):
    """Per row, regress the already known current input on four past inputs."""
    x=previous.transpose(1,0,2)
    gram=x@x.transpose(0,2,1)
    reg=np.trace(gram,axis1=1,axis2=2)*1e-5+1e-9
    lhs=gram+reg[:,None,None]*np.eye(HISTORY)
    rhs=x@current[:,:,None]
    return np.linalg.solve(lhs,rhs).squeeze(-1).astype(np.float32)


def predict(history,fit,coefficients):
    if history.shape[0]!=HISTORY:
        raise ValueError('Use exactly four earlier observations')
    for name,weights in COEFFICIENTS.items():
        yield name,combine(history,weights)
    yield 'kalman',combine(history,kalman_weights())
    yield 'trained_linear',combine(history,fit[0])
    yield 'neural',mlp(history,fit[1])
    yield 'input_projection',np.einsum('ri,irc->rc',coefficients,history)


def relative_rows(reference,guess):
    a=reference.astype(np.float64)
    b=guess.astype(np.float64)
    return np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-20)


def fit_current(history,current,ids):
    """Use known output coordinates to adapt a linear combination of the past."""
    weights=input_coefficients(history[:,:,ids],current[:,ids])
    return np.einsum('ri,irc->rc',weights,history)


def check_step(inputs,outputs,step,fit):
    """Predict from true history, and score AFTER prediction. No rollout or writeback.

    Pilot columns are diagnostic only. Even a perfect pilot need not imply
    agreement on unseen columns, so this test cannot enable approximate reuse.
    """
    if step<TRAIN_STEPS or step>=len(inputs) or len(inputs)!=len(outputs):
        raise ValueError('Step outside holdout')
    history=outputs[step-HISTORY:step,1::2]
    start=perf_counter()
    coeff=input_coefficients(inputs[step-HISTORY:step,1::2],inputs[step,1::2])
    coefficient_time=perf_counter()-start
    estimates={}
    cost={}
    methods=predict(history,fit,coeff)
    while True:
        start=perf_counter()
        try:
            name,estimate=next(methods)
        except StopIteration:
            break
        cost[name]=(perf_counter()-start)+(coefficient_time if name=='input_projection' else 0.)
        if estimate.shape!=history.shape[1:] or not np.isfinite(estimate).all():
            raise ValueError('Invalid prediction')
        estimates[name]=estimate
    actual=outputs[step,1::2]
    # Inspect 64 spread-out columns to choose one of the candidates per row.
    if actual.shape[1]<=PILOT_WIDTH:
        raise ValueError('Pilot would reveal all outputs')
    ids=np.arange(PILOT_WIDTH)*actual.shape[1]//PILOT_WIDTH
    scores=np.stack([relative_rows(actual[:,ids],v[:,ids]) for v in estimates.values()])
    chosen=scores.argmin(axis=0)
    selected=np.stack(list(estimates.values()))[chosen,np.arange(len(actual))]
    # For a fair gate, exclude all observed columns from holdout scoring.
    # These columns are actually cheap to sample on the first projection.
    # On the final FFN output this is only an offline sensitivity analysis.
    hidden=np.ones(actual.shape[1],dtype=bool)
    hidden[ids]=False
    estimates['pilot_select']=selected
    estimates['pilot_fit']=fit_current(history,actual,ids)
    truth=actual[:,hidden]
    measured={}
    for name,v in estimates.items():
        ref=truth if name.startswith('pilot_') else actual
        guess=v[:,hidden] if name.startswith('pilot_') else v
        error=relative_rows(ref,guess)
        exact=(guess.view(np.uint32)==ref.view(np.uint32)).all(axis=1)
        measured[name]=dict(error=error,exact=exact,seconds=cost.get(name))
    # Optimistic lower bound for ANY combination of these four history
    # vectors. Uses the answers, so never include it in the gate or timing.
    lower=[]
    for i,row in enumerate(actual):
        matrix=history[:,i,:].astype(np.float64).T
        coeff=np.linalg.lstsq(matrix,row,rcond=None)[0]
        lower.append(np.linalg.norm(row-matrix@coeff)/max(1e-20,np.linalg.norm(row)))
    measured['offline_bound']=dict(error=np.array(lower),exact=None,seconds=None)
    return measured,scores.min(axis=0)


def summarize(results):
    stats={}
    pilot=np.concatenate([s for r,s in results])
    for name in results[0][0]:
        errors=np.concatenate([r[name]['error'] for r,s in results])
        exact=(sum(int(r[name]['exact'].sum()) for r,s in results)
               if name!='offline_bound' else None)
        micro=[1e6*r[name]['seconds']/len(r[name]['error']) for r,s in results
               if r[name]['seconds'] is not None]
        stats[name]=dict(rows=len(errors),exact=exact,under1pct=int((errors<=.01).sum()),
                         median=float(np.median(errors)),p95=float(np.percentile(errors,95)),
                         us_per_row=float(np.median(micro)) if micro else None)
        if name=='pilot_select':
            stats[name]['gates']={}
            for threshold in (.01,.05,.10,.15,.20,.30):
                accepted=pilot<=threshold
                # Full rows not passing the gate would be calculated as usual.
                stats[name]['gates'][threshold]=dict(accepted=int(accepted.sum()),
                    above_limit=int((accepted & (errors>threshold)).sum()),
                    full_fallback=int((~accepted).sum()))
    return stats


def rollout(series):
    """Forecast future FFN rows with no teacher forcing after the fifth step.

    This only predicts past a layer boundary. It does not run or correct the
    denoiser, so it measures forecast error, never a sampling speedup.
    """
    if len(series)<=TRAIN_STEPS or series.shape[1]<2 or not np.isfinite(series).all():
        raise ValueError('Need finite held-out rows and steps')
    fit=fit_temporal(series[:TRAIN_STEPS])
    result={}
    for name,weights in {**COEFFICIENTS,'kalman':kalman_weights(),
                         'trained_linear':fit[0],'neural':None}.items():
        history=series[TRAIN_STEPS-HISTORY:TRAIN_STEPS,1::2].copy()
        errors=[]
        for i in range(TRAIN_STEPS,len(series)):
            estimate=mlp(history,fit[1]) if weights is None else combine(history,weights)
            history=np.concatenate((history[1:],estimate[None]))
            actual=series[i,1::2]
            errors.append(float(np.linalg.norm(actual-estimate)/max(1.e-15,np.linalg.norm(actual))))
        result[name]=errors
    return result


def evaluate(root,steps=8):
    if steps<=TRAIN_STEPS:
        raise ValueError('Need at least one held-out step')
    repetitions=Counter()
    combined={'linear':[],'ffn':[]}
    layers={}
    for layer in LAYERS:
        x,y,z,codes=read_trace(root,layer,steps)
        repeats=repetition(codes)
        repetitions.update(repeats)
        info={'repeats':repeats}
        for name,series in [('linear',y),('ffn',z)]:
            fit=fit_temporal(series[:TRAIN_STEPS])
            cases=[check_step(x,series,step,fit) for step in range(TRAIN_STEPS,steps)]
            combined[name].extend(cases)
            info[name]=summarize(cases)
        layers[layer]=info
    return {'steps':steps,'repeats':dict(repetitions),'layers':layers,
            **{name:summarize(cases) for name,cases in combined.items()}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--per-layer',action='store_true')
    parser.add_argument('--rollout',action='store_true',help='Recursive FFN forecast errors, one value per future step')
    opts=parser.parse_args()
    if opts.rollout:
        report={layer:rollout(read_trace(opts.trace,layer,opts.steps)[2]) for layer in LAYERS}
    else:
        report=evaluate(opts.trace,opts.steps)
        if not opts.per_layer:
            report.pop('layers')
    print(json.dumps(report,indent=2,allow_nan=False))
