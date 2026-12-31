"""Numerical control for three attention partitions. Single CPU, no transport."""
import json
import numpy as np

from .wan_delta import timed_series


def attention(q,k,v,segments):
    """Accumulate a stable softmax denominator and weighted sum over successive K/V blocks."""
    if len(k)!=len(v) or not 0<segments<=len(k):
        raise ValueError('Invalid key/value partition')
    scale=np.float32(q.shape[1]**-.5)
    for i,(a,b) in enumerate(zip(np.array_split(k,segments),np.array_split(v,segments))):
        score=q@a.T
        score*=scale
        high=score.max(axis=1,keepdims=True)
        if i:
            high=np.maximum(high,maximum)
            adj=np.exp(maximum-high)
            total*=adj
            numerator*=adj
        maximum=high
        score-=high
        np.exp(score,out=score)
        if i:
            total+=score.sum(axis=1,keepdims=True)
            numerator+=score@b
        else:
            total=score.sum(axis=1,keepdims=True)
            numerator=score@b
    return numerator/total


def trial(rounds=7):
    r=np.random.default_rng(7357)
    q,k,v=[r.standard_normal((n,128),dtype=np.float32) for n in (720,2160,2160)]
    out,stats=timed_series({g:lambda g=g:attention(q,k,v,g) for g in (1,3,6,12)},rounds)
    return {g:dict(ms=round(float(np.median(t)),4),
                   relative_l2=float(np.linalg.norm(out[g]-out[1])/np.linalg.norm(out[1])),
                   scores_bytes=len(q)*((len(k)+g-1)//g)*4) for g,t in stats.items()}


if __name__=='__main__':
    print(json.dumps(trial()))
