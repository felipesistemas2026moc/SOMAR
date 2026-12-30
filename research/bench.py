import sys,os,time,math,statistics,random,json,ctypes as c
from pathlib import Path
import re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gestor'))
def remote_host():
 host=os.environ['SOMAR_SSH']
 if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',host):raise ValueError('SOMAR_SSH')
 return host
from time import perf_counter as now
import numpy as np,threadpoolctl as tc
win=os.name=='nt'
root=Path(__file__).resolve().parent
rng=np.random.default_rng(583)
def mat(*dims):return rng.uniform(-1,1,dims).astype(np.float32)
def rel(a,b):return float(np.sqrt(np.sum((a-b)**2,dtype=np.float64)/max(1e-20,np.sum(b*b,dtype=np.float64))))
pool=tc.ThreadpoolController()
def threads(t):
 pool.limit(limits=t,user_api="blas")
 return next(a['num_threads'] for a in pool.info() if a['internal_api']=='openblas')
def pause():
 p=Path('pause.log')
 return p.stat().st_size if p.exists() else 0
def out(**kwargs):print(json.dumps(kwargs,allow_nan=False),flush=True)
def timed(fun,n):
 t=now()
 for _ in range(n):fun()
 return (now()-t)/n
def compare(tag,fun,flops,check,reps=5,target=.008,**kwargs):
 # Measure warm inputs, random ordering each round, cross-check every output.
 data={}
 for name,call in fun.items():
    call();e=check(name)
    if not (0<=e<.001):raise ValueError((tag,name,e))
    dt=timed(call,1)
    data[name]=[min(4096,max(1,round(target/max(dt,1e-8)))),e,[]]
 r=random.Random(440)
 for i in range(reps):
    order=list(fun.keys());r.shuffle(order)
    for name in order:
        n,err,s=data[name]
        while True:
            p=pause()
            dt=timed(fun[name],n)
            if pause()==p:break
        s.append(dt)
 for name,(n,err,s) in data.items():
    md=statistics.median(s)
    out(tag=tag,name=name,ms=md*1e3,g=flops/(1e9*md),err=err,loops=n,s=[round(d*1000,6) for d in s],**kwargs)
def run():
 for n in [256,1024]:
    a=mat(n,n);b=mat(n,n);y=np.empty_like(a)
    threads(1);z=a.astype('d')@b.astype('d')
    order=list(range(1,9))+[12,16,24,32]
    random.Random(300+n).shuffle(order)
    for t in order:
        real=threads(t)
        compare('threads',{'blas':lambda:np.matmul(a,b,out=y)},2*n**3,lambda _:rel(y,z),5,.012,t=t,real=real,N=n)
 for n in (64,128,256):
    a=mat(64,n,n);b=mat(64,n,n);y=np.empty_like(a);threads(1);z=a.astype('d')@b.astype('d')
    def loop():
        for i in range(64):np.matmul(a[i],b[i],out=y[i])
    for t in [1,4]:
        threads(t)
        compare('independent',{'loop':loop,'batch':lambda:np.matmul(a,b,out=y)},128*n**3,lambda _:rel(y,z),t=t,N=n)
 for n in [512,2048]:
    a=mat(n,n);b=mat(64,n);y=np.empty_like(b)
    threads(1);z=b.astype('d')@a.astype('d').T
    def group(k):
        return lambda:[np.matmul(b[i:i+k],a.T,out=y[i:i+k]) for i in range(0,64,k)]
    for t in (1,4,6 if win else 8):
        threads(t)
        compare('reuse',{str(k):group(k) for k in [1,2,3,4,6,8,12,16,24,32,48,64]},128*n*n,lambda _:rel(y,z),t=t,N=n)
if __name__=='__main__':run()
