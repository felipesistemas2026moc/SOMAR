from bench import *
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
n=2048
a=mat(n,n)
xx=[mat(64,n) for _ in range(4)];threads(1)
zz=[x.astype('d')@a.astype('d').T for x in xx];y=np.empty_like(xx[0])
threads(4)
times={i:[] for i in range(1,65)}
for i,(x,z) in enumerate(zip(xx,zz)):
 schedule=list(times);random.Random(410+i).shuffle(schedule)
 for k in schedule:
    while True:
        p=pause();ts=now()
        for j in range(0,64,k):np.matmul(x[j:j+k],a.T,out=y[j:j+k])
        dt=now()-ts
        if p==pause():break
    err=rel(y,z)
    if not err<1e-5:raise ArithmeticError((i,k,err))
    if i:times[k].append(dt*1000)
for k,s in times.items():out(tag='sweep',k=k,s=s,ms=statistics.median(s))
threads(1)
n=256
a=mat(32,n,n);b=mat(32,n,n);y=np.empty_like(a)
z=a.astype('d')@b.astype('d')
for t in (1,2,3,4,5,6,7,8,12,16,24,32):
 with ThreadPoolExecutor(t) as ex:
    bar=Barrier(t,timeout=8)
    def pre(i):
        bar.wait()
    list(ex.map(pre,range(t)))
    def calc(i):
        np.matmul(a[i],b[i],out=y[i])
    def bulk(j):
        for i in range(j,32,t):calc(i)
    def static():list(ex.map(bulk,range(t)))
    def dynamic():list(ex.map(calc,range(32)))
    compare('workers',{'static':static,'dynamic':dynamic},64*n**3,lambda _:rel(y,z),5,.01,t=t)
# Compare new batches to fitted group sizes, including uneven tails.
from qffn import lf,motor,path
from laboratorio_telemetria import agrupar_por_tempo
nt=6 if win else 4
m=lf.Motor(motor,nt,'haswell')
w=m.ler(next(path.glob('*0.5b*gguf')),0)
width=w[0][1]
engines={}
sample=mat(64,width).tobytes()
costs={}
for k in range(1,33):
    f=lf.FFN(m,w,k);engines[k]=f
    data=sample[:4*width*k];f(data)
    costs[k]=statistics.median(timed(lambda:f(data),1) for _ in range(3))
for count in (7,8,13,21,32,43,64):
    try:plan=agrupar_por_tempo(costs,count)
    except ValueError:
        plan=agrupar_por_tempo(costs,32)*(count//32)+(agrupar_por_tempo(costs,count%32) if count%32 else [])
    def fixed(k):return [k]*(count//k)+([count%k] if count%k else [])
    methods={'fixed4':fixed(4),'fixed8':fixed(8),'max':fixed(32),'adaptive':plan}
    if not all(sum(g)==count and 0<min(g)<=max(g)<=32 for g in methods.values()):raise ValueError()
    def apply(g,x):
        off=0;ys=[]
        for k in g:
            end=off+4*k*width;ys.append(engines[k](x[off:end]));off=end
        return b''.join(ys)
    s={key:[] for key in methods};errs=[]
    for i in range(5):
        x=mat(count,width).tobytes()
        ref=np.frombuffer(apply([1]*count,x),'f')
        seq=list(methods.keys());random.Random(100+i).shuffle(seq)
        for key in seq:
            while True:
                p=pause();st=now();res=apply(methods[key],x);dt=now()-st
                if p==pause():break
            err=rel(np.frombuffer(res,'f'),ref);errs.append(err)
            if not err<.01:raise ValueError(err)
            s[key].append(dt*1000)
    out(tag='adaptive',count=count,plan=plan,ms={k:statistics.median(v) for k,v in s.items()},err=max(errs))
for f in engines.values():f.close()
