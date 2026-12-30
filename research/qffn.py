from bench import *
import laboratorio_ffn as lf
threads(1)
path=Path(os.environ.get('SOMAR_MODELS',Path.home()/'TrioIA'/'Modelos'))
motor=Path(os.environ['SOMAR_MOTOR'])
def go(label,layer,t,packs,r):
 m=lf.Motor(motor,t,'haswell')
 w=m.ler(next(path.glob('*'+label+'*gguf')),layer)
 wid=w[0][1]; size=sum(len(x[3]) for x in w)
 fs={}
 try:
    for n,parts in packs:
        xs=[mat(n,wid).tobytes() for _ in range(r+1)]
        def run(k,x):
            step=k*wid*4
            return b''.join(fs[k](x[i:i+step]) for i in range(0,len(x),step))
        for k in sorted(set([1]+parts)):
            if k not in fs:fs[k]=lf.FFN(m,w,k)
            run(k,xs[0])
        samples={k:[] for k in parts}
        errs={k:[] for k in parts}
        for i in range(1,r+1):
            order=parts.copy();random.Random(42+i).shuffle(order)
            vals={}
            for k in order:
                while True:
                    p=pause();ts=now();res=run(k,xs[i]);dt=now()-ts
                    if pause()==p:break
                vals[k]=np.frombuffer(res,'f')
                samples[k].append(dt*1e3)
            ref=vals[1] if 1 in vals else np.frombuffer(run(1,xs[i]),'f')
            for k in order:
                err=rel(vals[k],ref)
                if not math.isfinite(err) or err>.01:raise ValueError((label,k,err))
                errs[k].append(err)
        for k in parts:
            out(tag='qffn',mod=label,layer=layer,t=t,n=n,group=k,ms=statistics.median(samples[k]),s=samples[k],err=max(errs[k]),weight=size,types=[x[0] for x in w])
 finally:
    for f in fs.values():f.close()
    lf.api(m.b,'ggml_backend_free',None,lf.P)(m.device)
if __name__=='__main__':
 for t in ([1,4,6,7,12] if win else [1,2,4,5,8]):
    go('0.5b',0,t,[(8,[1,2,4,8]),(64,[1,2,4,8,16,32])],7)
 if not win:
    for t in (2,4):
        for model in ['14B','32B']:
            for layer in [0,11,31]:
                go(model,layer,t,[(8,[1,2,4,8])]+([(64,[4,8,16,32])] if layer==0 else []),5 if layer==0 else 3)
