from gpu import *
import threading,concurrent.futures as fut
n=1024
threads(6)
a=rng.random((100,n,n),dtype=np.float32);a-=.5
b=rng.random((100,n,n),dtype=np.float32);b-=.5
K=cl.Program(ctx,source.replace('TYPE4','float4')).build().mult
A=[cl.Buffer(ctx,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=x) for x in a]
B=[cl.Buffer(ctx,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=x) for x in b]
C=cl.Buffer(ctx,flags.WRITE_ONLY,size=a[0].nbytes)
outputs={dev:np.empty_like(a[0]) for dev in ['CPU','GPU']}
def job(i,device):
    y=outputs[device]
    u,v=i%100,(i//100+17*i)%100
    if device=='CPU':
        np.matmul(a[u],b[v],out=y)
    else:
        K(q,(n//4,n//4),(16,4),A[u],B[v],C,np.int32(n));cl.enqueue_copy(q,y,C)
    row,col=i*23%n,i*89%n
    diff=abs(np.dot(a[u,row].astype('d'),b[v,:,col].astype('d'))-y[row,col])
    if not diff<.0002:raise ValueError(diff)
    return float(diff)
for i in range(100):job(i,'GPU')
for device in ['CPU','GPU']:
    job(0,device)
    err=rel(outputs[device],a[0].astype('d')@b[0].astype('d'))
    assert err<1e-5
    out(device=device,err=err)
with fut.ThreadPoolExecutor(2) as ex:
 for lap in range(3):
    modes=['cpu6','gpu','mixed5','mixed6']
    random.Random(21+lap).shuffle(modes)
    for mode in modes:
        devices=['GPU'] if mode=='gpu' else (['CPU'] if mode=='cpu6' else ['CPU','GPU'])
        threads(5 if mode=='mixed5' else 6)
        for d in devices:job(1,d)
        lock=threading.Lock()
        index=0
        def process(d):
            global index
            err=0;count=0
            while now()<end:
                with lock:i=index;index+=1
                assert i<10000
                diff=job(i,d)
                if now()<=end:count+=1;err=max(diff,err)
            return count,err
        end=now()+10
        fs={d:ex.submit(process,d) for d in devices}
        stats={k:f.result() for k,f in fs.items()}
        out(tag='gpu10',lap=lap,mode=mode,stats=stats,total=sum(x[0] for x in stats.values()))
