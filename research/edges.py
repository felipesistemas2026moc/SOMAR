from qffn import *
P,I,S,N=lf.P,lf.I,lf.S,lf.N
api=lf.api
m=lf.Motor(motor,2,'haswell')
b=m.b
tensor=api(b,'ggml_new_tensor_2d',P,P,I,N,N)
mult=api(b,'ggml_mul_mat',P,P,P,P)
run=api(b,'ggml_backend_graph_compute',I,P,P)
traits=api(b,'ggml_get_type_traits',c.POINTER(lf.Traits),I)
flag=os.environ.get('GGML_CPU_TILED_MM','default')
def weights():
 if win:
    n=2048
    a=mat(n,n)
    for kind in [12,10,14]:
        tc=traits(kind).contents
        ag=c.create_string_buffer(m.row(kind,n)*n)
        if not tc.from_float:raise RuntimeError(tc.name)
        c.CFUNCTYPE(None,P,P,N)(tc.from_float)(a.ctypes.data,ag,a.size)
        yield 'synthetic',0,(kind,n,n,ag)
 else:
    for tag in ['14B','32B']:
        weights=m.ler(next(path.glob('*'+tag+'*gguf')),0)
        for idx in [0,2]:
            yield tag,idx,weights[idx]
for tag,idx,(kind,n,rows,ag) in weights():
    ctx=api(b,'ggml_init',P,lf.Context)(lf.Context((128<<20)+len(ag),None,False))
    w=tensor(ctx,kind,n,rows);c.memmove(m.ptr(w),ag,len(ag))
    refs={}
    for k in [1,4,7,8,9,16,17,32,33,64]:
        X=tensor(ctx,0,n,k);Y=mult(ctx,w,X)
        graph=api(b,'ggml_new_graph',P,P)(ctx)
        api(b,'ggml_build_forward_expand',None,P,P)(graph,Y)
        refs[k]=(m.ptr(X),m.ptr(Y),graph)
    def call(k,x):
        xx,yy,g=refs[k]
        c.memmove(xx,x.ctypes.data,k*n*4)
        if run(m.device,g):raise RuntimeError()
        return c.string_at(yy,k*rows*4)
    def apply(seq,x):
        pos=0;arr=[]
        for k in seq:
            arr.append(call(k,x[pos:]));pos+=k
        return np.frombuffer(b''.join(arr),'f')
    for k in (8,16,17,32,33):
        choices={8:[4,4],16:[4]*4,17:[16,1],32:[16,16],33:[32,1]}
        sets=[[k],choices[k]]
        times=[[],[]]
        err=[[],[]]
        for i in range(10 if win else 6):
            x=mat(k,n)
            result=[None,None]
            for j in [i%2,1-i%2]:
                while True:
                    p=pause();ts=now();result[j]=apply(sets[j],x);dur=now()-ts
                    if pause()==p:break
                if i>=2:times[j].append(dur*1e3)
            if i>=2:
                z=apply([1]*k,x)
                for j in range(2):
                    delta=rel(result[j],z)
                    if not delta<.01:raise ValueError()
                    err[j].append(delta)
        out(tag=tag,weight=traits(kind).contents.name.decode(),k=k,sets=sets,ms=[statistics.median(g) for g in times],s=times,err=list(map(max,err)))
    api(b,'ggml_free',None,P)(ctx)
