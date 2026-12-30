from qffn import *
P,I,S,N=lf.P,lf.I,lf.S,lf.N
api=lf.api
m=lf.Motor(motor,2,'haswell')
b=m.b
tensor=api(b,'ggml_new_tensor_2d',P,P,I,N,N)
mult=api(b,'ggml_mul_mat',P,P,P,P)
run=api(b,'ggml_backend_graph_compute',I,P,P)
traits=api(b,'ggml_get_type_traits',c.POINTER(lf.Traits),I)
for tag in ['14B','32B']:
  weights=m.ler(next(path.glob('*'+tag+'*gguf')),0)
  for idx in [0,2]:
    kind,n,rows,ag=weights[idx]
    ctx=api(b,'ggml_init',P,lf.Context)(lf.Context((128<<20)+len(ag),None,False))
    w=tensor(ctx,kind,n,rows);c.memmove(m.ptr(w),ag,len(ag))
    refs={}
    for k in [1,2,3,4,5,6,7,8,9,10,12,15,16,17,24,31,32,33,48,64]:
        X=tensor(ctx,0,n,k);Y=mult(ctx,w,X)
        graph=api(b,'ggml_new_graph',P,P)(ctx)
        api(b,'ggml_build_forward_expand',None,P,P)(graph,Y)
        refs[k]=(m.ptr(X),m.ptr(Y),graph)
    ss={k:[] for k in refs};errs={k:[] for k in refs}
    x=mat(64,n)
    def call(k,x):
        xx,yy,g=refs[k]
        c.memmove(xx,x.ctypes.data,k*n*4)
        if run(m.device,g):raise RuntimeError()
        return np.frombuffer(c.string_at(yy,k*rows*4),dtype='f').reshape(k,rows)
    for k in refs:call(k,x)
    for i in range(3):
        x=mat(64,n)
        seq=list(refs);random.Random(i+44).shuffle(seq)
        vals={}
        for k in seq:
            while True:
                p=pause();ts=now();y=call(k,x);dt=now()-ts
                if p==pause():break
            ss[k].append(dt*1e3/k)
            vals[k]=y
        # Check all vectors against individual products with the exact same weights.
        z=np.vstack([call(1,x[j:]) for j in range(64)])
        for k in seq:
            err=rel(vals[k],z[:k])
            if not err<.01:raise ValueError((tag,idx,k,err))
            errs[k].append(err)
    for k in refs:out(tag=tag,weight=traits(kind).contents.name.decode(),proj=idx,k=k,ms=statistics.median(ss[k]),s=ss[k],err=max(errs[k]))
    api(b,'ggml_free',None,P)(ctx)
