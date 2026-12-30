from qffn import *
threads(1)
m=lf.Motor(motor,4,'haswell')
P,I,S,N=lf.P,lf.I,lf.S,lf.N
api=lf.api;b=m.b
n=2048
a=mat(n,n);x=mat(64,n)
z=x.astype('d')@a.astype('d').T
tensor=api(b,'ggml_new_tensor_2d',P,P,I,N,N)
matmul=api(b,'ggml_mul_mat',P,P,P,P)
run=api(b,'ggml_backend_graph_compute',I,P,P)
traits=api(b,'ggml_get_type_traits',c.POINTER(lf.Traits),I)
for kind in (0,1,8,2,10):
    tc=traits(kind).contents
    ag=c.create_string_buffer(m.row(kind,n)*n)
    if kind==0:c.memmove(ag,a.ctypes.data,a.nbytes)
    elif kind==1:c.memmove(ag,m.half(a.tobytes()),a.size*2)
    else:
        if not tc.from_float:raise RuntimeError(tc.name)
        c.CFUNCTYPE(None,P,P,N)(tc.from_float)(a.ctypes.data,ag,a.size)
    ctx=api(b,'ggml_init',P,lf.Context)(lf.Context(48<<20,None,False))
    w=tensor(ctx,kind,n,n)
    c.memmove(m.ptr(w),ag,len(ag))
    refs={}
    for k in [1,2,4,8,16,32,64]:
        X=tensor(ctx,0,n,k);Y=matmul(ctx,w,X)
        graph=api(b,'ggml_new_graph',P,P)(ctx)
        api(b,'ggml_build_forward_expand',None,P,P)(graph,Y)
        refs[k]=(m.ptr(X),m.ptr(Y),graph)
    y=np.empty_like(x)
    def test(k):
        xx,yy,g=refs[k]
        size=k*n*4;X=x.ctypes.data;Y=y.ctypes.data
        for i in range(0,x.nbytes,size):
            c.memmove(xx,X+i,size)
            if run(m.device,g):raise RuntimeError()
            c.memmove(Y+i,yy,size)
    errors={}
    for k in refs:
        test(k);errors[k]=rel(y,z)
        if errors[k]>.65 or not np.isfinite(errors[k]):raise ValueError((kind,errors[k]))
    compare('precision',{k:lambda k=k:test(k) for k in refs.keys()},2*n*n*64,lambda k:abs(rel(y,z)-errors[k]),5,.007,kind=tc.name.decode(),weight_bytes=len(ag),original_err=errors)
    api(b,'ggml_free',None,P)(ctx)
