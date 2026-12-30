from bench import *
import pyopencl as cl
dev=next(d for p in cl.get_platforms() for d in p.get_devices() if d.type==cl.device_type.GPU)
ctx=cl.Context([dev])
q=cl.CommandQueue(ctx)
flags=cl.mem_flags
source="""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void mult(__global const TYPE4 *A,__global const TYPE4 *B,__global float4 *C,int n) {
 int i=4*get_global_id(1),j=get_global_id(0);
 int w=n/4;
 float4 a=0,b=0,c=0,d=0;
 for(int k=0;k<w;k++){
    float4 r=convert_float4(A[i*w+k]), s=convert_float4(A[(i+1)*w+k]),t=convert_float4(A[(i+2)*w+k]),u=convert_float4(A[(i+3)*w+k]);
    #pragma unroll
    for(int l=0;l<4;l++){
        float4 v=convert_float4(B[(4*k+l)*w+j]);
        a=fma(r[l],v,a); b=fma(s[l],v,b); c=fma(t[l],v,c); d=fma(u[l],v,d);
    }
 }
 C[i*w+j]=a; C[(i+1)*w+j]=b; C[(i+2)*w+j]=c; C[(i+3)*w+j]=d;
}
"""
def setup(a,b,half=False):
 n=len(a)
 ker=cl.Program(ctx,source.replace('TYPE4','half4' if half else 'float4')).build().mult
 A=cl.Buffer(ctx,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=a.astype('f2' if half else 'f'))
 B=cl.Buffer(ctx,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=b.astype('f2' if half else 'f'))
 C=cl.Buffer(ctx,flags.WRITE_ONLY,size=a.nbytes)
 def start(m,ls=(8,8),output=C):
    return ker(q,(n//4,m//4),ls,A,B,output,np.int32(n))
 return A,B,C,start
if __name__=='__main__':
 for n in (512,1024):
    threads(1);a=mat(n,n);b=mat(n,n);y=np.empty_like(a)
    z=a.astype('d')@b.astype('d')
    for half in (False,True):
        A,B,C,go=setup(a,b,half)
        def case(ls):
            return lambda:go(n,ls).wait()
        def read(_):
            cl.enqueue_copy(q,y,C);return rel(y,z)
        sizes=[(8,4),(8,8),(16,4),(16,8),(16,16)]
        compare('gpu',{str(i):case(i) for i in sizes},2*n**3,read,7,.012,N=n,half=half)
        if half:continue
        def both(m,async_):
            def call():
                if m:
                    go(m);evt=cl.enqueue_copy(q,y[:m],C,is_blocking=False);q.flush()
                    if not async_:evt.wait()
                if m<n:np.matmul(a[m:],b,out=y[m:])
                if m:evt.wait()
            return call
        def full():
            cl.enqueue_copy(q,A,a,is_blocking=False);cl.enqueue_copy(q,B,b,is_blocking=False)
            go(n);cl.enqueue_copy(q,y,C)
        for t in (4,6):
            threads(t)
            funcs={str(i)+'of8':both(i*n//8,True) for i in range(9)}
            funcs['serial4']=both(n//2,False)
            funcs['gpu_all_copies']=full
            compare('mixed',funcs,2*n**3,lambda _:rel(y,z),7,.014,t=t,N=n)
        # enqueue on a single in-order queue, then reuse two output buffers
        C2=cl.Buffer(ctx,flags.WRITE_ONLY,size=a.nbytes)
        def pipeline(slots):
            def run():
                for i in range(8):
                    ev=go(n,output=(C,C2)[i%slots])
                    if slots==1:ev.wait()
                q.finish()
            return run
        def validate(name):
            err=read(name)
            if name=='two':
                cl.enqueue_copy(q,y,C2);err=max(err,rel(y,z))
            return err
        compare('buffers',{'one':pipeline(1),'two':pipeline(2)},16*n**3,validate,5,.02,N=n)
