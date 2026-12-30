from bench import *
threads(1)
lib=c.CDLL(str(Path(os.environ['SOMAR_BLOCK']).resolve()))
P=c.c_void_p;I=c.c_int
lib.blocked.argtypes=[I]*4+[P]*3
lib.post.argtypes=[I,I]+[P]*4
lib.post.restype=lib.blocked.restype=None
for n in [256,512]:
 a=mat(n,n);b=mat(n,n);y=np.empty_like(a);z=a.astype('d')@b.astype('d')
 def job(tile,mode,pre=0):
    args=[n,tile,mode,pre]+[r.ctypes.data for r in (a,b,y)]
    return lambda:lib.blocked(*args)
 fn={'blas':lambda:np.matmul(a,b,out=y),'scalar':job(64,0)}
 for i in [8,16,32,64,128,256,512]:
    if i<=n:fn['tile'+str(i)]=job(i,1)
 for pre in [2,4,8,16]:fn['pre64+'+str(pre)]=job(64,1,pre)
 compare('tile',fn,2*n**3,lambda k:rel(y,z),7,.008,N=n)
for n in [65536,4194304]:
 a=mat(n);b=mat(n);y=np.empty_like(a);buf=np.empty_like(a)
 z=np.maximum(a+.25,0)*b
 ptr=[r.ctypes.data for r in (a,b,y,buf)]
 compare('post',{'fused':lambda:lib.post(n,1,*ptr),'split':lambda:lib.post(n,0,*ptr)},n*3,lambda k:rel(y,z),9,.008,N=n)
# Same tasks in two orders; buffers exceed L3 when combined.
for n in [512,2048]:
 a=mat(8,n,n);b=mat(8,8,n);y=np.empty_like(b)
 z=b.astype('d')@a.astype('d').transpose(0,2,1)
 ops=[[ (a[i],b[i,j],y[i,j]) for j in range(8)] for i in range(8)]
 order1=[op for row in ops for op in row]
 order2=[op for row in zip(*ops) for op in row]
 def execute(order):
    for w,x,o in order:np.matmul(w,x,out=o)
 compare('order',{'by_weight':lambda:execute(order1),'round_robin':lambda:execute(order2),'batch':lambda:np.matmul(b,a.transpose(0,2,1),out=y)},128*n**2,lambda k:rel(y,z),7,.006,N=n)
