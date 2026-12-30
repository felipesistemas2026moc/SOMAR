from bench import *
from concurrent.futures import ThreadPoolExecutor
import subprocess
# Weights already loaded, same seed. Send activations and actually recover all FP32 outputs.
n=2048
a=mat(n,n)
def pack(x,q):
 if q==4:return x.tobytes()
 if q==2:return x.astype('<f2').tobytes()
 s=np.maximum(1e-20,np.max(np.abs(x),axis=1,keepdims=True))/127
 return s.tobytes()+np.rint(x/s).astype('i1').tobytes()
def unpack(x,q,r):
 if q in (4,2):return np.frombuffer(x,'<f'+str(q)).reshape(r,n).astype('f',copy=False)
 return np.frombuffer(x,'i1',offset=4*r).reshape(r,n)*np.frombuffer(x,'<f4',count=r).reshape(r,1)
def length(q,r):return n*r*q+4*r*(q==1)
def server():
 threads(2)
 stdin=sys.stdin.buffer;stdout=sys.stdout.buffer
 stdout.write(b'OK');stdout.flush()
 while header:=stdin.read(2):
    rows,q=header
    x=unpack(stdin.read(length(q,rows)),q,rows)
    y=x@a.T
    stdout.write(pack(y,q));stdout.flush()
def client():
 remote=os.environ['TRIO_R']
 if not re.fullmatch(r'/tmp/trio-matriz\.[a-zA-Z0-9]+',remote):raise ValueError('TRIO_R')
 cmd=['ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',remote_host(),'cd '+remote+' && export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 && python3 term.py python3 net.py worker']
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 try:
    assert p.stdout.read(2)==b'OK'
    threads(1)
    xs=[mat(64,n) for _ in range(8)]
    refs=[x.astype('d')@a.astype('d').T for x in xs]
    threads(6)
    def transport(x,q):
        p.stdin.write(bytes([len(x),q])+pack(x,q));p.stdin.flush()
        return unpack(p.stdout.read(length(q,len(x))),q,len(x))
    modes=[(0,4,0)]+[(r,q,1) for q in [4,2,1] for r in [8,16,32,64]]+[(32,4,0),(32,1,0)]
    measurements={m:[] for m in modes};errors={m:[] for m in modes}
    with ThreadPoolExecutor(1) as ex:
        for i,x in enumerate(xs):
            random.Random(246+i).shuffle(modes)
            for m in modes:
                r,q,async_=m
                y=np.empty_like(x);ts=now()
                if r and async_:future=ex.submit(transport,x[:r],q)
                elif r:y[:r]=transport(x[:r],q)
                if r<64:np.matmul(x[r:],a.T,out=y[r:])
                if r and async_:y[:r]=future.result()
                dt=now()-ts;err=rel(y,refs[i])
                if not err<.02:raise ValueError((m,err))
                if i:measurements[m].append(dt*1e3);errors[m].append(err)
    for m in sorted(modes):
        out(tag='network',remote=m[0],q=m[1],async_=m[2],ms=statistics.median(measurements[m]),s=measurements[m],err=max(errors[m]),bytes=2*length(m[1],m[0]))
 finally:
    p.stdin.close();p.wait(30)
if __name__=='__main__':server() if len(sys.argv)>1 else client()
