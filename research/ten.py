from bench import *
import subprocess,concurrent.futures as futures,threading
def worker(nt):
 if not win and nt<=4:
    os.sched_setaffinity(0,list(range(nt)))
 assert threads(nt)==nt
 # Same inputs on both nodes, 10000 distinct pairs. No disk or network copies in measured loop.
 a=rng.random((100,1024,1024),dtype=np.float32);a-=.5
 b=rng.random((100,1024,1024),dtype=np.float32);b-=.5
 y=np.empty_like(a[0])
 def task(index):
    assert index<10000
    u,v=index%100,(index//100+17*index)%100
    np.matmul(a[u],b[v],out=y)
    row,col=(23*index)%1024,(89*index)%1024
    check=np.dot(a[u,row].astype('d'),b[v,:,col].astype('d'))
    err=float(abs(check-y[row,col]))
    if not err<.0002:raise ArithmeticError(err)
    return err
 task(0)
 err=rel(y,a[0].astype('d')@b[0].astype('d'))
 assert err<1e-5
 for i in range(6):task(i)
 out(init=err)
 for line in sys.stdin:
    start,n=map(int,line.split())
    if n==0:
        if not win:
            while int(next(d/'temp1_input' for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').read_text().strip()=='k10temp').read_text())>52000:time.sleep(.3)
        for i in range(2):task(i+1)
        out(ready=True)
    else:
        dt=now()
        err=max(task(j) for j in range(start,start+n))
        out(i=start,n=n,dt=now()-dt,err=err)
def coord():
 remote=os.environ['TRIO_R']
 if not re.fullmatch(r'/tmp/trio-matriz\.[a-zA-Z0-9]+',remote):raise ValueError('TRIO_R')
 commands={'W':[sys.executable,'-B',__file__,'6'],
 'L':['ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8',remote_host(),'cd '+remote+' && export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_MAIN_FREE=1 && python3 term.py python3 ten.py 4']}
 jobs={}
 def send(p,start,n):
    p.stdin.write(f'{start} {n}\n');p.stdin.flush()
 def recv(p):
    msg=p.stdout.readline()
    if not msg:raise RuntimeError('worker')
    return json.loads(msg)
 try:
    for key,cmd in commands.items():
        jobs[key]=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    for key,p in jobs.items():out(worker=key,**recv(p))
    lock=threading.Lock()
    with futures.ThreadPoolExecutor(2) as ex:
        for lap in range(3):
            modes=[('W',8,2),('L',8,2),('WL',8,2),('WL',1,1),('WL',4,1)]
            random.Random(2026+lap).shuffle(modes)
            for mode,batch,window in modes:
                for key in mode:send(jobs[key],0,0)
                for key in mode:assert recv(jobs[key])['ready']
                ids=0;done=[];errors=[]
                def work(key):
                    nonlocal ids
                    p=jobs[key];pending=[]
                    while pending or now()<end:
                        while len(pending)<window and now()<end:
                            with lock:start=ids;ids+=batch
                            send(p,start,batch);pending.append(start)
                        if not pending:break
                        msg=recv(p);finish=now()
                        assert msg['i']==pending.pop(0) and msg['n']==batch
                        if finish<=end:
                            done.append((key,msg['i']));errors.append(msg['err'])
                startclock=now();end=startclock+10
                tasks=[ex.submit(work,key) for key in mode]
                for f in tasks:f.result()
                assert len(set(i for _,i in done))==len(done)
                counts={k:batch*sum(node==k for node,i in done) for k in mode}
                out(tag='ten',lap=lap,mode=mode,batch=batch,window=window,counts=counts,total=sum(counts.values()),err=max(errors),duration=now()-startclock)
 finally:
    for p in jobs.values():p.stdin.close()
    for p in jobs.values():p.wait(timeout=60)
if __name__=='__main__':
 if len(sys.argv)==2:worker(int(sys.argv[1]))
 else:coord()
