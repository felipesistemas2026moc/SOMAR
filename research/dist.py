from ten import *
from concurrent.futures import ThreadPoolExecutor
def run():
    remote=os.environ['TRIO_R']
    if not re.fullmatch(r'/tmp/trio-matriz\.[a-zA-Z0-9]+',remote):raise ValueError('TRIO_R')
    paths={'W':[sys.executable,'-B','ten.py','6'],
       'L':['ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',remote_host(),'cd '+remote+' && export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_MAIN_FREE=1 && python3 term.py python3 ten.py 2']}
    workers={}
    def do(k,start,n):
        p=workers[k]
        p.stdin.write(f'{start} {n}\n');p.stdin.flush()
        msg=json.loads(p.stdout.readline())
        assert msg['i']==start and msg['n']==n
        return msg
    try:
        for k in paths:workers[k]=subprocess.Popen(paths[k],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        for k,p in workers.items():out(worker=k,**json.loads(p.stdout.readline()))
        with ThreadPoolExecutor(2) as ex:
            # Calibrate using separate tasks for a proportional split.
            v={k:ex.submit(do,k,800,32) for k in workers}
            d={k:f.result()['dt'] for k,f in v.items()}
            share=max(1,min(255,round(256*d['L']/(d['L']+d['W']))))
            out(share=share,times=d)
            for i in range(5):
                modes=['W','equal','proportional','dynamic1','dynamic8']
                random.Random(98+i).shuffle(modes)
                for mode in modes:
                    counts={'L':0,'W':0}
                    lock=threading.Lock()
                    index=0
                    def dispatch(k):
                        nonlocal index
                        if mode.startswith('dynamic'):
                            batch=int(mode[-1])
                            while True:
                                with lock:
                                    if index>=256:break
                                    j=index;index+=batch
                                do(k,j+i*256,batch);counts[k]+=batch
                        else:
                            num={'W':256,'equal':128,'proportional':share}[mode]
                            start,n=(0,num) if k=='W' else (num,256-num)
                            if n:do(k,start+i*256,n)
                            counts[k]=n
                    ts=now()
                    fs=[ex.submit(dispatch,k) for k in workers]
                    for f in fs:f.result()
                    dt=now()-ts
                    assert sum(counts.values())==256
                    out(tag='dist',lap=i,mode=mode,ms=dt*1000,counts=counts)
                time.sleep(1)
    finally:
        for p in workers.values():p.stdin.close()
        for p in workers.values():p.wait(timeout=45)
run()
