from qffn import *
import pipeline_qwen as pq
label=sys.argv[1]
model=next(path.glob('*'+{'05':'0.5b','14':'14B','32':'32B'}[label]+'*gguf'))
dim=pq.MODELOS[label]
if not win:
    if label!='05' and int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable')).split()[1])<11500000:raise MemoryError('margem')
    os.sched_setaffinity(0,[0,1])
    sensor=next(d/'temp1_input' for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').read_text().strip()=='k10temp')
def cooldown():
    if not win:
        while int(sensor.read_text())>52000:time.sleep(.5)
m=lf.Motor(motor,6 if win else 2,'haswell')
t0=now()
base=pq.Trecho(m,str(model),0,dim.camadas,bloco=32,dim=dim,vagas=1,flex=True)
wide=base.variant(32,False)
small=pq.Trecho(m,str(model),0,dim.camadas,bloco=8,base=base,dim=dim,vagas=1,grupos=([8] if win else [4,4]),flex=True)
out(load=now()-t0)
def do(block,idx):
    prompt=(pq.PERGUNTAS[idx]+pq.REFERENCIA_8[idx])[:33]
    assert len(prompt)==33
    phase=pause();stamp=now()
    for i in range(0,32,block):
        obj=small if block==8 else wide
        obj.linhas([(0,k) for k in range(i,i+block)],prompt[i:i+block],False,False)
    p=now();ids=[];x=prompt[-1]
    for i in range(4):
        x=base.linhas([(0,32+i)],[x],True,False)[0]
        ids.append(x)
        if not i:first=now()
    finish=now()
    return dict(prefill=p-stamp,first=first-stamp,rest=finish-first,total=finish-stamp,ids=ids,interrupted=pause()!=phase)
cooldown()
for k in (8,32):
 obj=small if k==8 else wide
 obj.linhas([(0,j) for j in range(k)],([42]*k),False,False)
for r in range(6 if label=='05' else 2):
 for block in ([8,32] if r%2==0 else [32,8]):
    cooldown()
    out(tag='full',model=label,round=r,block=block,**do(block,r%2))
small.fechar()
base.fechar()
