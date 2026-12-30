from qffn import *
import pipeline_qwen as pq
model=str(next(path.glob('*0.5b*gguf')))
dim=pq.MODELOS['05']
m=lf.Motor(motor,6 if win else 2,'haswell')
base=pq.Trecho(m,model,0,dim.camadas,bloco=32,dim=dim,vagas=1,flex=True)
wide=base.variant(32,False)
graphs={1:base,32:wide}
for k in (2,4,8,16):
 graphs[k]=base.variant(k,False)
for k in graphs:graphs[k].linhas([(0,i) for i in range(k)],[42]*k)
def run(order,seq):
    t=now();i=0;plan=[]
    while i<len(seq)-1:
        k=next(k for k in order if i+k<len(seq));plan.append(k)
        graphs[k].linhas([(0,j) for j in range(i,i+k)],seq[i:i+k])
        i+=k
    p=now()
    ids=[];x=seq[-1]
    for j in range(4):
        x=base.linhas([(0,i+j)],[x],True,False)[0]
        if not j:first=now()
        ids.append(x)
    return dict(ms=(now()-t)*1000,ids=ids,prefill=(p-t)*1000,first=(first-t)*1000,plan=plan)
modes={'base':[8,1],'tail':[8,4,2,1],'wide':[32,16,8,4,2,1]}
for n in [22,23,24,33,48,54]:
 for j in range(5):
    idx=j%2
    seq=(pq.PERGUNTAS[idx]+pq.REFERENCIA_8[idx])[:n];assert len(seq)==n
    order=list(modes);random.Random(57+j).shuffle(order)
    for key in order:
        out(tag='tail',n=n,r=j,name=key,**run(modes[key],seq))
base.fechar()
