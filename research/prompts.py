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
    for j in range(8):
        x=base.linhas([(0,i+j)],[x],True,False)[0]
        if not j:first=now()
        ids.append(x)
    return dict(ms=(now()-t)*1000,ids=ids,prefill=(p-t)*1000,first=(first-t)*1000,plan=plan)
modes={'base':[8,1],'tail':[8,4,2,1],'wide':[32,16,8,4,2,1]}
from types import SimpleNamespace
v=pq.Vocabulario(SimpleNamespace(motor=motor,modelo=model))
queries=['Qual é a capital do Brasil?', 'Quanto é 2 + 2?', 'Descreva em uma frase como funciona a multiplicação de matrizes.', 'Qual é a diferença entre uma CPU e uma GPU?', 'Em que continente fica Angola?', 'Como se escreve bom dia em francês?', 'Um trem andou 120 km em duas horas. Qual foi a velocidade média?', 'Retorne os três primeiros números primos.', 'Explique o que é um processador de seis núcleos para uma criança.', 'Liste duas formas de economizar memória ao processar grandes quantidades de dados.', 'Por que o céu é azul?', 'Reescreva em inglês esta frase. O computador está ligado.']
for i,q in enumerate(queries):
    seq=v.ids(q)
    assert len(seq)+7<=64
    for j in range(2):
        for key in (['base','wide'] if (i+j)%2==0 else ['wide','base']):
            out(tag='prompts',n=len(seq),index=i,r=j,name=key,**run(modes[key],seq))
v.fechar()
base.fechar()
