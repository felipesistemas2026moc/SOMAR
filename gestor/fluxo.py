"""SOMAR 0.9 · inferência CPU de Qwen2.5 denso em estágios locais ou SSH.

Use fluxo --plano arquivo.json --comparar ou fluxo --plano arquivo.json --consultar.
A sessão usa um único processo por trecho, cache KV separado por pergunta e
ativações FP32. O agrupamento é compilado no grafo de cada camada do trecho.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

from somar import History, Planner, batches, widths, signature, cpu_id
from laboratorio_ffn import Motor, receber, medir_particao
from pipeline_qwen import Trecho, Vocabulario, MODELOS, PERGUNTAS, CTX, conferir


def inteiro(x, baixo, alto):
    if type(x) is not int or not baixo <= x <= alto:
        raise ValueError(f"esperado inteiro de {baixo} a {alto}")
    return x


def particao(valor, bloco):
    if valor in ('inteiro','projecoes'):
        return [bloco]
    if valor == 'auto':
        return None
    if not isinstance(valor, list) or not 1 <= len(valor) <= bloco or sum(
            inteiro(n, 1, bloco) for n in valor) != bloco:
        raise ValueError("grupos devem cobrir exatamente o bloco")
    return valor


def validar_no(no, dim, bloco):
    if not isinstance(no,dict) or set(no)-{'ssh','winrm','usuario','programa','modelo','fim','threads','grupos','cpus','camadas','por_camada'}:
        raise ValueError("campos do estágio inválidos")
    inteiro(no.get('threads'),1,512)
    inteiro(no.get('fim'),1,dim.camadas)
    particao(no.get('grupos','auto'),bloco)
    individual=no.get('por_camada',False)
    if type(individual) is not bool or individual and no.get('grupos')!='projecoes':
        raise ValueError('por_camada requer grupos projecoes')
    layers=no.get('camadas',{})
    if not isinstance(layers,dict) or (layers and no.get('grupos')!='projecoes'):
        raise ValueError('camadas requer grupos projecoes')
    for key,overrides in layers.items():
        if (not re.fullmatch(r'0|[1-9][0-9]?',str(key)) or not isinstance(overrides,dict)
                or not overrides or set(overrides)-{'gate','up','down'}):
            raise ValueError('camada ou projeção inválida')
        for values in overrides.values():
            if not isinstance(values,list):
                raise ValueError('use uma lista por projeção')
            particao(values,bloco)
    ids=no.get('cpus',[])
    if not isinstance(ids,list) or any(type(i)!=int or not 0<=i<65536 for i in ids) or len(ids)!=len(set(ids)):
        raise ValueError("CPUs lógicas inválidas")
    path=no.get('modelo','')
    if not isinstance(path,str) or not path:
        raise ValueError("informe o GGUF do estágio")
    if 'usuario' in no and 'winrm' not in no:
        raise ValueError('use usuario somente com winrm')
    if 'winrm' in no:
        if 'ssh' in no or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*',no['winrm']):
            raise ValueError('nome do servidor WinRM inválido')
        if not re.fullmatch(r'[a-zA-Z]:\\(?:[^":<>|?*\r\n]+\\)?(?:TrioIA|SOMAR)\.exe',no.get('programa',''),re.I):
            raise ValueError('use o caminho absoluto do SOMAR.exe no Windows')
        if not re.fullmatch(r'[a-zA-Z]:\\[^":<>|?*\r\n]+\.gguf',path,re.I):
            raise ValueError('use o caminho absoluto do GGUF no Windows')
        if 'usuario' in no and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@\\-]*',no['usuario']):
            raise ValueError('nome de usuário WinRM inválido')
    elif 'ssh' in no:
        if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',no['ssh']):
            raise ValueError('use um alias SSH configurado')
        for k in ('programa','modelo'):
            if not re.fullmatch(r'(?:/[a-zA-Z0-9_./-]+|[a-zA-Z]:[\\/][a-zA-Z0-9_./\\-]+)',no.get(k,'')):
                raise ValueError('use caminhos SSH absolutos sem espaços')
    elif 'programa' in no:
        raise ValueError('o executável local é o próprio SOMAR')


def validar(plano):
    if not isinstance(plano,dict) or set(plano)-{'arquitetura','bloco','consultas','tokens','estagios','amostras','adaptar','historico','verificar'}:
        raise ValueError("campos do plano inválidos")
    arch=plano.get('arquitetura','05')
    if arch not in MODELOS:
        raise ValueError("use arquitetura 05, 14 ou 32 do catálogo")
    dim=MODELOS[arch]
    bloco=inteiro(plano.get('bloco',8),1,32)
    for key in ('adaptar','historico','verificar'):
        if key in plano and type(plano[key]) is not bool:
            raise ValueError('controle booleano inválido')
    if bloco>8 and not plano.get('adaptar',True):
        raise ValueError('blocos maiores que oito exigem adaptação')
    qtd=inteiro(plano.get('consultas',2),1,32)
    tokens=inteiro(plano.get('tokens',16),1,CTX)
    amostras=inteiro(plano.get('amostras',5),1,200)
    nos=plano.get('estagios')
    if not isinstance(nos,list) or not nos:
        raise ValueError("informe pelo menos um estágio")
    inicio=0
    configs=[]
    for no in nos:
        validar_no(no,dim,bloco)
        if no['fim']<=inicio:
            raise ValueError("os cortes devem ser crescentes")
        layers=no.get('camadas',{})
        if any(not inicio<=int(key)<no['fim'] for key in layers):
            raise ValueError('camada fora do estágio')
        grouping=no.get('grupos','projecoes' if bloco>8 else 'auto')
        if grouping=='auto' and bloco>8:
            grouping='projecoes'
        flex=plano.get('adaptar',bloco>8 or grouping=='projecoes')
        if not flex and grouping=='projecoes':
            raise ValueError('projeções exigem adaptação')
        configs.append(dict(arquitetura=arch,bloco=bloco,vagas=qtd,inicio=inicio,
            fim=no['fim'],amostras=amostras,threads=no['threads'],
            grupos=grouping,cpus=no.get('cpus',[]),camadas=layers,por_camada=no.get('por_camada',False),
            adaptar=flex,historico=plano.get('historico',True)))
        inicio=no['fim']
    if inicio!=dim.camadas:
        raise ValueError("faltam camadas no fim do modelo")
    if any(c['adaptar'] for c in configs):
        for cfg in configs:
            cfg['adaptar']=True
    return dim,qtd,tokens,configs


def afinidade(ids):
    if not ids:
        return
    if os.name=='nt':
        import ctypes
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        if max(ids)>=64:
            raise ValueError('use IDs do primeiro grupo de CPUs no Windows')
        if not api.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(sum(1<<i for i in ids))):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        if not set(ids)<=os.sched_getaffinity(0):
            raise ValueError("CPU não oferecida")
        os.sched_setaffinity(0,ids)


def agente(a):
    inp,out=sys.stdin.buffer,sys.stdout.buffer
    cfg=json.loads(inp.readline(131072))
    dim=MODELOS[cfg['arquitetura']]
    inicio=inteiro(cfg['inicio'],0,dim.camadas-1)
    fim=inteiro(cfg['fim'],inicio+1,dim.camadas)
    bloco=inteiro(cfg['bloco'],1,32)
    vagas=inteiro(cfg['vagas'],1,32)
    n=inteiro(cfg['amostras'],1,200)
    validar_no(dict(modelo=a.modelo,fim=fim,threads=cfg['threads'],grupos=cfg['grupos'],
                    camadas=cfg.get('camadas',{}),por_camada=cfg.get('por_camada',False),cpus=cfg['cpus']),dim,bloco)
    grupos=particao(cfg['grupos'],bloco)
    ids=cfg['cpus']
    if not isinstance(ids,list) or any(type(i)!=int or not 0<=i<65536 for i in ids):
        raise ValueError('CPU inválida')
    afinidade(ids)
    conferir(a.modelo,dim)
    motor=Motor(a.motor,inteiro(cfg['threads'],1,512),a.modulo)
    medicao=None
    if grupos is None and bloco>1:
        args=argparse.Namespace(otimizar_lotes=bloco,amostras=n,tolerancia=0.01)
        medicao=medir_particao(args,motor,motor.ler(a.modelo,inicio))
        grupos=medicao['recomendado']
    grupos=grupos or [1]
    flexible=cfg['adaptar']
    hist=History(cfg['historico'] and cfg['grupos']=='projecoes')
    planner=None
    if cfg['grupos']=='projecoes':
        planner=Planner(motor,dim,cfg,a.modulo,hist)
    parte=Trecho(motor,a.modelo,inicio,fim,not cfg['consulta'],bloco,
                 dim=dim,vagas=vagas,grupos=grupos,verificado=True,flex=flexible,planner=planner)
    try:
        if flexible and bloco>1:
            parte.variant(bloco,True)
        profile=dict(decisoes=planner.counts,reusos=planner.reused,
                     persistente=hist.db is not None) if planner else None
        print(json.dumps(dict(versao=9,perfil=profile,camadas=[inicio,fim],grupos=grupos,
                              medicao=medicao,modulo=a.modulo)),flush=True)
        while raw:=inp.read(1):
            nt=raw[0]
            if nt not in (widths(bloco) if flexible else (1,bloco)):
                raise ValueError('lote incompatível')
            emitir,otimizar=receber(inp,2)
            if emitir>1 or otimizar>1:
                raise ValueError('controle de fluxo inválido')
            linha=receber(inp,2*nt)
            lugares=list(zip(linha[::2],linha[1::2]))
            data=receber(inp,nt*4*(1 if parte.inicial else dim.largura))
            if parte.inicial:
                data=struct.unpack('<%di'%nt,data)
            start=time.perf_counter_ns()
            res=parte.linhas(lugares,data,emitir,otimizar)
            dt=time.perf_counter_ns()-start
            if parte.final:
                res=struct.pack('<%di'%nt,*res) if emitir else b''
            out.write(struct.pack('<Q',dt)+res)
            out.flush()
    finally:
        parte.fechar()
        hist.close()


class Estagio:
    def __init__(self,no,cfg,dim,consulta,a):
        self.cfg=cfg
        self.final=cfg['fim']==dim.camadas
        self.dim=dim
        args=['--agente','--modelo',no['modelo']]
        self.winrm='winrm' in no
        if self.winrm:
            if os.name!='nt':
                raise ValueError('o transporte WinRM requer coordenador Windows')
            shell=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
            cmd=[str(shell),'-NoProfile','-NoLogo','-File',str(Path(__file__).with_name('fluxo_winrm.ps1')),
                 '-Servidor',no['winrm'],'-Programa',no['programa'],'-Modelo',no['modelo']]
            if 'usuario' in no:
                cmd.extend(['-Usuario',no['usuario']])
        elif 'ssh' in no:
            cmd=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                 '-o','ConnectTimeout=10','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
                 no['ssh'],no['programa'],'fluxo',*args]
        elif os.environ.get('TRIO_BIN'):
            cmd=[os.environ['TRIO_BIN'],'fluxo',*args]
        else:
            cmd=[sys.executable,'-B',__file__,'--motor',a.motor,'--modulo',a.modulo,*args]
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            self.enviar(json.dumps(dict(cfg,consulta=consulta)).encode()+b'\n',0)
            self.proc.stdin.flush()
            linha=self.proc.stdout.readline(65536)
            if not linha:
                raise RuntimeError("o estágio encerrou antes de carregar o trecho")
            self.info=json.loads(linha)
            if self.info['versao']!=9 or self.info['camadas']!=[cfg['inicio'],cfg['fim']]:
                raise ValueError("versão ou intervalo de camadas incompatível")
        except BaseException:
            self.fechar()
            raise

    def enviar(self,pacote,esperado):
        if self.winrm:
            pacote=struct.pack('<II',len(pacote),esperado)+pacote
        self.proc.stdin.write(pacote)

    def calcular(self,lugares,dados,emitir,otimizar):
        n=len(lugares)
        pacote=bytes((n,emitir,otimizar))+bytes(x for par in lugares for x in par)+dados
        size=4*n*(int(emitir) if self.final else self.dim.largura)
        self.enviar(pacote,size+8)
        self.proc.stdin.flush()
        dt=struct.unpack('<Q',receber(self.proc.stdout,8))[0]
        return receber(self.proc.stdout,size),dt

    def fechar(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

def entrada(perguntas,bloco,adaptar=False):
    # A máscara impede que uma pergunta veja o cache de outra. O último
    # token de cada pergunta entra na primeira rodada de emissão.
    pares=[(s,i) for s,q in enumerate(perguntas) for i in range(len(q)-1)]
    grupos=[]
    if adaptar:
        pos=0
        for k in batches(len(pares),bloco):
            grupos.append(pares[pos:pos+k])
            pos+=k
        return grupos
    i=0
    while i<len(pares):
        n=bloco if i+bloco<=len(pares) else 1
        grupos.append(pares[i:i+n])
        i+=n
    return grupos


def rodada(estagios,perguntas,bloco,limite,sobrepor,otimizar,vocab=None):
    # Uma fila de ativações por fronteira. Cada estágio tem uma só chamada
    # em voo. Jobs distintos podem ocupar simultaneamente máquinas distintas.
    flexible=getattr(estagios[0],'cfg',{}).get('adaptar',False)
    if flexible and not otimizar:
        bloco=max(k for k in widths(bloco) if k<=8)
    adapt=flexible and otimizar
    hist=[list(q) for q in perguntas]
    filas=[deque() for _ in estagios]
    ocupado=set()
    tempos=[0]*len(estagios)
    chamadas=[0]*len(estagios)
    inicio=time.perf_counter()
    primeiros=[]
    def inserir(lugares,emitir):
        while lugares:
            n=next(k for k in widths(bloco) if k<=len(lugares)) if adapt else (bloco if len(lugares)>=bloco else 1)
            lote,lugares=lugares[:n],lugares[n:]
            dados=struct.pack('<%di'%n,*(hist[s][pos] for s,pos in lote))
            filas[0].append((lote,dados,emitir))
    # As filas são FIFO. Cada emissão passa por todos os estágios depois
    # das linhas de entrada de que depende, sem barreira entre PCs.
    for lote in entrada(perguntas,bloco,adapt):
        inserir(lote,False)
    inserir([(s,len(q)-1) for s,q in enumerate(perguntas)],True)
    pendentes={}
    with ThreadPoolExecutor(max_workers=len(estagios)) as pool:
        while any(filas) or pendentes:
            for i in reversed(range(len(estagios))):
                if not filas[i] or i in ocupado or (not sobrepor and pendentes):
                    continue
                lote,data,emitir=filas[i].popleft()
                tarefa=pool.submit(estagios[i].calcular,lote,data,emitir,otimizar)
                pendentes[tarefa]=(i,lote,emitir)
                ocupado.add(i)
            concluidas,_=wait(pendentes,return_when=FIRST_COMPLETED)
            for tarefa in concluidas:
                i,lote,emitir=pendentes.pop(tarefa)
                ocupado.remove(i)
                data,dt=tarefa.result()
                tempos[i]+=dt
                chamadas[i]+=1
                if i<len(estagios)-1:
                    filas[i+1].append((lote,data,emitir))
                elif emitir:
                    proximos=[]
                    for (s,pos),token in zip(lote,struct.unpack('<%di'%len(lote),data)):
                        if pos!=len(hist[s])-1 or not 0<=token<estagios[-1].dim.vocab:
                            raise RuntimeError('emissão fora de ordem ou token inválido')
                        if len(hist[s])==len(perguntas[s]):
                            primeiros.append(time.perf_counter()-inicio)
                        hist[s].append(token)
                        if len(hist[s])-len(perguntas[s])<limite and not (vocab and vocab.eos(vocab.vocab,token)):
                            proximos.append((s,pos+1))
                    inserir(proximos,True)
    dt=time.perf_counter()-inicio
    ids=[h[len(q):] for h,q in zip(hist,perguntas)]
    total=sum(map(len,ids))
    if not vocab and total!=limite*len(perguntas):
        raise RuntimeError('rodada incompleta')
    return ids,dict(segundos=round(dt,5),tokens=total,tps=round(total/dt,3),
                    primeiro_ms=round(statistics.median(primeiros)*1000,2),
                    calculo_ms=[round(v/1e6,2) for v in tempos],chamadas=chamadas)


def executar(a):
    if a.painel:
        dados=json.load(sys.stdin)
        plano=dados['plano']
    else:
        with open(a.plano,encoding='utf-8-sig') as f:
            plano=json.load(f)
    dim,qtd,tokens,configs=validar(plano)
    bloco=configs[0]['bloco']
    nos=plano['estagios']
    vocab=None
    partes=[]
    try:
        if a.consultar:
            if 'ssh' in nos[-1] or 'winrm' in nos[-1]:
                raise ValueError("para consultas, deixe o estágio de saída no coordenador com o GGUF local")
            a.modelo=nos[-1]['modelo']
            conferir(a.modelo,dim)
            vocab=Vocabulario(a)
            if a.painel:
                if len(dados['perguntas'])!=qtd:
                    raise ValueError("informe uma pergunta por vaga do plano")
                perguntas=[vocab.ids(q) for q in dados['perguntas']]
            else:
                perguntas=[vocab.ids(input(f'Pergunta {i+1} > ')) for i in range(qtd)]
        else:
            perguntas=[PERGUNTAS[i%2] for i in range(qtd)]
        if any(len(q)+tokens-1>CTX for q in perguntas):
            raise ValueError('entrada e geração excedem as 64 posições privadas por consulta')
        inicio=time.perf_counter()
        # Aguarde todos os carregamentos mesmo em caso de falha para poder
        # fechar também os processos que concluíram por último.
        with ThreadPoolExecutor(max_workers=len(nos)) as pool:
            lista=[pool.submit(Estagio,no,cfg,dim,a.consultar,a) for no,cfg in zip(nos,configs)]
            wait(lista)
            partes=[f.result() for f in lista if not f.exception()]
            for f in lista:
                f.result()
        print(json.dumps(dict(carga_s=round(time.perf_counter()-inicio,3),
            estagios=[p.info for p in partes])),flush=True)
        def medir(sobrepor,otimizar):
            return rodada(partes,perguntas,bloco,tokens,sobrepor,otimizar,vocab)
        key=signature('run',cpu_id(),a.modulo,configs,tokens,
                      [(no.get('ssh'),no.get('winrm')) for no in nos])
        history=History(configs[0]['historico'] and configs[0]['adaptar'])
        previous=history.read(key,7) or {}
        if a.consultar:
            use=not a.inteiro and not (isinstance(previous,dict) and previous.get('evitar'))
            ids,med=medir(not a.serie,use)
            if not use and not a.inteiro:
                med['historico']=previous.get('reason','control')
            med['estrategia']='adaptive' if use else 'control'
            if use and plano.get('verificar',configs[0]['adaptar'] and plano.get('arquitetura')=='32'):
                reference,base=medir(False,False)
                extra=base['segundos']
                if ids!=reference:
                    history.save(key,dict(evitar=True,reason='token'))
                    extra=med['segundos']
                    ids,med=reference,base
                    med.update(estrategia='control',rejeitado=True)
                med['validacao_s']=extra
            print(json.dumps(med))
            for i,seq in enumerate(ids):
                if a.painel:
                    print(json.dumps(dict(resposta=i+1,texto=vocab.texto(seq))),flush=True)
                else:
                    print(f'Resposta {i+1}',vocab.texto(seq))
            return
        modos=[('inteiro_serie',False,False),('grupos_serie',False,True)]
        if len(partes)>1:
            modos.extend([('inteiro_pipeline',True,False),('grupos_pipeline',True,True)])
        referencia,_=medir(False,False)
        dados={k:[] for k,_,_ in modos}
        for i in range(a.repeticoes):
            for k,s,g in modos[::1 if i%2==0 else -1]:
                ids,med=medir(s,g)
                diff=sum(x!=y for aa,bb in zip(ids,referencia) for x,y in zip(aa,bb))
                if diff and not g:
                    raise RuntimeError(f"{diff} tokens divergiram com a FFN inteira. Verifique os estágios")
                med['divergentes']=diff
                dados[k].append(med)
                print(json.dumps(dict(modo=k,rodada=i+1,**med)),flush=True)
        if configs[0]['adaptar']:
            selected='grupos_pipeline' if len(partes)>1 else 'grupos_serie'
            control=selected.replace('grupos','inteiro')
            failed=any(r['divergentes'] for k,rows in dados.items() if k.startswith('grupos') for r in rows)
            losses=sum(a['segundos']>b['segundos']*1.05 for a,b in zip(dados[selected],dados[control]))
            slow=losses>=2 and losses>len(dados[selected])/2
            history.save(key,dict(evitar=failed or slow,reason='token' if failed else ('cost' if slow else 'ok')))
        for k,rows in dados.items():
            print(json.dumps(dict(resumo=k,mediana_tps=statistics.median(r['tps'] for r in rows),
                mediana_s=statistics.median(r['segundos'] for r in rows),
                divergentes=sum(r['divergentes'] for r in rows),
                tokens=sum(r['tokens'] for r in rows))),flush=True)
    finally:
        if 'history' in locals():
            history.close()
        for parte in partes:
            parte.fechar()
        if vocab:
            vocab.fechar()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motor',required=True)
    p.add_argument('--modulo',default='haswell')
    p.add_argument('--modelo')
    p.add_argument('--plano')
    p.add_argument('--painel',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--repeticoes',type=int,default=3)
    p.add_argument('--inteiro',action='store_true',help='consulta de controle sem partição')
    p.add_argument('--serie',action='store_true',help='consulta sem sobreposição')
    modo=p.add_mutually_exclusive_group(required=True)
    modo.add_argument('--agente',action='store_true',help=argparse.SUPPRESS)
    modo.add_argument('--comparar',action='store_true')
    modo.add_argument('--consultar',action='store_true')
    a=p.parse_args()
    if not re.fullmatch('[a-z0-9]+',a.modulo) or a.repeticoes<1:
        p.error('módulo ou repetições inválidos')
    if a.agente:
        if not a.modelo:
            p.error("informe o modelo do agente")
        agente(a)
    else:
        if not a.plano and not a.painel:
            p.error("informe --plano")
        try:
            executar(a)
        except (ValueError, OSError, EOFError, RuntimeError, MemoryError, TypeError, KeyError) as exc:
            if a.painel:
                print(json.dumps(dict(erro=str(exc)[:350])),flush=True)
            else:
                print(f"SOMAR · {exc}",file=sys.stderr)
            sys.exit(1)
