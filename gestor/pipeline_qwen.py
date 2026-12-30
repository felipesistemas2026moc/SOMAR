"""Experimento reproduzível de dois estágios Qwen2.5 0,5B, CPU b13801.

Dois slots de 64 posições com cache K/V F32 privado por pergunta. Carrega apenas
os tensores do trecho. Links exclusivamente por stdin/stdout de uma sessão SSH.
Os testes usam IDs das perguntas sobre as capitais do Brasil e da França, com
o mesmo molde de conversa e amostragem gulosa da referência llama-server.
"""
import argparse
from collections import deque
import hashlib
import math
import os
import re
import shlex
import statistics
import struct
import subprocess
import sys
import time

from laboratorio_ffn import c, P, I, N, S, GGUF, Context, Motor, api, receber

SHA = '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
CAMADAS, LARGURA, CTX = 24, 896, 64
F = c.c_float
INICIO = [151644,872,198,31029,3958,264,6722]
FIM = [30,1800,618,3235,976,10608,94647,13,151645,198,151644,77091,198]
PERGUNTAS = [INICIO+[653,41925]+FIM, INICIO+[2994,30825,17472]+FIM]
# 32 tokens greedy de llama-server b13801, -ub 1, F32 para K e V, sem Flash Attention.
REFERENCIA = [[6828,300,75372,271,32,6722,653,41925,3958,61124,75372,13,28024,10608,55084,78486,61696,384,6481,64,1709,668,14408,64,297,93845,6775,384,53760,436,143013,3202],
              [59604,13,28024,264,6722,2994,30825,17472,13,28024,10608,55084,17902,91963,384,70483,4744,4154,19345,796,31537,295,5690,11,73635,384,55680,14274,685,13,28024,264]]


# Referência independente obtida em llama-server b13801 com -b 32 -ub 8.
# A ordem das operações muda quando o prompt é calculado em lote.
REFERENCIA_8 = [[6828,300,75372,13,4710,6828,300,75372,3958,264,6722,653,41925,11,2205,51211,4317,134306,653,26961,409,60323,11,902,24062,653,26961,409,60323,11,41925,13],REFERENCIA[1]]


# Arquiteturas densas medidas no catálogo local. A soma de verificação protege
# a ABI dos grafos construídos a partir de dimensões conhecidas.
from typing import NamedTuple

class Dimensoes(NamedTuple):
    sha: str
    camadas: int
    largura: int
    cabecas: int
    chaves: int
    vocab: int
    ffn: int
    bytes: int

MODELOS = {
    "05": Dimensoes(SHA, 24, 896, 14, 2, 151936, 4864, 491400032),
    "14": Dimensoes("e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
                     48, 5120, 40, 8, 152064, 13824, 8988110976),
    "32": Dimensoes("48f89b4e11bb844ac98062d32bbde6dec6cc4b7aca06afdcf22b807c6c0de4dd",
                     64, 5120, 40, 8, 152064, 27648, 9028250496),
}

def conferir(path, dim):
    with open(path,'rb') as f:
        if os.fstat(f.fileno()).st_size != dim.bytes or hashlib.file_digest(f,'sha256').hexdigest()!=dim.sha:
            raise ValueError("GGUF incompatível com a arquitetura e a quantização do catálogo")


def carregar(m, path, primeiro, fim, ctx, dim=MODELOS["05"], verificado=False):
    if not verificado:
        conferir(path,dim)
    tmp=P()
    b=m.b
    meta=api(b,'gguf_init_from_file',P,c.c_char_p,GGUF)(os.fsencode(path),GGUF(True,c.pointer(tmp)))
    if not meta or not tmp:
        raise ValueError("GGUF inválido")
    result={}
    try:
        offset=api(b,'gguf_get_data_offset',S,P)(meta)
        with open(path,'rb') as f:
            for i in range(api(b,'gguf_get_n_tensors',N,P)(meta)):
                nome=api(b,'gguf_get_tensor_name',c.c_char_p,P,N)(meta,i)
                k=nome.decode()
                if k.startswith('blk.'):
                    if not primeiro<=int(k.split('.')[1])<fim:
                        continue
                elif not ((primeiro==0 and k=='token_embd.weight') or
                          (fim==dim.camadas and k in ('output.weight','output_norm.weight'))):
                    continue
                t=api(b,'ggml_get_tensor',P,P,c.c_char_p)(tmp,nome)
                nr=api(b,'ggml_nrows',N,P)(t)
                nc=api(b,'ggml_nelements',N,P)(t)//nr
                tipo=api(b,'gguf_get_tensor_type',I,P,N)(meta,i)
                size=m.row(tipo,nc)*nr
                if size!=api(b,'gguf_get_tensor_size',S,P,N)(meta,i):
                    raise ValueError('tamanho do tensor')
                f.seek(offset+api(b,'gguf_get_tensor_offset',S,P,N)(meta,i))
                w=api(b,'ggml_new_tensor_2d',P,P,I,N,N)(ctx,tipo,nc,nr)
                dst=(c.c_ubyte*size).from_address(m.ptr(w))
                if f.readinto(dst)!=size:
                    raise EOFError('peso truncado')
                result[k]=w
                if not hasattr(m,'kinds'):
                    m.kinds={}
                m.kinds[w]=tipo
    finally:
        api(b,'gguf_free',None,P)(meta)
        api(b,'ggml_free',None,P)(tmp)
    return result


class Trecho:
    def __init__(self, motor, modelo, primeiro, fim, ignorar_fim=True, bloco=1, base=None,
                 *, dim=MODELOS["05"], vagas=2, grupos=None, verificado=False, flex=False, planner=None):
        self.m=motor
        self.flex=flex
        self.planner=planner
        self.dynamic={}
        self.params=(motor,modelo,primeiro,fim,ignorar_fim)
        b=motor.b
        self.dim=dim
        self.final=fim==dim.camadas
        self.inicial=primeiro==0
        self.vagas=vagas
        if not (0<=primeiro<fim<=dim.camadas and 1<=vagas<=32 and 1<=bloco<=(32 if flex else 8)):
            raise ValueError("trecho ou lote inválido")
        self.nt=nt=1 if base is None else bloco
        self.bloco=bloco
        self.multi=self.alternativo=None
        grupos=grupos or [bloco]
        if sum(grupos)!=bloco or any(type(n)!=int or n<1 for n in grupos):
            raise ValueError("partição da FFN incompatível")
        self.fixed=grupos
        particao=grupos if base else [1]
        if base is None:
            n=fim-primeiro
            # Reserva para pesos, grafos, área de trabalho e KV de cada vaga.
            if dim.camadas==24:
                pesos_mib=96*self.inicial+144*self.final+13*n
            else:
                pesos_mib=420*self.inicial+612*self.final+(174 if dim.camadas==48 else 142)*n
            grafos=1+int(bloco>1 and not flex)*(1+int(len(grupos)>1))
            kv=2*n*dim.chaves*(dim.largura//dim.cabecas)*vagas*CTX*4
            linhas=1+(grafos-1)*bloco
            scratch=linhas*n*4*(4*dim.ffn+16*dim.largura+2*dim.cabecas*vagas*CTX)
            # Each graph materializes a contiguous transpose of V for each layer.
            scratch+=grafos*n*dim.chaves*(dim.largura//dim.cabecas)*vagas*CTX*4
            budget=((pesos_mib+128)<<20)+kv+scratch
            self.ctx=ctx=api(b,'ggml_init',P,Context)(Context(budget,None,False))
            if not ctx:
                raise MemoryError("memória insuficiente para o estágio")
            self.pesos=pesos=carregar(motor,modelo,primeiro,fim,ctx,dim,verificado)
            self.kv=[]
        else:
            if flex:
                # Separate scratch lifetime. The owner retains all weights and KV.
                scratch=nt*(fim-primeiro)*4*(17*dim.ffn+24*dim.largura+2*dim.cabecas*vagas*CTX)
                scratch+=(fim-primeiro)*dim.chaves*(dim.largura//dim.cabecas)*vagas*CTX*4
                self.ctx=ctx=api(b,'ggml_init',P,Context)(Context((96<<20)+scratch,None,False))
                if not ctx:
                    raise MemoryError('sem espaço para o grafo de projeções')
            else:
                self.ctx=ctx=base.ctx
            self.pesos=pesos=base.pesos
            self.kv=base.kv
        cab=dim.largura//dim.cabecas
        linha_kv=cab*dim.chaves
        lugares=vagas*CTX
        def op(nome,tipos,*args):
            return api(b,'ggml_'+nome,P,P,*tipos)(ctx,*args)
        def buf(ty,cols,rows):
            t=op('new_tensor_2d',[I,N,N],ty,cols,rows)
            c.memset(motor.ptr(t),0,motor.row(ty,cols)*rows)
            return t
        def norm(x,w):
            return op('mul',[P,P],op('rms_norm',[P,F],x,1e-6),w)
        def linear(w,x):
            return op('mul_mat',[P,P],w,x)
        def add(a,b):
            return op('add',[P,P],a,b)
        def reshape(x,a,b,c):
            return op('reshape_3d',[P,N,N,N],x,a,b,c)
        def perm(x,i,j,k):
            return op('permute',[P,I,I,I,I],x,i,j,k,3)
        def rope(x):
            return op('rope_ext',[P,P,P,I,I,I,F,F,F,F,F,F],
                      x,self.pos,None,cab,2,32768,1e6,1.,0.,1.,32.,1.)
        self.pos=buf(26,nt,1)
        self.idx=buf(27,nt,1)
        self.mask=buf(0,lugares,nt)
        if self.inicial:
            self.inp=buf(26,nt,1)
            x=op('get_rows',[P,P],pesos['token_embd.weight'],self.inp)
        else:
            self.inp=buf(0,dim.largura,nt)
            x=self.inp
        cache_index=0
        def cache(v):
            nonlocal cache_index
            if base is None:
                self.kv.append(buf(0,linha_kv,lugares))
            data=self.kv[cache_index]
            cache_index+=1
            flat=op('cont_2d',[P,N,N],v,linha_kv,nt)
            written=op('set_rows',[P,P,P],data,flat,self.idx)
            return reshape(written,cab,dim.chaves,lugares)
        for layer in range(primeiro,fim):
            def w(key):
                return pesos[f'blk.{layer}.{key}.weight']
            att=norm(x,w('attn_norm'))
            def project(key):
                return add(linear(w('attn_'+key),att),pesos[f'blk.{layer}.attn_{key}.bias'])
            q=perm(rope(reshape(project('q'),cab,dim.cabecas,nt)),0,2,1)
            k=perm(cache(rope(reshape(project('k'),cab,dim.chaves,nt))),0,2,1)
            v=op('cont',[P],perm(cache(project('v')),1,2,0))
            scores=linear(k,q)
            attn=op('soft_max_ext',[P,P,F,F],scores,self.mask,1/math.sqrt(cab),0.)
            z=op('cont_2d',[P,N,N],perm(linear(v,attn),0,2,1),dim.largura,nt)
            x=add(x,linear(w('attn_output'),z))
            a=norm(x,w('ffn_norm'))
            def ffn(entrada):
                h=op('swiglu_split',[P,P],linear(w('ffn_gate'),entrada),linear(w('ffn_up'),entrada))
                return linear(w('ffn_down'),h)
            if planner is not None:
                def projection(name,source,width):
                    weight=w('ffn_'+name)
                    plan=planner.plan(layer,name,weight,nt)
                    if len(plan)==1:
                        return linear(weight,source)
                    pieces=[]
                    start=0
                    for count in plan:
                        section=op('view_2d',[P,N,N,S,S],source,width,count,4*width,4*width*start)
                        pieces.append(linear(weight,section))
                        start+=count
                    # A balanced tree bounds intermediate copies even with many slices.
                    while len(pieces)>1:
                        pieces=[op('concat',[P,P,I],pieces[i],pieces[i+1],1)
                                if i+1<len(pieces) else pieces[i] for i in range(0,len(pieces),2)]
                    return pieces[0]
                gate=projection('gate',a,dim.largura)
                up=projection('up',a,dim.largura)
                activated=op('swiglu_split',[P,P],gate,up)
                saida=projection('down',activated,dim.ffn)
            elif len(particao)==1:
                saida=ffn(a)
            else:
                # Divide somente os vetores independentes da FFN, depois da
                # atenção causal. As projeções compartilham os mesmos pesos.
                pos=0
                saida=None
                for tamanho in particao:
                    fatia=op('view_2d',[P,N,N,S,S],a,dim.largura,tamanho,4*dim.largura,pos*4*dim.largura)
                    y=ffn(fatia)
                    saida=y if saida is None else op('concat',[P,P,I],saida,y,1)
                    pos+=tamanho
            x=add(x,saida)
        self.graph=api(b,'ggml_new_graph_custom',P,P,S,c.c_bool)(ctx,65536 if flex else 16384,False)
        expand=api(b,'ggml_build_forward_expand',None,P,P)
        expand(self.graph,x)
        self.interm=self.graph
        if self.final:
            self.graph=api(b,'ggml_new_graph_custom',P,P,S,c.c_bool)(ctx,65536 if flex else 16384,False)
            logits=linear(pesos['output.weight'],norm(x,pesos['output_norm.weight']))
            # A referência pede ignore_eos para forçar a mesma quantidade.
            ban=buf(0,dim.vocab,1)
            exclusion=(F*dim.vocab).from_address(motor.ptr(ban))
            if ignorar_fim:
                exclusion[151643]=exclusion[151645]=-math.inf
            x=op('argmax',[P],add(logits,ban))
            expand(self.graph,x)
        self.output=motor.ptr(x)
        self.compute=api(b,'ggml_backend_graph_compute',I,P,P)

        if base is None and bloco>1 and not flex:
            self.multi=Trecho(motor,modelo,primeiro,fim,ignorar_fim,bloco,self,
                              dim=dim,vagas=vagas)
            if len(grupos)>1:
                self.alternativo=Trecho(motor,modelo,primeiro,fim,ignorar_fim,bloco,self,
                                        dim=dim,vagas=vagas,grupos=grupos)

    def variant(self,nt,opt):
        # Lazily allocate only the widths in use. Large models keep one scratch arena.
        key=(nt,bool(opt))
        if key not in self.dynamic:
            if not 2<=nt<=self.bloco:
                raise ValueError('lote fora do plano')
            if self.dim.camadas>24 or self.vagas>8:
                self.clear_variants()
            policy=self.planner if opt else None
            slices=self.fixed if opt and nt==self.bloco else [nt]
            self.dynamic[key]=Trecho(*self.params,nt,self,dim=self.dim,vagas=self.vagas,
                                     grupos=slices,flex=True,planner=policy)
        return self.dynamic[key]

    def clear_variants(self):
        for obj in self.dynamic.values():
            obj.fechar()
        self.dynamic.clear()

    def executar(self,slot,pos,data,emitir=True,nt=1):
        if self.final and emitir and nt>1:
            raise ValueError('a interface de dois estágios só emite uma linha')
        saida=self.linhas([(slot,pos+i) for i in range(nt)],data,emitir,False)
        if self.final and emitir:
            return saida[0]
        return saida

    def linhas(self, lugares, data, emitir=False, otimizar=True):
        nt=len(lugares)
        if nt!=self.nt:
            if self.flex and self.nt==1:
                return self.variant(nt,otimizar).linhas(lugares,data,emitir,False)
            grafo=self.alternativo if otimizar and self.alternativo else self.multi
            if grafo is None or nt!=grafo.nt:
                raise ValueError('lote incompatível')
            return grafo.linhas(lugares,data,emitir,False)
        if any(not 0<=pos<CTX or not 0<=slot<self.vagas for slot,pos in lugares) or len(set(lugares))!=nt:
            raise ValueError('posição de contexto inválida')
        addr=self.m.ptr
        (c.c_int32*nt).from_address(addr(self.pos))[:]=[p for _,p in lugares]
        (c.c_int64*nt).from_address(addr(self.idx))[:]=[s*CTX+p for s,p in lugares]
        total=self.vagas*CTX
        mask=(F*(total*nt)).from_address(addr(self.mask))
        for j,(slot,pos) in enumerate(lugares):
            start=slot*CTX
            mask[total*j:total*(j+1)]=[-math.inf]*start+[0.]*(pos+1)+[-math.inf]*(total-start-pos-1)
        if self.inicial:
            if len(data)!=nt or any(not 0<=x<self.dim.vocab for x in data):
                raise ValueError('token inválido')
            (c.c_int32*nt).from_address(addr(self.inp))[:]=data
        else:
            if len(data)!=4*self.dim.largura*nt:
                raise ValueError('vetor truncado')
            c.memmove(addr(self.inp),data,len(data))
        graph=self.interm if self.final and not emitir else self.graph
        if self.compute(self.m.device,graph):
            raise RuntimeError('erro de cálculo')
        if self.final:
            return list((c.c_int32*nt).from_address(self.output)) if emitir else None
        return c.string_at(self.output,4*self.dim.largura*nt)

    def fechar(self):
        self.clear_variants()
        api(self.m.b,'ggml_free',None,P)(self.ctx)

class ModeloParams(c.Structure):
    # include/llama.h, b13801, x86-64. Usado só para ler o vocabulário.
    _fields_ = [('devices',P),('overrides',P),('ngl',I),('split',I),
                ('load',I),('lazy',I),('gpu',I),('ratios',P),('callback',P),
                ('user',P),('metadata',P),('vocab_only',c.c_bool),('check',c.c_bool),
                ('extra',c.c_bool),('no_host',c.c_bool),('no_alloc',c.c_bool),('mtp',c.c_bool)]


class Vocabulario:
    def __init__(self,a):
        d=os.path.abspath(a.motor)
        if os.name!='nt':
            self.ggml=c.CDLL(os.path.join(d,'libggml.so.1'),mode=c.RTLD_GLOBAL)
        lib=self.lib=c.CDLL(os.path.join(d,'llama.dll' if os.name=='nt' else 'libllama.so.1'))
        cb=c.CFUNCTYPE(None,I,c.c_char_p,P)
        self.log=cb(lambda *_: None)
        api(lib,'llama_log_set',None,cb,P)(self.log,None)
        opts=api(lib,'llama_model_default_params',ModeloParams)()
        opts.vocab_only=True
        self.handle=api(lib,'llama_model_load_from_file',P,c.c_char_p,ModeloParams)(os.fsencode(a.modelo),opts)
        if not self.handle:
            raise ValueError('vocabulário indisponível')
        self.vocab=api(lib,'llama_model_get_vocab',P,P)(self.handle)
        self.encode=api(lib,'llama_tokenize',I,P,c.c_char_p,I,P,I,c.c_bool,c.c_bool)
        self.decode=api(lib,'llama_detokenize',I,P,P,I,P,I,c.c_bool,c.c_bool)
        self.eos=api(lib,'llama_vocab_is_eog',c.c_bool,P,I)

    def ids(self,texto):
        if not texto.strip() or '<|' in texto:
            raise ValueError("informe uma pergunta curta sem marcadores especiais")
        data=('<|im_start|>user\n'+texto+'<|im_end|>\n<|im_start|>assistant\n').encode()
        ids=(I*CTX)()
        n=self.encode(self.vocab,data,len(data),ids,CTX,False,True)
        if not 0<n<CTX:
            raise ValueError('pergunta extensa para o contexto de 64 tokens')
        return ids[:n]

    def texto(self,ids):
        data=(I*len(ids))(*ids)
        buf=c.create_string_buffer(65536)
        n=self.decode(self.vocab,data,len(ids),buf,len(buf),True,False)
        if n<0:
            raise ValueError('não foi possível converter os tokens')
        return buf.raw[:n].decode('utf8','replace')

    def fechar(self):
        api(self.lib,'llama_model_free',None,P)(self.handle)
        api(self.lib,'llama_log_set',None,P,P)(None,None)


def servidor(a):
    motor=Motor(a.motor,a.threads,a.modulo)
    start=Trecho(motor,a.modelo,0,a.corte,bloco=a.bloco)
    inp,out=sys.stdin.buffer,sys.stdout.buffer
    out.write(b'Q05S2')
    out.flush()
    try:
        while raw:=inp.read(3):
            if len(raw)!=3:
                raise EOFError('instrução incompleta')
            slot,pos,nt=struct.unpack('<BBB',raw)
            if nt not in (1,a.bloco):
                raise ValueError('tamanho de entrada inválido')
            tokens=struct.unpack(f'<{nt}i',receber(inp,4*nt))
            out.write(start.executar(slot,pos,tokens,False,nt))
            out.flush()
    finally:
        start.fechar()


def rodada(final, proc, sobrepor, vocab=None, perguntas=PERGUNTAS, limite=32):
    inicio=time.perf_counter()
    hist=[list(q) for q in perguntas]
    fila=deque([(0,0),(1,0)])
    primeiros=[]
    def tamanho(j,i):
        return final.bloco if i+final.bloco<len(perguntas[j]) else 1
    def enviar():
        j,i=fila[0]
        nt=tamanho(j,i)
        proc.stdin.write(struct.pack(f'<BBB{nt}i',j,i,nt,*hist[j][i:i+nt]))
        proc.stdin.flush()
    if proc and sobrepor:
        enviar()
    while fila:
        if proc and not sobrepor:
            enviar()
        slot,pos=fila.popleft()
        nt=tamanho(slot,pos)
        pendente=False
        if proc:
            x=receber(proc.stdout,LARGURA*4*nt)
            if fila and sobrepor:
                enviar()
                pendente=True
        else:
            x=hist[slot][pos:pos+nt]
        emit=pos>=len(perguntas[slot])-1
        y=final.executar(slot,pos,x,emit,nt)
        if emit:
            if pos==len(perguntas[slot])-1:
                primeiros.append(time.perf_counter()-inicio)
            hist[slot].append(y)
        encerrar=emit and vocab and vocab.eos(vocab.vocab,y)
        if not encerrar and pos+1<CTX and pos+2<len(perguntas[slot])+limite:
            fila.append((slot,pos+nt))
        if proc and sobrepor and fila and not pendente:
            enviar()
    dt=time.perf_counter()-inicio
    tokens=[h[len(q):] for h,q in zip(hist,perguntas)]
    if vocab:
        return [vocab.texto(t) for t in tokens]
    esperado=REFERENCIA_8 if final.bloco==8 else REFERENCIA
    if tokens!=esperado:
        diff=[sum(a!=b for a,b in zip(x,y)) for x,y in zip(tokens,esperado)]
        raise ValueError(f"divergência no teste de referência, diferenças por consulta {diff}")
    return dt, statistics.median(primeiros),64/dt


def cliente(a):
    motor=Motor(a.motor,a.threads,a.modulo)
    final=Trecho(motor,a.modelo,a.corte if a.ssh else 0,CAMADAS,not a.consultar,a.bloco)
    proc=None
    if a.ssh:
        if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',a.ssh):
            raise ValueError('alias SSH inválido')
        cmd=shlex.join(['python3','-B',a.script,'--servir','--modelo',a.gguf_remoto,
                        '--motor',a.remoto,'--threads',str(a.linux),
                        '--modulo',a.modulo_linux,'--corte',str(a.corte),'--bloco',str(a.bloco)])
        proc=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                               '-o','ConnectTimeout=10',a.ssh,cmd],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        modos=['serie','sobreposto'] if proc else ['local']
        if proc and receber(proc.stdout,5)!=b'Q05S2':
            raise ValueError('auxiliar incompatível')
        if a.consultar:
            v=Vocabulario(a)
            try:
                entradas=[v.ids(input(f'Pergunta {i+1} > ')) for i in range(2)]
                for j,text in enumerate(rodada(final,proc,True,v,entradas,a.tokens)):
                    print(f'Resposta {j+1}',text)
            finally:
                v.fechar()
            return
        dados={k:[] for k in modos}
        for k in modos:
            rodada(final,proc,k=='sobreposto')
        for i in range(a.repeticoes):
            for k in modos[::1 if i%2==0 else -1]:
                dados[k].append(rodada(final,proc,k=='sobreposto'))
        for k,rows in dados.items():
            dt,t0,taxa=map(statistics.median,zip(*rows))
            print(k, 'tok/s',round(taxa,2),'primeiro_ms',round(t0*1000,1),'total_s',round(dt,3),
                  '64/64 por rodada', [round(y[2],2) for y in rows],flush=True)
    finally:
        final.fechar()
        if proc:
            proc.stdin.close()
            proc.wait(timeout=15)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--consultar',action='store_true')
    p.add_argument('--tokens',type=int,default=32,choices=range(1,65),metavar='1..64')
    p.add_argument('--modelo',required=True)
    p.add_argument('--motor',required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--modulo',default='haswell')
    p.add_argument('--bloco',type=int,default=1,choices=[1,8])
    p.add_argument('--corte',type=int,default=13)
    p.add_argument('--repeticoes',type=int,default=5)
    p.add_argument('--remoto')
    p.add_argument('--script')
    p.add_argument('--gguf-remoto')
    p.add_argument('--linux',type=int,default=4)
    p.add_argument('--modulo-linux',default='haswell')
    modo=p.add_mutually_exclusive_group()
    modo.add_argument('--ssh')
    modo.add_argument('--servir',action='store_true')
    a=p.parse_args()
    if a.ssh and not all((a.script,a.gguf_remoto,a.remoto)):
        p.error('informe os caminhos remotos de script, GGUF e motor')
    if not 0<a.corte<CAMADAS or not 0<min(a.linux,a.threads)<=max(a.linux,a.threads)<=512 or a.repeticoes<1:
        p.error('corte, threads ou repetições inválidas')
    if not re.fullmatch(r'[a-z0-9]+',a.modulo):
        p.error('módulo inválido')
    if a.servir:
        servidor(a)
    else:
        cliente(a)

