"""Sonda FFN do Trio IA. Executar só com GGUF Qwen2.5 e motores b13801 verificados.
O Linux lê um bloco, entrega o trecho necessário ao parceiro e serve por stdio SSH.
Nada é instalado. Não há porta RPC pública nem recebimento de caminhos pelo servidor.
"""
import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import struct
import subprocess
import sys
import time

P, I, N, S = c.c_void_p, c.c_int, c.c_int64, c.c_size_t


class Context(c.Structure):
    _fields_ = [('size', S), ('memory', P), ('no_alloc', c.c_bool)]


class GGUF(c.Structure):
    _fields_ = [('no_alloc', c.c_bool), ('context', c.POINTER(P))]


def api(lib, name, ret, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = ret, args
    return f


class Traits(c.Structure):
    # ggml/include/ggml.h b13801. Apenas para o módulo CPU desta revisão.
    _fields_ = [('name', c.c_char_p), ('block', N), ('interleave', N), ('size', S),
                ('quant', c.c_bool), ('to_float', P), ('from_float', P)]


class Motor:
    def __init__(self, path, threads, module):
        d = Path(path).resolve()
        win = os.name == 'nt'
        if win:
            self.dll_dir = os.add_dll_directory(str(d))
        elif (d/'libgomp.so.1').is_file():
            self.gomp = c.CDLL(str(d/'libgomp.so.1'), mode=c.RTLD_GLOBAL)
        self.b = c.CDLL(str(d / ('ggml-base.dll' if win else 'libggml-base.so.1')), mode=c.RTLD_GLOBAL)
        cpu = c.CDLL(str(d / (f'ggml-cpu-{module}.dll' if win else f'libggml-cpu-{module}.so')))
        self.cpu = cpu
        self.device = api(cpu, 'ggml_backend_cpu_init', P)()
        if not self.device:
            raise RuntimeError("Falha no módulo CPU")
        api(cpu, 'ggml_backend_cpu_set_n_threads', None, P, I)(self.device, threads)
        self.row = api(self.b, 'ggml_row_size', S, I, N)
        self.ptr = api(self.b, 'ggml_get_data', P, P)

        t=api(self.b,'ggml_get_type_traits',c.POINTER(Traits),I)(8).contents
        if t.name!=b'q8_0' or t.block!=32 or t.size!=34 or not t.to_float or not t.from_float:
            raise RuntimeError('ABI de Q8_0 incompatível')
        rowfn=c.CFUNCTYPE(None,P,P,N)
        self.to8,self.from8=rowfn(t.from_float),rowfn(t.to_float)

    def quant(self, data):
        n=len(data)//4
        if n%32:
            raise ValueError('vetor incompatível com Q8_0')
        out=c.create_string_buffer(n//32*34)
        self.to8(data,out,n)
        return out.raw

    def dequant(self, data):
        n=len(data)//34*32
        out=c.create_string_buffer(n*4)
        self.from8(data,out,n)
        return out.raw

    def half(self, data):
        n=len(data)//4
        out=c.create_string_buffer(n*2)
        api(self.b,'ggml_fp32_to_fp16_row',None,P,P,N)(data,out,n)
        return out.raw

    def expand(self, data):
        n=len(data)//2
        out=c.create_string_buffer(n*4)
        api(self.b,'ggml_fp16_to_fp32_row',None,P,P,N)(data,out,n)
        return out.raw

    def ler(self, path, bloco):
        ctx = P()
        b = self.b
        meta = api(b, 'gguf_init_from_file', P, c.c_char_p, GGUF)(os.fsencode(path), GGUF(True, c.pointer(ctx)))
        if not meta or not ctx:
            raise ValueError("índice GGUF")
        weights = []
        try:
            base = api(b, 'gguf_get_data_offset', S, P)(meta)
            with open(path, 'rb') as f:
                for part in ('gate', 'up', 'down'):
                    k = f'blk.{bloco}.ffn_{part}.weight'.encode()
                    i = api(b, 'gguf_find_tensor', N, P, c.c_char_p)(meta, k)
                    if i < 0:
                        raise ValueError(k)
                    t = api(b, 'ggml_get_tensor', P, P, c.c_char_p)(ctx, k)
                    rows = api(b, 'ggml_nrows', N, P)(t)
                    cols = api(b, 'ggml_nelements', N, P)(t) // rows
                    tipo = api(b, 'gguf_get_tensor_type', I, P, N)(meta, i)
                    f.seek(base + api(b, 'gguf_get_tensor_offset', S, P, N)(meta, i))
                    length = api(b, 'gguf_get_tensor_size', S, P, N)(meta, i)
                    if not 0 < length < 1 << 30 or length != rows*self.row(tipo, cols):
                        raise ValueError("peso incompatível")
                    data = f.read(length)
                    if len(data) != length:
                        raise ValueError("peso truncado")
                    weights.append((tipo, cols, rows, data))
        finally:
            api(b, 'gguf_free', None, P)(meta)
            api(b, 'ggml_free', None, P)(ctx)
        return weights

    def fatia(self, weights, start, end):
        if start % 256 or end % 256 or not 0 <= start < end <= weights[0][2]:
            raise ValueError("corte incompatível com a quantização")
        result = []
        for j, (tipo, cols, rows, data) in enumerate(weights):
            stride = self.row(tipo, cols)
            if j < 2:
                result.append((tipo, cols, end-start, data[start*stride:end*stride]))
            else:
                lo, hi = self.row(tipo, start), self.row(tipo, end)
                result.append((tipo, end-start, rows, b''.join(
                    data[i+lo:i+hi] for i in range(0, len(data), stride))))
        return result


class FFN:
    def __init__(self, m, pesos, lote=1):
        if not 1 <= lote <= 32:
            raise ValueError("lote incompatível")
        self.lote = lote
        b = m.b
        self.device = m.device
        self.width, n = pesos[0][1:3]
        if [x[1:3] for x in pesos] != [(self.width, n), (self.width, n), (n, self.width)]:
            raise ValueError("dimensões Qwen incompatíveis")
        arena = (16 << 20) + 4*lote*(3*n+2*self.width) + sum(len(t[3]) for t in pesos)
        ctx = api(b, 'ggml_init', P, Context)(Context(arena, None, False))
        self.ctx = ctx
        tensor = api(b, 'ggml_new_tensor_2d', P, P, I, N, N)
        matmul = api(b, 'ggml_mul_mat', P, P, P, P)
        ts = []
        for kind, cols, rows, data in pesos:
            if not 0 < cols <= 65536 or not 0 < rows <= 65536 or len(data) != rows*m.row(kind, cols):
                raise ValueError("dimensão ou tamanho inválido")
            t = tensor(ctx, kind, cols, rows)
            c.memmove(m.ptr(t), data, len(data))
            ts.append(t)
        x = tensor(ctx, 0, self.width, self.lote)
        a, u = matmul(ctx, ts[0], x), matmul(ctx, ts[1], x)
        h = api(b, 'ggml_swiglu_split', P, P, P, P)(ctx, a, u)
        y = matmul(ctx, ts[2], h)
        self.x, self.y = m.ptr(x), m.ptr(y)
        self.graph = api(b, 'ggml_new_graph', P, P)(ctx)
        api(b, 'ggml_build_forward_expand', None, P, P)(self.graph, y)
        self.run = api(b, 'ggml_backend_graph_compute', I, P, P)
        self.free = api(b, 'ggml_free', None, P)

    def __call__(self, data):
        if len(data) != 4*self.width*self.lote:
            raise ValueError("entrada")
        c.memmove(self.x, data, len(data))
        if self.run(self.device, self.graph):
            raise RuntimeError("erro de cálculo ggml")
        return c.string_at(self.y, len(data))

    def close(self):
        self.free(self.ctx)


def rel(a, b):
    x, y = memoryview(a).cast('f'), memoryview(b).cast('f')
    return math.sqrt(sum((i-j)**2 for i,j in zip(x,y))/max(1e-30, sum(i*i for i in y)))


def soma(a, b):
    x, y = memoryview(a).cast('f'), memoryview(b).cast('f')
    return struct.pack(f'<{len(x)}f', *(i+j for i, j in zip(x,y)))


def gerar(n):
    g = random.Random(42)
    return struct.pack(f'<{n}f', *(g.uniform(-1, 1) for _ in range(n)))


def tempo(fn, n):
    fn()
    samples = []
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns()-t)/1e6)
    return round(statistics.median(samples), 4)


def receber(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError("fim prematuro do ensaio")
    return b


def medir_particao(args, m, pesos):
    """Calibra a FFN e valida a partição em rodadas independentes e intercaladas."""
    from laboratorio_telemetria import agrupar_por_tempo
    n = args.otimizar_lotes
    width = pesos[0][1]
    x = gerar(n * width)
    passo = width * 4
    custos = {}
    solo = FFN(m, pesos)
    try:
        referencia = b"".join(solo(x[i*passo:(i+1)*passo]) for i in range(n))
    finally:
        solo.close()
    # Calibrar um tamanho de cada vez limita as cópias simultâneas dos pesos.
    for k in range(1, n+1):
        f = FFN(m, pesos, k)
        try:
            parte = x[:k*passo]
            erro = rel(f(parte), referencia[:k*passo])
            if not math.isfinite(erro):
                raise ArithmeticError("resultado da FFN inválido")
            if erro <= args.tolerancia:
                custos[k] = tempo(lambda: f(parte), args.amostras)
        finally:
            f.close()
    grupos = agrupar_por_tempo(custos, n)
    motores = {}
    try:
        for k in set(grupos + [n]):
            motores[k] = FFN(m, pesos, k)
        def executar(plano):
            pos = 0
            saidas = []
            for k in plano:
                fim = pos + k * passo
                saidas.append(motores[k](x[pos:fim]))
                pos = fim
            return b"".join(saidas)
        tempos = [[], []]
        planos = [[n], grupos]
        desvios = [rel(executar(p), referencia) for p in planos]
        if not all(math.isfinite(v) for v in desvios) or desvios[1] > args.tolerancia:
            raise ArithmeticError("partição fora da tolerância")
        for i in range(args.amostras):
            for j in (i % 2, 1 - i % 2):
                ini = time.perf_counter_ns()
                executar(planos[j])
                tempos[j].append((time.perf_counter_ns()-ini)/1e6)
        antes, depois = map(statistics.median, tempos)
        usar = grupos != [n] and depois < antes and desvios[0] <= args.tolerancia
        return dict(entradas=n, grupos=grupos, calibracao_ms=custos,
            amostras_por_modo=args.amostras, ms_inteiro=round(antes,4),
            ms_grupos=round(depois,4), erro_relativo=desvios,
            reducao_percentual=round(100*(1-depois/antes),2),
            recomendado=grupos if usar or desvios[0] > args.tolerancia else [n])
    finally:
        for f in motores.values():
            f.close()


def medir_lotes(args, m, pesos):
    """Mesmas entradas independentes, uma FFN, pesos quantizados compartilhados."""
    width = pesos[0][1]
    base = gerar(16 * width)
    xs = [base[i*4*width:(i+1)*4*width] for i in range(16)]
    solo = FFN(m, pesos)
    try:
        refs = [solo(x) for x in xs]
        for n in (1,2,4,8,16):
            f = FFN(m, pesos, n) if n > 1 else solo
            try:
                x = b''.join(xs[:n])
                erro = rel(f(x), b''.join(refs[:n]))
                if not math.isfinite(erro):
                    raise ArithmeticError("saída inválida")
                def separados():
                    return [solo(xs[i]) for i in range(n)]
                def juntos():
                    return f(x)
                amostras = [[], []]
                for i in range(args.amostras):
                    for modo in (i%2, 1-i%2):
                        ini = time.perf_counter_ns()
                        (separados, juntos)[modo]()
                        amostras[modo].append((time.perf_counter_ns()-ini)/1e6)
                antes, depois = map(statistics.median, amostras)
                print(json.dumps(dict(entradas=n, ms_separadas=round(antes,4),
                    ms_lote=round(depois,4), ms_por_entrada=round(depois/n,4),
                    erro_relativo=erro)), flush=True)
            finally:
                if f is not solo:
                    f.close()
    finally:
        solo.close()


def lado_linux(args, m):
    pesos = m.ler(args.modelo, args.camada)
    n, h = pesos[0][1:3]
    if args.otimizar_lotes:
        return print(json.dumps(medir_particao(args, m, pesos)), flush=True)
    if args.lotes:
        return medir_lotes(args,m,pesos)
    corte = round(h*args.fracao/256)*256
    if args.estagios:
        if args.local:
            raise ValueError("o teste de estágios requer o par SSH")
        # Duas FFN consecutivas, com entradas independentes. Exclui atenção,
        # normalizações e residual. A rede recebe somente ativações FP32.
        second = FFN(m,m.ler(args.modelo,args.camada+1))
        inp,out=sys.stdin.buffer,sys.stdout.buffer
        header=dict(n=n,pesos=[(*w[:3],len(w[3])) for w in pesos])
        out.write(json.dumps(header).encode()+b'\n')
        for w in pesos:
            out.write(w[3])
        out.flush()
        while op:=inp.read(1):
            if op!=b'S':
                raise ValueError('comando inválido')
            out.write(second(receber(inp,n*4)))
            out.flush()
        second.close()
        return
    x = gerar(n)
    full = FFN(m, pesos)
    y = full(x)
    ms = tempo(lambda: full(x), args.amostras)
    full.close()
    left = FFN(m, m.fatia(pesos, 0, corte))
    part = m.fatia(pesos, corte, h)
    right = FFN(m, part)
    err = rel(soma(left(x), right(x)), y)
    right.close()
    header = dict(n=n,h=h,corte=corte,ms_local=ms,erro_local=err,
                  pesos=[(*w[:3], len(w[3])) for w in part])
    if args.local:
        print(header)
        return
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(json.dumps(header).encode()+b'\n')
    for w in part:
        out.write(w[3])
    out.write(y)
    if args.comparar_cliente:
        for w in pesos:
            out.write(w[3])
    out.flush()
    while op := inp.read(1):
        if op == b'F':
            z = left(receber(inp, n*4))
        elif op == b'Q':
            z=m.quant(left(m.dequant(receber(inp,n//32*34))))
        elif op == b'H':
            z=m.half(left(m.expand(receber(inp,n*2))))
        else:
            raise ValueError('operação inválida')
        out.write(z)
        out.flush()

def estagios(args, first, inp, out):
    n = first.width
    base=gerar(n)
    entradas=[base[4*i:]+base[:4*i] for i in range(8)]
    def lote(sobrepor):
        ys=[]
        for i,x in enumerate(entradas):
            a=first(x)
            if sobrepor and i:
                ys.append(receber(inp,n*4))
            out.write(b'S'+a)
            out.flush()
            if not sobrepor:
                ys.append(receber(inp,n*4))
        if sobrepor:
            ys.append(receber(inp,n*4))
        return ys
    ref=lote(False)
    datas=[[],[]]
    for i in range(args.amostras):
        for modo in [i%2,1-i%2]:
            inicio=time.perf_counter_ns()
            y=lote(modo)
            datas[modo].append((time.perf_counter_ns()-inicio)/1e6)
            if y!=ref:
                raise ValueError('divergência entre estágios e série')
    print(json.dumps(dict(entradas=len(ref),identicas=True,
          ms_serie=statistics.median(datas[0]),ms_sobreposto=statistics.median(datas[1]))),flush=True)


def cliente(args, m):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',args.ssh):
        raise ValueError("indique o alias SSH de confiança")
    remote = shlex.join(['python3','-B',args.script,'--motor',args.remoto,
                         '--modelo',args.modelo,'--camada',str(args.camada),
                         '--threads',str(args.linux),'--amostras',str(args.amostras),
                         '--modulo',args.modulo_linux,'--fracao',str(args.fracao),'--servir'] + (['--estagios'] if args.estagios else []) + (['--comparar-cliente'] if args.comparar_cliente else []))
    cmd = ['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
           '-o','ConnectTimeout=10',args.ssh,remote]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    inp, out = proc.stdout, proc.stdin
    try:
        info = json.loads(inp.readline(2048))
        n = info['n']
        if not 1 <= n <= 65536:
            raise ValueError("entrada excessiva")
        specs = info.pop('pesos')
        if len(specs)!=3 or any(not 0<k[3]<1<<30 or k[0] not in (2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29) for k in specs):
            raise ValueError('pesos incompatíveis')
        right = FFN(m,[(a,b,d,receber(inp,size)) for a,b,d,size in specs])
        if args.estagios:
            estagios(args,right,inp,out)
            right.close()
            return
        x, y = gerar(n), receber(inp,n*4)
        if args.comparar_cliente:
            h=info['h']
            ts=[]
            for j,(kind,_,_,_) in enumerate(specs):
                cols,rows=(n,h) if j<2 else (h,n)
                size=m.row(kind,cols)*rows
                if size>1<<30:
                    raise ValueError('tensor excessivo')
                ts.append((kind,cols,rows,receber(inp,size)))
            local=FFN(m,ts)
            info['ms_cliente']=tempo(lambda:local(x),args.amostras)
            info['erro_cliente']=rel(local(x),y)
            local.close()
            del ts
        info['ms_parte_cliente'] = tempo(lambda:right(x),args.amostras)
        def paralelo(fmt):
            if fmt=='q8':
                out.write(b'Q'+m.quant(x))
            elif fmt=='fp16':
                data=m.half(x)
                out.write(b'H'+data)
            else:
                out.write(b'F'+x)
            out.flush()
            parte=right(x)
            if fmt=='q8':
                other=m.dequant(receber(inp,n//32*34))
            elif fmt=='fp16':
                other=m.expand(receber(inp,2*n))
            else:
                other=receber(inp,n*4)
            return soma(parte,other)
        for fmt in ('fp32','fp16','q8'):
            info['ms_'+fmt]=tempo(lambda:paralelo(fmt),args.amostras)
            info['erro_'+fmt]=rel(paralelo(fmt),y)
        right.close()
        if not math.isfinite(info['erro_fp32']) or info['erro_fp32']>0.001:
            raise ValueError(f"comparação com FFN integral falhou {info}")
        print(json.dumps(info),flush=True)
    finally:
        out.close()
        if proc.wait(timeout=30):
            raise RuntimeError("auxiliar interrompido")


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motor',required=True)
    parser.add_argument('--modelo',required=True)
    parser.add_argument('--camada',type=int,default=0)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--linux',type=int,default=4)
    parser.add_argument('--fracao',type=float,default=.5)
    parser.add_argument('--amostras',type=int,default=15)
    parser.add_argument('--modulo',default='haswell')
    parser.add_argument('--modulo-linux',default='haswell')
    parser.add_argument('--comparar-cliente',action='store_true')
    parser.add_argument('--estagios',action='store_true')
    parser.add_argument('--otimizar-lotes',type=int,choices=range(1,33),metavar='N',
                        help='calibrar e validar uma partição de 1 a 32 vetores na FFN local')
    parser.add_argument('--tolerancia',type=float,default=0.01,help='erro relativo máximo diante da execução individual')
    parser.add_argument('--lotes',action='store_true',help='reuso dos pesos em lotes de 1 a 16 vetores no PC local')
    parser.add_argument('--script')
    parser.add_argument('--remoto')
    mux=parser.add_mutually_exclusive_group(required=True)
    mux.add_argument('--local',action='store_true')
    mux.add_argument('--servir',action='store_true')
    mux.add_argument('--ssh')
    args=parser.parse_args()
    if args.ssh and (not args.script or not args.remoto):
        parser.error("informe --script e --remoto no host Linux")
    if not 0<args.fracao<1 or args.amostras<1 or not 1<=min(args.threads,args.linux)<=max(args.threads,args.linux)<=512:
        parser.error("fatia, amostras ou threads inválidas")
    if not re.fullmatch('[a-z0-9]+',args.modulo):
        parser.error("módulo inválido")
    if args.otimizar_lotes and (not args.local or args.estagios or args.lotes or
                               not math.isfinite(args.tolerancia) or args.tolerancia < 0):
        parser.error("use --otimizar-lotes com --local e tolerância não negativa")
    if args.lotes and (not args.local or args.estagios):
        parser.error("use --lotes com --local e sem --estagios")
    engine=Motor(args.motor,args.threads,args.modulo)
    if args.ssh:
        cliente(args,engine)
    else:
        lado_linux(args,engine)

