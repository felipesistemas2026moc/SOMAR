"""SOMAR 0.9 CPU projection planner. No prompt or host names are stored."""
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import time

from laboratorio_ffn import P, I, N, S, Context, api, gerar, rel

VERSION = '0.9-b13801-p2'


def widths(limit):
    return sorted({k for k in (1, 2, 4, 8, 16, 32, limit) if k <= limit}, reverse=True)


def batches(count, limit):
    result = []
    for width in widths(limit):
        repeats, count = divmod(count, width)
        result.extend([width]*repeats)
    return result


def signature(*parts):
    data = json.dumps((VERSION, parts), ensure_ascii=True, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def cpu_id():
    if os.name == 'nt':
        return platform.processor()
    try:
        return next(s for s in Path('/proc/cpuinfo').read_text().splitlines()
                    if s.startswith('model name'))
    except (OSError, StopIteration):
        return platform.machine()


class History:
    """Local, versioned, numeric decisions only. Failed trials expire for retesting."""
    def __init__(self, enabled=True):
        self.db = None
        if not enabled or os.getenv('SOMAR_HISTORY') == '0':
            return
        try:
            root = Path(os.getenv('SOMAR_HOME') or Path.home()/'.somar')
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.db = sqlite3.connect(root/'engine.sqlite3', timeout=3)
            self.db.execute('CREATE TABLE IF NOT EXISTS record (key TEXT PRIMARY KEY, value TEXT, stamp REAL)')
        except (OSError, sqlite3.Error):
            self.close()

    def read(self, key, days=14):
        if self.db is not None:
            try:
                r = self.db.execute('SELECT value FROM record WHERE key=? AND stamp>?',
                                    (key, time.time()-86400*days)).fetchone()
                return json.loads(r[0]) if r else None
            except (sqlite3.Error, ValueError):
                self.close()

    def save(self, key, value):
        if self.db is not None:
            try:
                with self.db:
                    self.db.execute('DELETE FROM record WHERE stamp<?', (time.time()-86400*30,))
                    self.db.execute('INSERT OR REPLACE INTO record VALUES (?,?,?)',
                                    (key, json.dumps(value, allow_nan=False), time.time()))
            except sqlite3.Error:
                self.close()

    def close(self):
        if self.db is not None:
            self.db.close()
        self.db = None


def groups(n, k):
    return [k]*(n//k) + ([n % k] if n % k else [])


def choose(costs):
    """Require a 5% median advantage and a majority of paired wins."""
    ref = next(iter(costs))
    a = costs[ref]
    candidates = [ref]
    for k, b in costs.items():
        if (len(a) == len(b) and statistics.median(b) < .95*statistics.median(a)
                and sum(y < x for x, y in zip(a, b)) > len(a)//2):
            candidates.append(k)
    return min(candidates, key=lambda k: statistics.median(costs[k]))


def calibrate(m, w, cols, rows, nt, repeats):
    # Benchmark the real loaded weights using scratch graphs independent of KV.
    # Keep graph construction, validation and Python copies out of timed regions.
    b = m.b
    ctx = api(b, 'ggml_init', P, Context)(Context((12 << 20)+16*nt*(rows+cols), None, False))
    if not ctx:
        raise MemoryError('falha na calibração da projeção')
    try:
        tensor = api(b,'ggml_new_tensor_2d',P,P,I,N,N)
        mul = api(b,'ggml_mul_mat',P,P,P,P)
        sample = gerar(cols*nt)
        graphs = {}
        run = api(b,'ggml_backend_graph_compute',I,P,P)
        options = [nt,4,6] if nt==8 else [nt,4]
        def op(pos, size):
            if (pos,size) not in graphs:
                x = tensor(ctx,0,cols,size)
                c.memmove(m.ptr(x),sample[pos*cols*4:(pos+size)*cols*4],size*cols*4)
                y = mul(ctx,w,x)
                graph = api(b,'ggml_new_graph_custom',P,P,S,c.c_bool)(ctx,32,False)
                api(b,'ggml_build_forward_expand',None,P,P)(graph,y)
                graphs[pos,size] = (graph,m.ptr(y),rows*size*4)
            return graphs[pos,size]
        jobs = {k:[op(i,min(k,nt-i)) for i in range(0,nt,k)] for k in options}
        def execute(k):
            start = time.perf_counter_ns()
            for g,_,_ in jobs[k]:
                if run(m.device,g):
                    raise ArithmeticError('erro ao medir a projeção')
            return (time.perf_counter_ns()-start)/1e6
        def value(k):
            return b''.join(c.string_at(ptr,n) for _,ptr,n in jobs[k])
        execute(nt)
        ref = value(nt)
        costs = {nt:[]}
        for k in options[1:]:
            execute(k)
            error = rel(value(k),ref)
            if math.isfinite(error) and error <= .001:
                costs[k]=[]
        for i in range(repeats):
            for k in list(costs)[::1 if i%2==0 else -1]:
                costs[k].append(execute(k))
        return [choose(costs), {str(k):round(statistics.median(v),5) for k,v in costs.items()}]
    finally:
        api(b,'ggml_free',None,P)(ctx)


class Planner:
    def __init__(self, motor, dim, cfg, module, history):
        self.cfg, self.history, self.m, self.dim = cfg, history, motor, dim
        self.scope = signature(cpu_id(),platform.system(),module,dim.sha,cfg['threads'],cfg['cpus'],
                               os.getenv('GGML_CPU_TILED_MM'),os.getenv('GGML_CPU_TILED_MM_FORCE'))
        self.records, self.counts = {}, {}
        self.reused = 0

    def plan(self, layer, name, w, n):
        override = self.cfg.get('camadas',{}).get(str(layer),{}).get(name)
        if override is not None and n==self.cfg['bloco']:
            return override
        if n<8 or self.cfg['grupos']!='projecoes':
            return [n]
        cols, rows = self.dim.largura, self.dim.ffn
        if name=='down':
            rows, cols = cols, rows
        kind = self.m.kinds[w]  # actual type recorded while reading the GGUF directory
        if not 0 <= kind < 64:
            raise ValueError('tipo de peso incompatível')
        individual = self.cfg.get('por_camada',False)
        key = signature(self.scope, layer if individual else None, name, kind, cols, rows, n, self.cfg['amostras'])
        if key not in self.records:
            record = self.history.read(key)
            if (isinstance(record,list) and len(record)==2 and type(record[0]) is int
                    and record[0] in (n,4,6) and isinstance(record[1],dict)):
                self.reused += 1
            else:
                record = calibrate(self.m,w,cols,rows,n,max(3,self.cfg['amostras']))
                self.history.save(key,record)
            self.records[key] = record
        step = self.records[key][0]
        tag = (f'L{layer}/' if individual else '') + f'{name}/qtype{kind}/{n}/{step}'
        self.counts[tag] = self.counts.get(tag,0)+1
        return groups(n,step)
