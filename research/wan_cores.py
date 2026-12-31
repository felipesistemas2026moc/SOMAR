"""Re-run a captured Wan FFN or test workspace reuse on seeded activations.

The replay uses the intact payloads after the single-job shutdown header.
Reject a changed native control. Measure discrepancies for experimental modes.
Only the coordinator reads the capture. No weights are embedded in this file.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import array
import copy
import ctypes as c
import hashlib
import itertools
import math
from pathlib import Path
import random
import statistics
import struct
import tempfile
import threading
import time

if __package__:
    from . import wan_live as wan
else:
    import wan_live as wan

SPEC = wan.ANI_LAYOUT
K, M = SPEC.width, SPEC.hidden
STEP = wan.length(K, 1, SPEC.activation)
MODES = ('native', 'physical', 'queued250', 'threads250', 'grouped250')
PAIRED = ('native', 'pair_direct', 'pair_buffer', 'pair_parked', 'pair_tiled')
WORKSPACE_MODES = ('native', 'workspace', 'host_pairs', 'host_pairs_workspace')


def pair_plan(positions, masks, tiled=False):
    """Each pair owns adjacent output ranges. SMT siblings get separate pins."""
    cores = len(masks)
    if not cores or positions <= 0 or positions % (2 * cores):
        raise ValueError('Two equal nonempty jobs required per core')
    count = positions // (2*cores)
    jobs = []
    used = 0
    for i,mask in enumerate(masks):
        if mask <= 0 or mask.bit_count() > 2 or used & mask:
            raise ValueError('Unexpected CPU mask')
        used |= mask
        first = mask & -mask
        pins = (first, mask ^ first or first)
        # At most 160 KiB of *output* per lane for one tiled turn.
        size = min(8,count) if tiled else count
        turns = []
        base = 2*i*count
        for offset in range(0, count, size):
            n = min(size, count-offset)
            turns.append((base+2*offset, n))
        jobs.append((pins,turns))
    return jobs


class PairQueue:
    """Per-core queue and two blocking consumers. Never spin on a sibling."""
    def __init__(self, plan, mode, width):
        self.pins, self.turns = plan
        self.mode = mode
        self.width = width
        self.join = threading.Barrier(2,timeout=35)
        self.scratch = None
        if mode != 'pair_direct':
            self.scratch = c.create_string_buffer(2*max(n for _,n in self.turns)*width+63)

    def consume(self, lane, project, out):
        try:
            for lo,n in self.turns:
                final = out + lo*self.width
                tmp = ((c.addressof(self.scratch)+63) & ~63) if self.scratch is not None else final
                if self.mode == 'pair_parked':
                    # Lane 1 sleeps at the join until lane 0 finishes both jobs.
                    if lane == 0:
                        project(lo,n,tmp)
                        project(lo+n,n,tmp+n*self.width)
                else:
                    project(lo+lane*n,n,tmp+lane*n*self.width)
                self.join.wait()
                if self.scratch is not None and lane == 1:
                    c.memmove(final,tmp,2*n*self.width)
                if len(self.turns)>1:
                    self.join.wait()  # the next turn reuses both halves
        except BaseException:
            self.join.abort()
            raise


def distribute(positions, cores, jobs):
    """Exactly equal positions per physical core, with at most one extra job."""
    if not 0 < cores <= jobs <= positions or positions % cores:
        raise ValueError('Unequal or empty core slices')
    stride = positions // cores
    groups = []
    for i in range(cores):
        n = jobs // cores + int(i < jobs % cores)
        groups.append([(i*stride + j*stride//n, i*stride + (j+1)*stride//n)
                       for j in range(n)])
    return groups


def group_work(parts, block=16):
    """Join adjacent jobs without merging the ranges owned by different cores."""
    begin = end = parts[0][0]
    result = []
    for lo,hi in parts:
        if lo != end or hi <= lo:
            raise ValueError('Discontinuous work')
        end = hi
        if end-begin >= block:
            result.append((begin,end))
            begin=end
    if begin < end:
        if result:
            result[-1] = result[-1][0],end
        else:
            result.append((begin,end))
    return result


def physical_masks():
    if c.sizeof(c.c_void_p) != 8:
        raise RuntimeError('Windows x64 required')
    fn = c.WinDLL('kernel32', use_last_error=True).GetLogicalProcessorInformationEx
    size = c.c_ulong(0)
    fn(0,None,c.byref(size))
    data = c.create_string_buffer(size.value)
    if not fn(0,data,c.byref(size)):
        raise c.WinError(c.get_last_error())
    masks = []
    pos = 0
    while pos < size.value:
        rel, length = struct.unpack_from('<II', data, pos)
        if rel or length < 48 or pos + length > size.value:
            raise RuntimeError('Unknown topology record')
        count, mask, group = struct.unpack_from('<HQH', data, pos+30)
        if count != 1 or group != 0 or not mask or any(mask & old for old in masks):
            raise RuntimeError('Only one CPU group is supported')
        masks.append(mask)
        pos += length
    return masks


def addr(x):
    if isinstance(x,bytes):
        return c.cast(c.c_char_p(x), c.c_void_p).value
    return x


class Executor:
    def __init__(self, n, stack, order):
        self.order = iter(order)
        self.pairs = {}
        self.layout = SPEC
        self.n = n
        self.masks = physical_masks()
        if len(self.masks) not in (4,6):
            raise RuntimeError('Unexpected CPU')
        self.pools = {}
        self.stack = stack
        self.counter = 0
        self.affinity = wan.api(c.WinDLL('kernel32',use_last_error=True),
                                'SetThreadAffinityMask',c.c_size_t,wan.P,c.c_size_t)
        self.new = wan.api(n.cpu,'ggml_backend_cpu_init',wan.P)
        self.single = wan.api(n.cpu,'ggml_backend_cpu_set_n_threads',None,wan.P,wan.I)
        self.free = wan.api(n.base,'ggml_backend_free',None,wan.P)
        self.backends = []
        stack.callback(self.close)

    def close(self):
        for dev in self.backends:
            self.free(dev.backend)

    def project(self, w, x, out, k, m, total, bias, down):
        if (k,m) != (K,M) or not down or not 250 <= total <= 4096:
            raise ValueError('Expected one fused FFN')
        mode = next(self.order)
        self.counter += 1
        if mode == 'native':
            self.n.project(w,x,out,k,m,total,bias,down)
            return
        # A host also runs an outer graph. Keep its extension from recursively
        # intercepting the inner matmuls submitted by any of the lane backends.
        previous = self.n.inside
        self.n.inside = True
        try:
            self._dispatch(mode,w,x,out,k,m,total,bias,down)
        finally:
            self.n.inside = previous

    def _dispatch(self,mode,w,x,out,k,m,total,bias,down):
        cores = len(self.masks)
        if mode in PAIRED:
            key = (mode,total)
            if key not in self.pairs:
                plans = pair_plan(total,self.masks,mode=='pair_tiled')
                self.pairs[key] = [PairQueue(p,mode,K*4) for p in plans]
            pairs = self.pairs[key]
            workers = 2*cores
        else:
            groups = distribute(total,cores,cores if mode=='physical' else 250)
            if mode=='grouped250':
                groups=[group_work(g) for g in groups]
            work = [(core,[part]) for core,g in enumerate(groups) for part in g] if (
                    mode=='threads250') else list(enumerate(groups))
            workers = len(work)
        if workers not in self.pools:
            self.pools[workers] = self.stack.enter_context(ThreadPoolExecutor(workers))
        while len(self.backends)<workers:
            dev = copy.copy(self.n)
            if dev.workspace is not None:
                dev.workspace = wan.FFNWorkspace()
            dev.backend = self.new()
            if not dev.backend:
                raise MemoryError('One-thread GGML backend')
            self.single(dev.backend,1)
            self.backends.append(dev)
        barrier = threading.Barrier(workers, timeout=35)
        def task(i):
            if mode in PAIRED:
                pair, lane = pairs[i//2], i%2
                pin = pair.pins[lane]
            else:
                core, parts = work[i]
                pin = self.masks[core]
            old = self.affinity(-2,pin)
            if not old:
                barrier.abort()
                raise c.WinError(c.get_last_error())
            try:
                barrier.wait()
                def project(lo,count,dst):
                    self.backends[i].project(w,addr(x)+lo*STEP,dst,k,m,count,bias,down)
                if mode in PAIRED:
                    pair.consume(lane,project,out)
                else:
                    for lo,hi in parts:
                        project(lo,hi-lo,out+lo*K*4)
            finally:
                self.affinity(-2,old)
        futures = []
        try:
            for i in range(workers):
                futures.append(self.pools[workers].submit(task,i))
        except BaseException:
            barrier.abort()
            wait(futures)
            raise
        # All native calls must have returned before the caller frees x or out,
        # even when the first future fails.
        wait(futures)
        for future in futures:
            future.result()


def queued_executor(n, stack, strategy):
    mode = 'pair_' + strategy
    if mode not in ('pair_direct','pair_buffer','pair_parked'):
        raise ValueError('Use a validated two-lane queue')
    executor = Executor(n,stack,itertools.repeat(mode))
    wan.log(pair_queue=strategy,pair_workers=2*len(executor.masks),masks=executor.masks)
    return executor


class WorkspaceTrial:
    """Alternate buffer policy independently of per-core pinning on the host."""
    def __init__(self, n, stack, order, host):
        self.layout = SPEC
        self.order = iter(order)
        self.masks = physical_masks()
        self.native = n
        self.reuse = copy.copy(n)
        self.reuse.enable_workspace()
        self.pinned = {}
        if host:
            self.pinned = {False: queued_executor(self.native, stack, 'direct'),
                           True: queued_executor(self.reuse, stack, 'direct')}

    def project(self, w, x, out, k, m, total, bias, down):
        mode = next(self.order)
        if mode not in WORKSPACE_MODES or total != 720:
            raise ValueError('Unexpected workspace trial partition')
        reuse = mode.endswith('workspace')
        device = self.reuse if reuse else self.native
        if self.pinned and mode.startswith('host_pairs'):
            device = self.pinned[reuse]
        device.project(w,x,out,k,m,total,bias,down)


def workspace_inputs(model, n, seed):
    """Block 5 weights from the pinned model. Reference uses all 2160 columns."""
    up,down,total = 1136,1138,2160
    with model.open('rb') as f:
        table=wan.ranges_for_fastwan(f,SPEC)
        if (table[up][0],table[down][0]) != ('blocks.5.ffn.0.weight','blocks.5.ffn.2.weight'):
            raise ValueError('Unexpected AniSora weights')
        f.seek(table[up][1]-M*4)
        bias=wan.exact_read(f,M*4)
        w,d=(wan.read_matrix(f,table[i],SPEC) for i in (up,down))
    rand=random.Random(seed)
    a=array.array('f',(2*rand.random()-1 for _ in range(total*K)))
    packed=n.pack(a.buffer_info()[0],total*K)
    del a
    ref=c.create_string_buffer(total*K*4)
    begin=time.perf_counter()
    n.project(w,c.addressof(packed),c.addressof(ref),K,M,total,bias,d,reference=True)
    wan.log(activations='synthetic',seed=seed,native_full_s=round(time.perf_counter()-begin,4))
    return up,down,w,d,bias,packed.raw,ref.raw


def replay(model, directory):
    with (directory/'inputs').open('rb') as f:
        f.seek(84)
        bias=wan.exact_read(f,M*4)
        payload=f.read()
    with (directory/'outputs').open('rb') as f:
        f.seek(16)
        expected=f.read()
    total,rem=divmod(len(payload),STEP)
    if rem or total != 1440 or len(expected) != total*K*4:
        raise ValueError('Expected intact 1440-position payloads')
    with model.open('rb') as f:
        table=wan.ranges_for_fastwan(f,SPEC)
        matches=[]
        for i,(name,off,_,_) in table.items():
            if name.endswith('ffn.0.weight'):
                f.seek(off-len(bias))
                if f.read(len(bias))==bias:
                    matches.append(i)
        if len(matches)!=1:
            raise ValueError('Unidentified bias')
        up=matches[0]
        down=next(i for i,(name,*_) in table.items()
                  if name==table[up][0].replace('ffn.0.','ffn.2.'))
        w,d=(wan.read_matrix(f,table[i],SPEC) for i in (up,down))
    return up,down,w,d,bias,payload,expected


def run(a,n,projector=None):
    with ExitStack() as stack:
        modes = PAIRED if a.pair_trial else MODES
        if a.pair_queue:
            modes = ('pair_'+a.pair_queue,)
        order = (modes + modes[::-1])*2
        if a.scratch_trial:
            modes = WORKSPACE_MODES
            # Warm each once. Reverse every consecutive pair of measured rounds.
            order = modes + (modes[::-1]+modes)*3
            executor = WorkspaceTrial(n,stack,order,a.mode=='host')
        else:
            executor = projector if projector is not None else Executor(n,stack,order)
        if a.pair_trial:
            wan.log(pair_workers=2*len(executor.masks), masks=executor.masks)
        if a.mode=='helper':
            wan.helper(a,executor)
            return
        if a.mode=='worker':
            wan.log(cores=len(executor.masks),masks=executor.masks)
            wan.peer_worker(a,executor)
            return
        tmp=stack.enter_context(tempfile.TemporaryDirectory(dir=a.exchange,prefix=a.job+'-'))
        src,dst=[stack.enter_context((Path(tmp)/name).open('x+b',buffering=0))
                 for name in ('inputs','outputs')]
        src.write(bytes(8))
        dst.write(bytes(8))
        if a.scratch_trial:
            up,down,w,d,bias,x,expected=workspace_inputs(a.models/SPEC.file,n,a.seed)
        else:
            up,down,w,d,bias,x,expected=replay(a.models/SPEC.file,a.replay_dir)
        share=wan.equal_third(len(x)//STEP)
        out=c.create_string_buffer(K*share*4)
        header=struct.pack('<iii32s32s',up,down,2*share,hashlib.sha256(w).digest(),
                           hashlib.sha256(d).digest())
        request=header+bias+x[share*STEP:]
        wan.log(cores=len(executor.masks),masks=executor.masks,positions=[share]*3,
                layer_tensor=up,ready=True)
        wan.receive(dst,999999,1,100)
        results={mode:[] for mode in modes}
        hashes={}
        mismatches=set()
        pool=stack.enter_context(ThreadPoolExecutor(1))
        def exchange(seq):
            wan.send(src,seq,request)
            return wan.receive(dst,seq,8+2*len(out),90)
        try:
            for seq,mode in enumerate(order,1):
                c.memset(c.addressof(out),255,len(out))
                start=time.perf_counter()
                future=pool.submit(exchange,seq)
                executor.project(w,x,c.addressof(out),K,M,share,bias,d)
                local=time.perf_counter()-start
                reply=future.result()
                result=out.raw+reply[8:]
                elapsed=time.perf_counter()-start
                digest=hashlib.sha256(result).digest()
                if result!=expected:
                    mismatches.add(mode)
                    if hashes.get(mode)!=digest:
                        v=memoryview(result).cast('f')
                        ref=memoryview(expected).cast('f')
                        errors=[abs(x-y) for x,y in zip(v,ref) if x!=y]
                        if not all(map(math.isfinite,errors)):
                            raise ArithmeticError('Non-finite output')
                        wan.log(mode=mode,different=len(errors),elements=len(v),max_abs=max(errors),
                                rms=(sum(x*x for x in errors)/len(v))**.5)
                    if mode=='native' or a.pair_queue or a.scratch_trial:
                        raise ArithmeticError('Unexpected native capture mismatch')
                hashes[mode]=digest
                if seq>len(modes):
                    results[mode].append(elapsed)
                wan.log(mode=mode,seq=seq,exact=result==expected,host=round(local,4),
                        peers=round(struct.unpack_from('<d',reply)[0],4),seconds=round(elapsed,4))
        finally:
            wan.send(src,seq+1,struct.pack('<iii32s32s',-1,-1,0,bytes(32),bytes(32)))
            wan.receive(dst,seq+1,1,15)
            time.sleep(.5)
        wan.log(medians={m:round(statistics.median(v),4) for m,v in results.items()},
                inexact=sorted(mismatches))
