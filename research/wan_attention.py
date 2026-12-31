"""Bounded AniSora matrix experiment. This is not a denoising step.

Use real block-5 weights and seeded packed inputs. Benchmark just the chain
QKV -> dense attention -> O -> fused FFN. No RoPE, residual, cross attention,
time conditioning, projection biases, layer norms or VAE. The FFN retains
its intermediate bias and GELU. All controls use FP32 Q and FP16 K/V.
"""
import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import ctypes as c
from dataclasses import replace
import hashlib
from pathlib import Path
import random
from statistics import median
import struct
import tempfile
from time import perf_counter as clock
import time

if __package__:
    from . import wan_live as w, wan_cores as cores
else:
    import wan_live as w, wan_cores as cores

SPEC = w.ANI_LAYOUT
K,M = SPEC.width,SPEC.hidden
HEADS,D = 40,128
PART = 720
TOTAL = PART*3
X = PART*cores.STEP
Y = PART*K*4
KV = Y                   # two FP16 matrices
MODES = ('plain','join_qk','tuned_ffn','both')
ORDER = MODES + MODES[::-1] + MODES + MODES[::-1]
SIZES = (2*SPEC.weight_length(K,K),w.length(K,K,SPEC.down),SPEC.weight_length(K,K),
         *w.weight_sizes(SPEC),M*4)


def weights(path):
    with path.open('rb') as f:
        table = w.ranges_for_fastwan(f,SPEC,include_attention=True)
        index = {name:i for i,(name,*_) in table.items()}
        def read(name,kind):
            _,off,k,m = table[index['blocks.5.'+name+'.weight']]
            f.seek(off)
            return w.exact_read(f,w.length(k,m,kind))
        f.seek(table[index['blocks.5.ffn.0.weight']][1]-M*4)
        bias = w.exact_read(f,M*4)
        # Keep Q and K consecutively in their original Q4_K representation.
        # V uses Q6_K and must be projected separately.
        result = (read('self_attn.q',SPEC.up)+read('self_attn.k',SPEC.up),
                  read('self_attn.v',SPEC.down),read('self_attn.o',SPEC.up),
                  read('ffn.0',SPEC.up),read('ffn.2',SPEC.down),bias)
        if tuple(map(len,result)) != SIZES:
            raise ValueError('Unexpected block dimensions')
        return result


def activation(n, seed, count):
    rng = random.Random(seed)
    data = array.array('f',(rng.random()*2-1 for _ in range(K*count)))
    return n.pack(data.buffer_info()[0],K*count).raw


def combine_kv(parts):
    if len(parts)!=3 or any(len(p)!=KV for p in parts):
        raise ValueError('Expected three K/V contributions')
    return (b''.join(memoryview(p)[:KV//2] for p in parts),
            b''.join(memoryview(p)[KV//2:] for p in parts))


def schedule(a):
    return ('both',)*4 if a.attention_confirm else ORDER


def mode_flags(mode):
    if mode not in MODES:
        raise ValueError('Unknown matrix trial')
    return mode in ('join_qk','both'), mode in ('tuned_ffn','both')


class Block:
    def __init__(self, n, weights, stack, host=False):
        self.n = n
        self.qk,self.v,self.o,self.up,self.down,self.bias = weights
        self.vdev = copy.copy(n)
        self.vdev.layout = replace(SPEC,up=SPEC.down)
        dev = copy.copy(n)
        dev.enable_workspace()
        self.tuned = cores.queued_executor(dev,stack,'direct') if host else dev
        p,i = w.P,w.I
        self.tensor3 = w.api(n.base,'ggml_new_tensor_3d',p,p,i,w.N,w.N,w.N)
        self.permute = w.api(n.base,'ggml_permute',p,p,p,i,i,i,i)
        self.flash = w.api(n.base,'ggml_flash_attn_ext',p,p,p,p,p,p,
                           c.c_float,c.c_float,c.c_float)
        self.half = w.api(n.base,'ggml_fp32_to_fp16_row',None,p,p,w.N)

    def projections(self, x, join):
        count,rem = divmod(len(x),cores.STEP)
        if rem or count not in (PART,TOTAL):
            raise ValueError('Packed activation shape')
        size = count*K*4
        q = c.create_string_buffer(size)
        other = c.create_string_buffer(size)
        kv = c.create_string_buffer(size)
        if join:
            pair = c.create_string_buffer(2*size)
            self.n.project(self.qk,x,c.addressof(pair),K,2*K,count)
            for j in range(count):
                row=c.addressof(pair)+j*8*K
                c.memmove(c.addressof(q)+j*4*K,row,4*K)
                c.memmove(c.addressof(other)+j*4*K,row+4*K,4*K)
            del pair
        else:
            self.n.project(self.qk,x,c.addressof(q),K,K,count)
            self.n.project(cores.addr(self.qk)+len(self.qk)//2,x,c.addressof(other),K,K,count)
        self.half(c.addressof(other),c.addressof(kv),count*K)
        self.vdev.project(self.v,x,c.addressof(other),K,K,count)
        self.half(c.addressof(other),c.addressof(kv)+size//2,count*K)
        return q,kv.raw

    def attend(self,q,k,v):
        count,rem = divmod(len(q),K*4)
        if rem or count not in (PART,TOTAL) or len(k)!=TOTAL*K*2 or len(v)!=len(k):
            raise ValueError('Dense attention dimensions')
        n = self.n
        ctx = n.init(w.Context(256*1024,None,True))
        if not ctx:
            raise MemoryError('Attention metadata')
        def view(kind,rows,ptr):
            a = self.tensor3(ctx,kind,D,HEADS,rows)
            w.tensor(a).data = ptr
            return self.permute(ctx,a,0,2,1,3)
        try:
            t = self.flash(ctx,view(0,count,c.addressof(q)),view(1,TOTAL,cores.addr(k)),
                           view(1,TOTAL,cores.addr(v)),None,D**-.5,0.,0.)
            if w.tensor(t).kind!=0 or w.tensor(t).ne[:]!=[D,HEADS,count,1]:
                raise RuntimeError('Unexpected attention layout')
            result = c.create_string_buffer(len(q))
            w.tensor(t).data = c.addressof(result)
            g=n.graph(ctx,24,False)
            n.expand(g,t)
            if n.run(n.backend,g):
                raise RuntimeError('Attention error')
            return result
        finally:
            n.free(ctx)

    def finish(self,q,k,v,tuned):
        start=clock()
        a=self.attend(q,k,v)
        del k,v
        attention=clock()-start
        count=len(q)//(4*K)
        buf=c.create_string_buffer(len(q))
        packed=self.n.pack(c.addressof(a),count*K)
        del a
        self.n.project(self.o,c.addressof(packed),c.addressof(buf),K,K,count)
        packed=self.n.pack(c.addressof(buf),count*K)
        t=clock()
        dev=self.tuned if tuned else self.n
        dev.project(self.up,c.addressof(packed),c.addressof(buf),K,M,count,self.bias,self.down)
        return buf.raw,dict(attn=round(attention,4),o=round(t-start-attention,4),
                            ffn=round(clock()-t,4))


def reference(block, x, kv_reference=None):
    t=clock()
    q,kv=block.projections(x,False)
    qkv=clock()-t
    out,stages=block.finish(q,kv[:len(kv)//2],kv[len(kv)//2:],False)
    total=clock()-t
    if kv_reference is not None:
        kv_reference.extend([kv[:len(kv)//2],kv[len(kv)//2:]])
    w.log(solo=round(total,4),qkv=round(qkv,4),**stages)
    return out


def differences(data,ref):
    """Per-machine diagnostic on the host only. Never accept an approximate result."""
    if len(data)!=len(ref) or len(data)%4:
        raise ValueError('Bad output size')
    if data==ref:
        return dict(changed=0)
    error=energy=peak=changed=0
    for a,b in zip(memoryview(data).cast('f'),memoryview(ref).cast('f')):
        energy+=b*b
        if a!=b:
            changed+=1
            delta=abs(a-b)
            error+=delta*delta
            peak=max(peak,delta)
    return dict(changed=changed,max_abs=peak,relative_l2=(error/energy)**.5 if energy else None)


def digest(data):
    return hashlib.sha256(data).digest()


def send_parts(stream,seq,*parts):
    stream.seek(8)
    for part in parts:
        if stream.write(part)!=len(part):
            raise IOError('Short packet')
    stream.seek(0)
    if stream.write(struct.pack('<Q',seq))!=8:
        raise IOError('Short header')


def channel(a,stack):
    root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=a.exchange,prefix=a.job+'-')))
    pair = [stack.enter_context((root/key).open('x+b',buffering=0)) for key in ('inputs','outputs')]
    for item in pair:
        item.write(bytes(8))
    return pair


def helper(a,n,stack):
    """Third participant. It never reads a model file or receives credentials."""
    src,dst=channel(a,stack)
    data=[]
    for i,size in enumerate(SIZES,1):
        payload=w.receive(src,i,size,65 if i==1 else 15)
        data.append(payload)
        w.send(dst,i,digest(payload))
    block=Block(n,data,stack)
    for i,mode in enumerate(schedule(a)):
        join,tune=mode_flags(mode)
        seq=2*i+10
        x=w.receive(src,seq,X,70 if not i else 25)
        q,kv=block.projections(x,join)
        del x
        w.send(dst,seq,kv)
        others=w.receive(src,seq+1,2*KV,25)
        keys,values=combine_kv([memoryview(others)[:KV],memoryview(others)[KV:],kv])
        del others,kv
        result,_=block.finish(q,keys,values,tune)
        w.send(dst,seq+1,result)
        del q,keys,values,result
    w.receive(src,seq+2,1,15)
    w.log(helper_done=len(schedule(a)),positions=PART)
    time.sleep(.4)  # allow the peer to release its Windows file handles


def relay(a,n,stack):
    """i5 bridge. Calculate a third and overlap the other i5's work."""
    src,dst=w.connect(a.exchange,a.job,stack)
    third_in,third_out=w.connect(a.relay,a.job,stack)
    data=weights(a.models/SPEC.file)
    hashes=[]
    for i,part in enumerate(data,1):
        sig=digest(part)
        w.send(third_in,i,part)
        if w.receive(third_out,i,len(sig),20)!=sig:
            raise ValueError('Third worker received different weights')
        hashes.append(sig)
    block=Block(n,data,stack)
    w.send(dst,1,b''.join(hashes))
    pool=stack.enter_context(ThreadPoolExecutor(1))
    def exchange(seq,size,*parts):
        send_parts(third_in,seq,*parts)
        return w.receive(third_out,seq,size,25)
    for i,mode in enumerate(schedule(a)):
        join,tune=mode_flags(mode)
        seq=2*i+10
        x=w.receive(src,seq,2*X,70 if not i else 25)
        peer=pool.submit(exchange,seq,KV,memoryview(x)[X:])
        q,kv=block.projections(x[:X],join)
        del x
        other=peer.result()
        send_parts(dst,seq,kv,other)
        main=w.receive(src,seq+1,KV,25)
        peer=pool.submit(exchange,seq+1,Y,main,kv)
        keys,values=combine_kv([main,kv,other])
        del main,kv,other
        result,stats=block.finish(q,keys,values,tune)
        del q,keys,values
        send_parts(dst,seq+1,result,peer.result())
        del result,peer
        if i==0 or i+1==len(schedule(a)):
            w.log(worker_step=i+1,positions=[PART,PART],**stats)
    w.send(third_in,seq+2,b'1')
    w.receive(src,seq+2,1,15)
    w.log(relayed=len(schedule(a)),positions=PART)


def host(a,n,stack):
    src,dst=channel(a,stack)
    data=weights(a.models/SPEC.file)
    block=Block(n,data,stack,True)
    expected=b''.join(map(digest,data))
    if w.receive(dst,1,len(expected),55)!=expected:
        raise ValueError('Peer received different weights')
    x=activation(n,a.seed,TOTAL)
    kv_reference=[]
    ref=reference(block,x,kv_reference)
    if ref==bytes(len(ref)) or (not a.attention_confirm and reference(block,x)!=ref):
        raise ArithmeticError('Unstable or empty native control')
    w.log(activations='synthetic',seed=a.seed,positions=[PART]*3,heads=HEADS,
          wire_per_step=3*X+6*KV+3*Y,weight_bytes=sum(SIZES))
    pool=stack.enter_context(ThreadPoolExecutor(1))
    failed=[]
    order=schedule(a)
    results={mode:[] for mode in order}
    def exchange(seq,size,payload):
        w.send(src,seq,payload)
        return w.receive(dst,seq,size,25)
    for i,mode in enumerate(order):
        join,tune=mode_flags(mode)
        seq=2*i+10
        t=clock()
        pending=pool.submit(exchange,seq,2*KV,x[X:])
        q,kv=block.projections(x[:X],join)
        qkv=clock()-t
        peer=pending.result()
        pending=pool.submit(exchange,seq+1,2*Y,kv)
        k,v=combine_kv([kv,memoryview(peer)[:KV],memoryview(peer)[KV:]])
        local,stats=block.finish(q,k,v,tune)
        result=local+pending.result()
        elapsed=clock()-t
        same=result==ref
        if not same and not failed:
            half=KV//2
            equal_kv=[[z[j*half:(j+1)*half]==control[j*half:(j+1)*half]
                       for j in range(3)] for z,control in zip((k,v),kv_reference)]
            w.log(k_matches=equal_kv[0],v_matches=equal_kv[1],differences=[
                differences(result[j*Y:(j+1)*Y],ref[j*Y:(j+1)*Y]) for j in range(3)])
        if not same:
            failed.append(i+1)
        if same and i>=len(results):
            results[mode].append(elapsed)
        w.log(trial=i+1,mode=mode,seconds=round(elapsed,4),exact=same,qkv=round(qkv,4),**stats)
    w.send(src,seq+2,b'1')
    time.sleep(.4)
    if failed:
        raise ArithmeticError(f'Non-identical split output, rejected passes {failed}')
    w.log(medians={m:round(median(series),4) for m,series in results.items()},complete=len(order))


def run(a,n):
    with ExitStack() as stack:
        {'host':host,'worker':relay,'helper':helper}[a.mode](a,n,stack)
