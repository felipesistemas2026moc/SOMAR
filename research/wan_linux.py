"""Linux attention participant, plus a transport-only client for the existing lab.

The client streams fixed-size messages between the two private Windows
channels and an already trusted SSH destination. It never loads a backend,
unpacks a tensor, runs a projection, or stores model weights on disk.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
import time

if __package__:
    from . import wan_attention as lab, wan_live as w, wan_video
else:
    import wan_attention as lab, wan_live as w, wan_video


def read_exact(stream, size):
    result = bytearray(size)
    view = memoryview(result)
    while view:
        got = stream.readinto(view)
        if not got:
            raise EOFError('Participant disconnected')
        view = view[got:]
    return bytes(result)


def write_all(stream, *parts):
    for part in parts:
        view = memoryview(part)
        while view:
            sent = stream.write(view)
            if not sent:
                raise EOFError('Broken channel')
            view = view[sent:]
    stream.flush()


def check_health(stop, sensor, reserve):
    def watch():
        while not stop.wait(.3):
            try:
                if wan_video.free_mib() < reserve:
                    raise MemoryError('RAM reserve')
                if sensor and int(sensor.read_text()) >= 82000:
                    raise RuntimeError('Temperature guard')
            except Exception as exc:
                print(f'Trial stopped: {exc}',file=sys.stderr,flush=True)
                os._exit(2)
    threading.Thread(target=watch,daemon=True).start()


def linux_worker(a, stack):
    sensor=next((p.parent/'temp1_input' for p in Path('/sys/class/hwmon').glob('*/name')
                 if p.read_text().strip()=='k10temp'),None)
    if sensor is None or int(sensor.read_text())>=78000 or wan_video.free_mib()<3500:
        raise RuntimeError('Linux CPU not ready')
    stop=threading.Event()
    stack.callback(stop.set)
    check_health(stop,sensor,2800)
    incoming,outgoing=sys.stdin.buffer,sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        root=Path(__file__).resolve().parent
        for name,sha in [('libggml-base.so.1','c83f272defe5bfbb7514b201c666f0b319f27fdb8d385578d5b16dc710aef549'),
                         ('libggml-cpu-haswell.so','f1c1e9e2919c97d1f131502265999cc489556aa79e8e7ce7ef7efa2564c6c215')]:
            if lab.digest((root/name).read_bytes()).hex()!=sha:
                raise ValueError('Use the pinned sd.cpp 75c49f8 Linux libraries')
        n=w.Native(root,8,worker_only=True,layout=w.ANI_LAYOUT)
        w.log(linux_ready=True,positions=lab.PART,threads=8,temp_mC=int(sensor.read_text()))
        write_all(outgoing,b'READY')
        chunks=[]
        for size in lab.SIZES:
            part=read_exact(incoming,size)
            chunks.append(part)
            write_all(outgoing,lab.digest(part))
        block=lab.Block(n,chunks,stack)
        for index,mode in enumerate(lab.schedule(a),1):
            join,tune=lab.mode_flags(mode)
            x=read_exact(incoming,lab.X)
            start=time.perf_counter()
            q,kv=block.projections(x,join)
            qkv=time.perf_counter()-start
            write_all(outgoing,kv)
            left=read_exact(incoming,lab.KV)
            right=read_exact(incoming,lab.KV)
            y,stats=block.finish(q,*lab.combine_kv([left,kv,right]),tune)
            w.log(linux_pass=index,mode=mode,positions=lab.PART,qkv=round(qkv,4),
                  temp_mC=int(sensor.read_text()),**stats)
            write_all(outgoing,y)
            del q,kv,left,right,y,x


def stream_weights(model,third_in,third_out,proc):
    """Bound peak memory on the client. Only the remote machines hash weights."""
    signatures=[]
    with model.open('rb',buffering=131072) as f:
        table=w.ranges_for_fastwan(f,lab.SPEC,include_attention=True)
        offsets={name:off for name,off,*_ in table.values()}
        def weight(item):
            return offsets['blocks.5.'+item+'.weight']
        parts=[(weight('self_attn.q'),weight('self_attn.k')),
               (weight('self_attn.v'),),(weight('self_attn.o'),),
               (weight('ffn.0'),),(weight('ffn.2'),),(weight('ffn.0')-4*lab.M,)]
        for i,(offsets_for_part,size) in enumerate(zip(parts,lab.SIZES),1):
            third_in.seek(8)
            for offset in offsets_for_part:
                f.seek(offset)
                remaining=size//len(offsets_for_part)
                while remaining:
                    chunk=w.exact_read(f,min(remaining,1024*1024))
                    write_all(proc.stdin,chunk)
                    if third_in.write(chunk)!=len(chunk):
                        raise IOError('Weight transfer failed')
                    remaining-=len(chunk)
            third_in.seek(0)
            if third_in.write(struct.pack('<Q',i))!=8:
                raise IOError('Weight header failed')
            sig=read_exact(proc.stdout,32)
            if sig!=w.receive(third_out,i,32,15):
                raise ValueError('Weight verification failed')
            signatures.append(sig)
    return b''.join(signatures)


def bridge(a,stack):
    if not re.fullmatch(r'/tmp/somar-ani-linux-[a-zA-Z0-9]{8}',a.stage or ''):
        raise ValueError('Unexpected Linux job directory')
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*',a.target or ''):
        raise ValueError('Expected a trusted SSH profile')
    if not re.fullmatch('[a-f0-9]{32}',a.job or ''):
        raise ValueError('Expected single job identifier')
    if wan_video.free_mib()<1550:
        raise MemoryError('Client not ready')
    stop=threading.Event()
    stack.callback(stop.set)
    check_health(stop,None,1300)
    src,dst=w.connect(a.exchange,a.job,stack)
    ad_in,ad_out=w.connect(a.relay,a.job,stack)
    cmd=(f'cd {a.stage} && ulimit -c 0 && export LD_LIBRARY_PATH="$PWD:$HOME/TrioIA/TrioIA-Linux/motor" '
         'OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=8 && exec timeout -k 3 190 nice -n 8 '
         'python3 -B -u wan_linux.py linux'+(' --attention-confirm' if a.attention_confirm else ''))
    proc=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                           '-o','ConnectTimeout=8','-o','ForwardAgent=no',a.target,cmd],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
    def close():
        proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
    stack.callback(close)
    if read_exact(proc.stdout,5)!=b'READY':
        raise RuntimeError('No Linux worker')
    sig=stream_weights(a.models/lab.SPEC.file,ad_in,ad_out,proc)
    w.send(dst,1,sig)
    pool=stack.enter_context(ThreadPoolExecutor(1))
    def exchange(seq,size,*data):
        lab.send_parts(ad_in,seq,*data)
        return w.receive(ad_out,seq,size,24)
    for i,mode in enumerate(lab.schedule(a)):
        seq=2*i+10
        x=w.receive(src,seq,2*lab.X,65 if i==0 else 25)
        ad=pool.submit(exchange,seq,lab.KV,memoryview(x)[lab.X:])
        write_all(proc.stdin,memoryview(x)[:lab.X])
        kv=read_exact(proc.stdout,lab.KV)
        third=ad.result()
        del x
        lab.send_parts(dst,seq,kv,third)
        first=w.receive(src,seq+1,lab.KV,25)
        ad=pool.submit(exchange,seq+1,lab.Y,first,kv)
        write_all(proc.stdin,first,third)
        del first,kv,third
        result=read_exact(proc.stdout,lab.Y)
        lab.send_parts(dst,seq+1,result,ad.result())
        del result,ad
    # Release SMB handles as soon as the receiving side may delete its files.
    ad_out.close()
    w.send(ad_in,seq+2,b'1')
    ad_in.close()
    w.receive(src,seq+2,1,20)
    src.close()
    dst.close()
    if proc.wait(timeout=10):
        raise RuntimeError('Linux worker failed')
    w.log(bridge_positions=0,forwarded=len(lab.schedule(a)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=['linux','bridge'])
    p.add_argument('--attention-confirm',action='store_true')
    p.add_argument('--models',type=Path)
    p.add_argument('--relay',type=Path)
    p.add_argument('--exchange',type=Path)
    p.add_argument('--stage')
    p.add_argument('--job')
    p.add_argument('--target')
    args=p.parse_args()
    with ExitStack() as resources:
        (linux_worker if args.role=='linux' else bridge)(args,resources)
