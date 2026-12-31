"""Bounded, ordered overlap for one contiguous FFN position shard.

Input and output are binary file objects owned by the caller. A single
compute lane owns GGML. The I/O lanes can only touch disjoint positions.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import struct
from time import perf_counter


def transfer(stream, data, read):
    while data:
        count = stream.readinto(data) if read else stream.write(data)
        if count is None or not 0 < count <= len(data):
            raise OSError('Incomplete FFN payload')
        data = data[count:]


def project_stream(src, dst, packed, out, rows, step, project, *, overlap):
    """Fill caller-owned buffers. project(first_row, row_count) must complete synchronously."""
    x, y = memoryview(packed).cast('B'), memoryview(out).cast('B')
    if (min(rows,step) < 1 or not x or not y or len(x)%rows or len(y)%rows
            or x.readonly or y.readonly or x.obj is y.obj):
        raise ValueError('Expected disjoint writable whole-row buffers')
    iwidth, owidth = len(x)//rows, len(y)//rows
    if not overlap:
        transfer(src,x,True)
        for i in range(0,rows,step):
            project(i,min(step,rows-i))
        transfer(dst,y,False)
        return
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        incoming = reader.submit(transfer,src,x[:step*iwidth],True)
        outgoing = None
        for i in range(0,rows,step):
            end = min(rows,i+step)
            incoming.result()
            if end < rows:
                incoming = reader.submit(transfer,src,x[end*iwidth:(end+step)*iwidth],True)
            project(i,end-i)
            if outgoing is not None:
                outgoing.result()
            outgoing = writer.submit(transfer,dst,y[i*owidth:end*owidth],False)
        outgoing.result()


def reply(src, dst, seq, native, up, down, bias, count, width, hidden, row_bytes, step):
    """Stream FFN output into the existing protocol. Publish the sequence last."""
    x = c.create_string_buffer(row_bytes*count)
    y = c.create_string_buffer(width*4*count)
    compute = 0.

    def project(i, rows):
        nonlocal compute
        start = perf_counter()
        native.project(up,c.addressof(x)+row_bytes*i,c.addressof(y)+4*width*i,
                       width,hidden,rows,bias,down)
        compute += perf_counter()-start

    dst.seek(16)
    project_stream(src,dst,x,y,count,step,project,overlap=True)
    dst.seek(8)
    transfer(dst,memoryview(struct.pack('<d',compute)),False)
    dst.seek(0)
    if dst.write(struct.pack('<Q',seq)) != 8:
        raise OSError('Failed to commit FFN output')
    return compute
