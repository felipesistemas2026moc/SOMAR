"""Mixed-precision OpenCL FFN replay for wan_delta. No renderer modifications."""
import numpy as np
from . import wan_live as w
from .wan_replay import K, M, unpack
from .wan_precision import SOURCE
from .wan_delta import CPU, GROUP, GROUPS


# Map row-major post-bias GELU into 8-row groups for the second GEMM.
ACTIVATE = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void activate(__global const float *x, __global const float *bias,
                       __global half *result){
    int j=get_global_id(0), r=get_global_id(1), pitch=get_global_size(0);
    float v=x[r*pitch+j]+bias[j];
    float h=0.5f*v*(1.0f+tanh(0.7978845608f*v*(1.0f+0.044715f*v*v)));
    result[((r/8)*pitch+j)*8+(r%8)]=convert_half(h);
}
"""


# Copy raw FP16 payloads without converting them a second time. The up
# projection stores blocks of 64 outputs, the down projection blocks of 64
# inputs to the *next* layer. Both use the same hidden-neuron permutation.
GATHER = """
__kernel void select_up(__global const ushort *src, __global ushort *dst,
                        __global const int *ids){
    int lane=get_global_id(0), k=get_global_id(1), tile=get_global_id(2);
    int stride=get_global_size(1), j=ids[64*tile+lane];
    dst[64*(tile*stride+k)+lane] = src[64*((j/64)*stride+k)+j%64];
}
__kernel void select_down(__global const ushort8 *src, __global ushort8 *dst,
                          __global const int *ids, int original){
    int lane=get_global_id(0), j=get_global_id(1), tile=get_global_id(2);
    int width=get_global_size(1);
    dst[8*(tile*width+j)+lane] = src[8*(tile*original+ids[j])+lane];
}
"""


def neuron_ids(ids):
    ids=np.asarray(ids)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not ids.size or ids.size%GROUP
            or np.min(ids)<0 or np.max(ids)>=M or len(np.unique(ids))!=ids.size):
        raise ValueError('Invalid hidden neuron selection')
    return np.ascontiguousarray(ids,dtype=np.int32)


def group_ids(ids):
    ids=np.asarray(ids)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not ids.size
            or np.min(ids)<0 or np.max(ids)>=GROUPS or len(np.unique(ids))!=ids.size):
        raise ValueError('Invalid FFN group indices')
    return np.ascontiguousarray(ids,dtype=np.int32)


class GPU(CPU):
    quantized=False
    def __init__(self,native,raw,packed,index,*,indexed=False,host_pack=False):
        import pyopencl as cl
        self.cl=cl
        self.indexed=indexed
        self.host_pack=host_pack
        if indexed and host_pack:
            raise ValueError('Choose a single partition layout')
        super().__init__(native,raw,packed)
        if self.rows!=48:
            raise ValueError('GPU study requires 48 positions')
        devices=[d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
        if not 0<=index<len(devices):
            raise RuntimeError('Choose an available OpenCL GPU')
        dev=devices[index]
        if 'cl_khr_fp16' not in dev.extensions.split():
            raise RuntimeError('Need cl_khr_fp16')
        self.ctx=cl.Context([dev])
        self.queue=cl.CommandQueue(self.ctx)
        print('OpenCL',dev.name,dev.driver_version,flush=True)
        self.frames=unpack(native,'q8_K',packed.ctypes.data,len(packed)*self.rows).reshape(len(packed),48,K)
        self.activation=cl.Kernel(cl.Program(self.ctx,ACTIVATE).build(),'activate')
        self.kernels={}
        self.buffers=[cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE,size=48*width*size)
                      for width,size in ((K,2),(M,4),(M,2),(K,4))]
        self.full=self.convert(raw)

    def kernel(self,width,indexed=0):
        key=width,indexed
        if key not in self.kernels:
            options=[f'-DWIDTH={width}',f'-DTILE={width}','-DMODE=2']
            if indexed:
                options.extend([f'-DINDEXED={indexed}',f'-DFULL_WIDTH={M}'])
            program=self.cl.Program(self.ctx,SOURCE).build(
                options=options)
            self.kernels[key]=self.cl.Kernel(program,'gemm')
        return self.kernels[key]

    def buffer(self,array):
        flags=self.cl.mem_flags
        return self.cl.Buffer(self.ctx,flags.READ_ONLY|flags.COPY_HOST_PTR,hostbuf=array)

    def matrix(self,tensor,rows,cols,kind):
        a=np.empty((rows,cols),np.float32)
        fn=w.api(self.native.base,'dequantize_row_'+kind,None,w.P,w.P,w.N)
        fn(tensor.ctypes.data,a.ctypes.data,a.size)
        return self.buffer(np.ascontiguousarray(a.reshape(-1,64,cols).transpose(0,2,1),dtype=np.float16))

    def convert(self,parts):
        up,bias,down=parts
        width=len(up)*GROUP
        if not 1<=len(up)<=GROUPS or down.shape!=(K,len(up),210):
            raise ValueError('Invalid packed projection')
        return (width,self.matrix(up,width,K,'q4_K'),self.buffer(bias),
                self.matrix(down,K,width,'q6_K'),self.kernel(width))

    def partition(self,ids,*,layout=None):
        ids=group_ids(ids)
        if layout is None:
            layout='indexed' if self.indexed else 'host' if self.host_pack else 'gather'
        if layout=='host':
            return self.convert(super().partition(ids))
        if layout=='gather':
            return self.neuron_partition((ids[:,None]*GROUP+np.arange(GROUP)).reshape(-1))
        if layout!='indexed':
            raise ValueError('Unknown GPU layout')
        # Only the bias and group directory move. Both GEMMs read the
        # existing weights in exactly the order a packed subset would.
        width=len(ids)*GROUP
        self.kernel(K,1)
        return (width,self.full[1],self.buffer(self.raw[1][ids]),self.full[3],
                self.kernel(width,2),self.buffer(ids))

    def neuron_partition(self,ids):
        """Gather only the selected neurons from the resident mixed-precision FFN."""
        ids=neuron_ids(ids)
        cl=self.cl
        if not hasattr(self,'select_up'):
            program=cl.Program(self.ctx,GATHER).build()
            self.select_up=cl.Kernel(program,'select_up')
            self.select_down=cl.Kernel(program,'select_down')
        width=len(ids)
        indices=self.buffer(ids)
        b=self.buffer(self.raw[1].reshape(-1)[ids])
        u,d=[cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE,size=width*K*2) for _ in range(2)]
        self.select_up(self.queue,(64,K,width//64),None,self.full[1],u,indices)
        self.select_down(self.queue,(8,width,K//64),None,self.full[3],d,indices,np.int32(M))
        self.queue.finish()
        return width,u,b,d,self.kernel(width)

    def host_partition(self,ids):
        """Independent control that unpacks Q4_K and Q6_K again on the host."""
        ids=neuron_ids(ids)
        up,bias,down=self.raw
        width=len(ids)
        rows=np.ascontiguousarray(up.reshape(M,-1)[ids])
        u=self.matrix(rows,width,K,'q4_K')
        b=self.buffer(np.ascontiguousarray(bias.reshape(-1)[ids]))
        # Unpack complete quantization groups before indexing individual columns.
        fn=w.api(self.native.base,'dequantize_row_q6_K',None,w.P,w.P,w.N)
        strip=np.empty((64,M),np.float32)
        packed=np.empty((K//64,width,64),np.float16)
        for i in range(K//64):
            fn(down[64*i].ctypes.data,strip.ctypes.data,strip.size)
            packed[i]=strip[:,ids].T
        return width,u,b,self.buffer(packed),self.kernel(width)

    def product(self,parts,step):
        width,up,bias,down,second,*indices=parts
        a,h,g,b=self.buffers
        x=np.ascontiguousarray(self.frames[step].reshape(6,8,K).transpose(0,2,1),dtype=np.float16)
        y=np.empty((48,K),np.float32)
        self.cl.enqueue_copy(self.queue,a,x,is_blocking=False)
        self.kernel(K,len(indices))(self.queue,(width//4,6),(16,6),a,up,h,*indices)
        self.activation(self.queue,(width,48),None,h,bias,g)
        second(self.queue,(K//4,6),(16,6),g,down,b,*indices)
        self.cl.enqueue_copy(self.queue,y,b,is_blocking=True)
        if not np.isfinite(y).all():
            raise ArithmeticError('GPU FFN overflow')
        return y
