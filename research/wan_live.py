"""SOMAR Wan CPU runtime, pinned to stable-diffusion.cpp 75c49f8 x64.

Run in a fresh process. The native extension is registered for its lifetime.
Only existing, private shared folders are used for the cooperating workers.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import ctypes as c
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback

if __package__:
    from .wan_matrix import Context, P, I, N, S, api
    from .wan_split import CpuTraits, spans, send, receive, connect
else:
    from wan_matrix import Context, P, I, N, S, api
    from wan_split import CpuTraits, spans, send, receive, connect

FAST = 'FastWan2.2-TI2V-5B-q8_0.gguf'
TINY = 'taew2_2.safetensors'
ANI_TINY = 'taew2_1.safetensors'
ANI_TINY_HASH = 'a870ebc6a8bc36bb4124c304341e7b258ab4010e365743fbac2dc43af98cf9b2'
TEXT = 'umt5-xxl-encoder-Q4_K_M.gguf'
VAE = 'wan2.2_vae.safetensors'
FILES = {
    FAST: 'b62f50ff87c4dfa2910c6883d45015e05b709366581698b302e259e7f25c9208',
    TINY: '885f67667e7d8838340d0c9ce03dd3f2da73bc2b44e3eda6e41ec1d0f725f97e',
    TEXT: '17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40',
    VAE: 'e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156',
}
clock = time.perf_counter
PP, B, CS = c.POINTER(P), c.c_bool, c.c_char_p
MUL = 28


@dataclass(frozen=True)
class Layout:
    file: str
    width: int
    hidden: int
    layers: int
    count: int
    offset: int
    up: int
    down: int
    activation: int

    def kind(self, k):
        if k not in (self.width, self.hidden):
            raise ValueError('Unknown projection')
        return self.up if k == self.width else self.down

    def weight_length(self, k, rows):
        return length(k, rows, self.kind(k))


FAST_LAYOUT = Layout(FAST, 3072, 14336, 30, 825, 50784, 8, 8, 8)
ANI_LAYOUT = Layout('AniSora-v3-Q4_K_M.gguf', 5120, 13824, 40, 1303, 82048, 12, 14, 15)


def log(**data):
    print(json.dumps(data), flush=True)


class Tensor(c.Structure):
    _fields_ = [('kind', I), ('buffer', P), ('ne', N * 4), ('nb', S * 4), ('op', I),
                ('params', I * 16), ('flags', I), ('src', P * 10), ('view', P),
                ('offset', S), ('data', P), ('name', c.c_char * 64)]


class Kernel(c.Structure):
    _fields_ = [('version', I), ('name', CS), ('op', I), ('custom', P), ('priority', I),
                ('supports', P), ('preferred', P), ('match', P), ('optimize', P),
                ('prepare', P), ('execute', P), ('destroy', P), ('user', P)]


class Video(c.Structure):
    _fields_ = [('data', P), ('fps', I)]


class FFNWorkspace:
    """One aligned, reusable FP32 intermediate per serial GGML backend."""
    def __init__(self):
        self.buffer = None

    def reserve(self, count):
        if count <= 0:
            raise ValueError('Expected a nonempty intermediate')
        size = count * 4 + 63
        if self.buffer is None or len(self.buffer) < size:
            self.buffer = c.create_string_buffer(size)
        return (c.addressof(self.buffer) + 63) & ~63


def tensor(ptr):
    if not ptr:
        raise ValueError("Missing CPU tensor")
    return Tensor.from_address(ptr)


class Native:
    def __init__(self, root, threads, worker_only=False, layout=FAST_LAYOUT):
        self.layout = layout
        self.root = root.resolve()
        if sys.platform=='linux':
            # The host must load all libraries from the same pinned sd.cpp build.
            self.base = b = c.CDLL(str(self.root/'libggml-base.so.1'),mode=c.RTLD_GLOBAL)
            self.cpu = cpu = c.CDLL(str(self.root/'libggml-cpu-haswell.so'))
        else:
            self.dirs = os.add_dll_directory(str(self.root))
            self.base = b = c.CDLL(str(self.root / 'ggml-base.dll'))
            self.cpu = cpu = c.CDLL(str(self.root / 'ggml-cpu-haswell.dll'))
        if api(b, 'ggml_op_name', CS, I)(MUL) != b'MUL_MAT':
            raise RuntimeError('Unrecognized CPU runtime')
        if not worker_only:
            linux = sys.platform == 'linux'
            self.gg = g = c.CDLL(str(self.root / ('libggml.so.1' if linux else 'ggml.dll')))
            self.sd = sd = c.CDLL(str(self.root / ('libstable-diffusion.so' if linux else 'stable-diffusion.dll')))
            if api(sd, 'sd_commit', CS)() != b'75c49f8':
                raise RuntimeError('Unrecognized sd.cpp runtime')
            api(g, 'ggml_backend_load_all_from_path', None, CS)(os.fsencode(self.root))
            self.device = api(g, 'ggml_backend_dev_by_name', P, CS)(b'CPU')
            if not self.device:
                raise RuntimeError('CPU device')
        self.backend = api(cpu, 'ggml_backend_cpu_init', P)()
        if not self.backend:
            raise RuntimeError('CPU initialization')
        api(cpu, 'ggml_backend_cpu_set_n_threads', None, P, I)(self.backend, threads)
        traits = api(cpu, 'ggml_get_type_traits_cpu', c.POINTER(CpuTraits), I)
        for kind in (layout.up, layout.down):
            if traits(kind).contents.kind != layout.activation:
                raise RuntimeError('Unexpected dot product type')
        row_size = api(b, 'ggml_row_size', S, I, N)
        for kind in (layout.up, layout.down, layout.activation):
            if row_size(kind, 5120) != length(5120, 1, kind):
                raise RuntimeError('Quantization stride mismatch')
        quant = traits(layout.activation).contents.quant
        if not quant:
            raise RuntimeError('Missing activation quantizer')
        self.quant = c.CFUNCTYPE(None, P, P, N)(quant)
        self.init = api(b, 'ggml_init', P, Context)
        self.free = api(b, 'ggml_free', None, P)
        self.new = api(b, 'ggml_new_tensor_2d', P, P, I, N, N)
        self.mul = api(b, 'ggml_mul_mat', P, P, P, P)
        self.add = api(b, 'ggml_add', P, P, P, P)
        self.gelu = api(b, 'ggml_gelu', P, P, P)
        self.graph = api(b, 'ggml_new_graph_custom', P, P, S, B)
        self.expand = api(b, 'ggml_build_forward_expand', None, P, P)
        self.run = api(b, 'ggml_backend_graph_compute', I, P, P)
        self.node = api(b, 'ggml_graph_node', P, P, I)
        self.count = api(b, 'ggml_graph_n_nodes', I, P)
        self.desc = api(b, 'ggml_op_desc', CS, P)
        ctx = self.init(Context(65536, None, False))
        try:
            t = self.new(ctx, 8, 64, 4)
            if tensor(t).data != api(b, 'ggml_get_data', P, P)(t) or tensor(t).nb[1] != 68:
                raise RuntimeError('Tensor layout mismatch')
        finally:
            self.free(ctx)
        self.inside = False
        self.workspace = None

    def enable_workspace(self):
        self.add_inplace = api(self.base, 'ggml_add_inplace', P, P, P, P)
        self.gelu_inplace = api(self.base, 'ggml_gelu_inplace', P, P, P)
        self.workspace = FFNWorkspace()

    def pack(self, addr, elements):
        buf = c.create_string_buffer(length(elements, 1, self.layout.activation))
        self.quant(addr, buf, elements)
        return buf

    def project(self, w, x, out, k, m, n, bias=None, down=None, *, reference=False, observe=None):
        """GGML on borrowed buffers. The optional second projection consumes GELU here."""
        ctx = self.init(Context(256 * 1024, None, True))
        if not ctx:
            raise MemoryError('GGML metadata')
        buffers = []

        def assign(t, addr):
            tensor(t).data = c.cast(c.c_char_p(addr), P).value if isinstance(addr, bytes) else addr
            return t

        def arr(kind, cols, rows, p):
            return assign(self.new(ctx, kind, cols, rows), p)

        try:
            self.inside = True
            y = self.mul(ctx, arr(self.layout.kind(k), k, m, w), arr(self.layout.activation, k, n, x))
            if down:
                if self.workspace is not None and not reference:
                    # Only this chain consumes the matmul output. Never alias
                    # weights, bias, packed activations or caller-owned output.
                    scratch = self.workspace.reserve(n*m)
                    assign(y, scratch)
                    y = self.add_inplace(ctx, y, arr(0, m, 1, bias))
                    if tensor(y).data != scratch:
                        raise RuntimeError('Unexpected GGML add allocation')
                    y = self.gelu_inplace(ctx, y)
                    if tensor(y).data != scratch:
                        raise RuntimeError('Unexpected GGML GELU allocation')
                else:
                    for _ in range(3):
                        buffers.append(c.create_string_buffer(n * m * 4))
                    assign(y, c.addressof(buffers[0]))
                    y = assign(self.add(ctx, y, arr(0, m, 1, bias)), c.addressof(buffers[1]))
                    y = assign(self.gelu(ctx, y), c.addressof(buffers[2]))
                y = self.mul(ctx, arr(self.layout.down, m, k, down), y)
            assign(y, out)
            graph = self.graph(ctx, 24, False)
            self.expand(graph, y)
            if self.run(self.backend, graph):
                raise RuntimeError('Projection failed')
            if observe is not None:
                if not buffers:
                    raise ValueError('Probing requires separate FFN buffers')
                observe(c.addressof(buffers[0]))
        finally:
            self.inside = False
            self.free(ctx)

    def call(self, name, types, *args):
        code = api(self.sd, 'sd_' + name, I, *types)(*args)
        if code:
            err = api(self.sd, 'sd_get_last_error', CS)() or b''
            raise RuntimeError(f"{name} {code}: {err.decode(errors='replace')[:240]}")

    def option(self, obj, key, value):
        if isinstance(value, list):
            nums = (c.c_float * len(value))(*value)
            self.call('opt_set_floats', [P, CS, P, S], obj, key.encode(), nums, len(nums))
            return
        mode, kind = {bool: ('bool', B), int: ('int', N), float: ('float', c.c_double),
                      str: ('string', CS)}[type(value)]
        self.call('opt_set_' + mode, [P, CS, kind], obj, key.encode(),
                  value.encode() if isinstance(value, str) else value)

    def keyframe(self, gen, key, raw, width, height):
        shape = (N*3)(3, width, height)
        if len(raw) != 3 * width * height:
            raise ValueError('Expected one RGB24 keyframe')
        create = api(self.sd, 'sd_tensor_create', P, I, S, c.POINTER(N), P, S)
        ref = create(1, 3, shape, raw, len(raw))
        if not ref:
            raise MemoryError('Keyframe allocation')
        try:
            self.call('opt_set_tensor', [P, CS, P], gen, key, ref)
        finally:
            api(self.sd, 'sd_tensor_free', None, P)(ref)

    def video(self, a):
        sd = self.sd
        config = api(sd, 'sd_ctx_opt_create', P)()
        gen = api(sd, 'sd_vid_gen_opt_create', P)()
        ctx, result = P(), P()
        try:
            cfg = dict(n_threads=a.threads, backend='cpu', enable_mmap=True,
                       diffusion_flash_attn=True, dry_run=a.dry,
                       diffusion_model_path=str(a.models / FAST), t5xxl_path=str(a.models / TEXT),
                       vae_path=str(a.models / VAE))
            if self.layout == ANI_LAYOUT:
                cfg.update(diffusion_model_path=str(a.models / self.layout.file),
                           vae_path=str(a.models / 'Wan2_1_VAE_fp32.safetensors'),
                           clip_vision_path=str(a.models / 'clip_vision_h.safetensors'),
                           flash_attn=True)
                if a.tiny_ani:
                    cfg.update(taesd_path=str(a.models / ANI_TINY),tae_preview_only=False)
            elif not a.full_vae:
                cfg.update(taesd_path=str(a.models / TINY), tae_preview_only=False)
            for key, value in cfg.items():
                self.option(config, key, value)
            opts = dict(prompt=a.prompt, seed=a.seed, width=a.width, height=a.height,
                        fps=a.fps, video_frames=a.frames)
            opts.update({'sample.steps': 3, 'sample.method': 'lcm', 'sample.guidance.txt_cfg': 1.,
                         'sample.sigmas': [1., 0.757, 0.522, 0.]})
            if self.layout == ANI_LAYOUT:
                del opts['sample.sigmas']
                opts.update({'sample.steps':a.steps, 'sample.method':'euler',
                             'sample.scheduler':'simple', 'sample.flow_shift':5.,
                             'negative_prompt':'flickering, frozen, low quality, blurry, watermark, text'})
            if a.full_vae or a.tile:
                opts.update({'vae_tiling.enabled': True, 'vae_tiling.tile_size_w': a.tile or 256,
                             'vae_tiling.tile_size_h': a.tile or 256,
                             'vae_tiling.target_overlap': 0.25})
            for key, value in opts.items():
                self.option(gen, key, value)
            for key, path in getattr(a, 'anchors', {}).items():
                width,height = a.width,a.height
                if self.layout == ANI_LAYOUT:
                    with path.open('rb') as src:
                        head=src.read(24)
                    if not head.startswith(b'\x89PNG\r\n\x1a\n') or head[12:16] != b'IHDR':
                        raise ValueError('AniSora expects a PNG frame')
                    width,height=struct.unpack('>II',head[16:24])
                    if min(width,height) < 1 or max(width,height)>4096:
                        raise ValueError('Unexpected PNG dimensions')
                    # As in sd-cli, give the native fit_canvas the original pixels.
                    rgb = subprocess.check_output([a.ffmpeg, '-v','error','-nostdin','-i',str(path),
                          '-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
                else:
                    rgb = path.read_bytes()
                self.keyframe(gen, key, rgb, width, height)
            self.call('ctx_create', [P, PP], config, c.byref(ctx))
            self.call('generate_video', [P, P, PP], ctx, gen, c.byref(result))
            if a.dry:
                return
            v = api(sd, 'sd_result_get_video', c.POINTER(Video), P)(result)
            if not v or not v.contents.data:
                raise ValueError('No video')
            t = v.contents.data
            shape = [api(sd, 'sd_tensor_dim', N, P, S)(t, i) for i in range(4)]
            if shape != [3, a.width, a.height, a.frames] or api(sd, 'sd_tensor_type', I, P)(t) != 1:
                raise ValueError(f'Unexpected video {shape}')
            if v.contents.fps != a.fps:
                raise ValueError('Unexpected playback speed')
            ptr = api(sd, 'sd_tensor_data', P, P)(t)
            encode(a, ptr, math.prod(shape))
        finally:
            if result:
                api(sd, 'sd_result_free', None, P)(result)
            if ctx:
                api(sd, 'sd_ctx_free', None, P)(ctx)
            free = api(sd, 'sd_opt_free', None, P)
            free(config)
            free(gen)


def encode(a, ptr, size):
    cmd = [a.ffmpeg, '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pixel_format',
           'rgb24', '-video_size', f'{a.width}x{a.height}', '-framerate', str(getattr(a,'fps',16)), '-i', 'pipe:0',
           '-an', '-c:v', 'libx264', '-crf', '14', '-threads', str(a.threads), '-pix_fmt',
           'yuv420p', '-movflags', '+faststart', str(a.output)]
    if getattr(a, 'anchors', None) and not getattr(a, 'keep_first', False):
        # The model requires 4n+1 frames. Use exactly 4n per cut at native fps.
        # Keep the final conditioned pose and omit the first sample.
        ptr += a.width * a.height * 3
        size -= a.width * a.height * 3
        cmd[-1:-1] = ['-bf','0']
    log(video_sha256=hashlib.sha256((c.c_byte * size).from_address(ptr)).hexdigest())
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for offset in range(0, size, 1 << 20):
            proc.stdin.write(c.string_at(ptr + offset, min(size - offset, 1 << 20)))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


def shots(a):
    """Each numbered pair NN-in.rgb and NN-out.rgb is one 4n+1 Wan shot."""
    if not a.storyboard:
        return [a]
    if a.storyboard.stat().st_size > 65536:
        raise ValueError('Oversized storyboard')
    specs = json.loads(a.storyboard.read_text(encoding='utf-8-sig'))
    if not isinstance(specs, list) or not 1 <= len(specs) <= 16:
        raise ValueError('Expected 1 to 16 shots')
    plan = []
    for i, item in enumerate(specs, 1):
        if not (isinstance(item, dict) and isinstance(item.get('prompt'), str)
                and item['prompt'].strip() and type(item.get('seed')) is int
                and 0 <= item['seed'] < 2**31):
            raise ValueError('Invalid shot description')
        if getattr(a,'anisora',False):
            source = a.storyboard.with_name(f'start{i}.png')
            if not source.is_file() or not 0 < source.stat().st_size <= 16*1024*1024:
                raise ValueError('Missing or oversized AniSora start frame')
            anchors = {b'init_image':source}
            if getattr(a,'end_frame',False):
                end = a.storyboard.with_name(f'end{i}.png')
                if not end.is_file() or not 0 < end.stat().st_size <= 16*1024*1024:
                    raise ValueError('Missing or oversized final frame')
                anchors[b'end_image'] = end
        else:
            anchors = {key:a.storyboard.with_name(f'{i:02d}-{suffix}.rgb') for key, suffix in
                       [(b'init_image','in'), (b'end_image','out')]}
            if any(f.stat().st_size != a.width*a.height*3 for f in anchors.values()):
                raise ValueError('Wrong keyframe size')
        dest = a.output.with_stem(f'{a.output.stem}-{i:02d}')
        if dest.exists():
            raise FileExistsError(dest)
        plan.append(argparse.Namespace(**{**vars(a), 'output':dest, 'anchors':anchors,
                                         'prompt':item['prompt'], 'seed':item['seed']}))
    return plan


def render(n, a, runtime=None):
    for i, shot in enumerate(shots(a), 1):
        before = runtime.fusions if runtime else 0
        started = clock()
        log(starting_shot=i, seed=shot.seed)
        n.video(shot)
        calls = runtime.fusions - before if runtime else 0
        expected = a.steps*40 if a.anisora else 90
        if runtime and a.storyboard and a.fuse and not a.dry and calls != expected:
            raise RuntimeError(f'Expected {expected} distributed FFNs, got {calls}')
        log(finished_shot=i, seconds=round(clock()-started,3), fused_in_shot=calls)


def ranges_for_fastwan(file, layout=FAST_LAYOUT, *, include_attention=False):
    """Validate the pinned GGUF layout before any native calls or peer reads."""
    def integer(fmt):
        return struct.unpack('<' + fmt, file.read(struct.calcsize('<' + fmt)))[0]

    def string():
        length = integer('Q')
        if length > 1048576:
            raise ValueError('Oversized GGUF string')
        return file.read(length).decode()

    def skip(kind):
        if kind == 8:
            return string()
        if kind == 9:
            item, count = integer('I'), integer('Q')
            if count > 1048576 or item == 9:
                raise ValueError('Unsupported metadata')
            for _ in range(count):
                skip(item)
            return
        return integer(('B','b','H','h','I','i','f','?',None,None,'Q','q','d')[kind])

    file.seek(0)
    if file.read(4) != b'GGUF' or integer('I') != 3 or integer('Q') != layout.count:
        raise ValueError('Unexpected Wan GGUF')
    count = integer('Q')
    if count > 1024:
        raise ValueError('Metadata')
    for _ in range(count):
        string()
        skip(integer('I'))
    index = {}
    for i in range(layout.count):
        name = string()
        rank = integer('I')
        if rank > 6:
            raise ValueError('Tensor rank')
        shape = tuple(integer('Q') for _ in range(rank))
        kind, off = integer('I'), integer('Q')
        if not re.fullmatch(r'blocks\.\d+\.(ffn\.[02]|(self|cross)_attn\.[qkvo])\.weight', name):
            continue
        if layout == ANI_LAYOUT and '.ffn.' not in name:
            if include_attention and '.self_attn.' in name:
                expected_kind = layout.down if name.endswith('.v.weight') else layout.up
                if shape != (layout.width,layout.width) or kind != expected_kind:
                    raise ValueError('Unexpected self-attention projection')
                index[i] = (name,layout.offset+off,*shape)
            continue
        allowed={(layout.width, layout.hidden), (layout.hidden, layout.width)}
        if layout == FAST_LAYOUT:
            allowed.add((layout.width,layout.width))
        if shape not in allowed or kind != layout.kind(shape[0]):
            raise ValueError('Wrong matrix format')
        index[i] = (name, layout.offset + off, *shape)
    expected = (240 if include_attention else 80) if layout == ANI_LAYOUT else 300
    if len(index) != expected or (file.tell() + 31) // 32 * 32 != layout.offset:
        raise ValueError('Incomplete transformer blocks')
    return index


def length(k, rows, kind=8):
    block, size = {8:(32,34), 12:(256,144), 14:(256,210), 15:(256,292)}[kind]
    if k % block or k < block or rows < 0:
        raise ValueError('Misaligned quantized row')
    return k // block * size * rows


def equal_third(batch):
    if batch < 48 or batch % 48:
        raise ValueError('Equal FFN thirds require a positive multiple of 48 positions')
    return batch // 3


def fingerprint(ptr, size):
    return b''.join(c.string_at(ptr + i, 128) for i in (0, size//2, size-128))


def read_matrix(file, entry, layout=None):
    _, off, k, m = entry
    file.seek(off)
    size = layout.weight_length(k,m) if layout else length(k,m)
    data = file.read(size)
    if len(data) != size:
        raise ValueError('Truncated matrix')
    return data


class Distributed:
    """A graph extension. Distribute positions of one actual matrix or FFN.

    GGML owns all input/output storage. Only the contiguous tail of positions
    is sent to the peer. Both workers compute different columns of W @ X.
    """
    def __init__(self, native, a, channel, projector=None):
        self.native, self.a, self.channel = native, a, channel
        self.projector = projector if projector is not None else native
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.seq = self.calls = self.fusions = self.verified = self.overlap = self.bytes = 0
        self.wall = 0.
        self.lookup = {}
        self.trace = False
        self.layout = native.layout
        with (a.models / self.layout.file).open('rb') as f:
            self.index = ranges_for_fastwan(f, self.layout)
            for idx, (_, offset, k, m) in self.index.items():
                size = self.layout.weight_length(k,m)
                sig = b''
                for rel in (0, size//2, size-128):
                    f.seek(offset + rel)
                    sig += f.read(128)
                if sig in self.lookup:
                    raise ValueError('Non-unique weight signature')
                self.lookup[sig] = idx
        self.digests = {}
        fn = c.CFUNCTYPE
        self.refs = [fn(B, P, P, P)(self.supports), fn(I, P, P, I, P)(self.match),
                     fn(I, P, PP, I, P, P)(self.execute)]
        support, match, run = [c.cast(cb, P) for cb in self.refs]
        self.kernel = Kernel(1, b'somar.wan.cpu', MUL, None, 100, support, None, match,
                             None, None, run, None, None)
        register = api(native.base, 'ggml_ext_register_kernel', B, P, P)
        if not register(native.device, c.byref(self.kernel)):
            raise RuntimeError('No GGML extension registration')

    def supports(self, dev, node, arg):
        if self.native.inside or not node:
            return False
        dst = tensor(node)
        if dst.op != MUL or not dst.src[0] or not dst.src[1] or dst.kind != 0:
            return False
        w, x = tensor(dst.src[0]), tensor(dst.src[1])
        k, m = w.ne[:2]
        spec = self.layout
        if (k,m) not in ((spec.width,spec.hidden),(spec.hidden,spec.width)) and not (
            self.a.attention and spec == FAST_LAYOUT and k == m == 3072 and x.ne[1] > 512):
            return False
        return (w.kind == spec.kind(k) and x.kind == 0 and x.ne[0] == k and
                 x.ne[1] >= self.a.threshold and w.ne[2:] == x.ne[2:] == [1,1] and
                 x.nb[1] == k * 4 and w.nb[1] == spec.weight_length(k,1) and
                 dst.nb[1] == m * 4 and not dst.src[2] and not any(dst.params))

    def match(self, dev, graph, first, arg):
        n = self.native
        if n.inside or not self.a.fuse or n.count(graph) < first + 4:
            return 0
        p = [n.node(graph, first+i) for i in range(4)]
        if not self.supports(dev,p[0],arg) or tensor(p[0]).ne[0] != self.layout.hidden:
            return 0
        ops = [n.desc(v) for v in p]
        if not self.trace:
            log(ops=[op.decode() for op in ops])
            self.trace = True
        if ops != [b'MUL_MAT',b'ADD',b'GELU',b'MUL_MAT'] or not self.supports(dev,p[3],arg):
            return 0
        add, gelu, down = map(tensor,p[1:])
        if add.src[0] != p[0] or gelu.src[0] != p[1] or down.src[1] != p[2]:
            return 0
        bias = tensor(add.src[1])
        return 4 if bias.kind == 0 and bias.ne[:] == [self.layout.hidden,1,1,1] else 0

    def identify(self, w):
        size = self.layout.weight_length(*w.ne[:2])
        idx = self.lookup[fingerprint(w.data, size)]
        if self.index[idx][2:] != tuple(w.ne[:2]):
            raise ValueError('Mismatched weight shape')
        if idx not in self.digests:
            self.digests[idx] = hashlib.sha256((c.c_byte * size).from_address(w.data)).digest()
        return idx, self.digests[idx]

    def peer(self, record, data, result_size):
        outgoing, incoming = self.channel
        self.seq += 1
        msg = record + data
        send(outgoing, self.seq, msg)
        result = receive(incoming, self.seq, 8 + result_size, 120)
        self.bytes += len(msg) + len(result)
        return struct.unpack_from('<d',result)[0], result[8:]

    def execute(self, ctx, nodes, count, state, userdata):
        try:
            self.compute(nodes, count)
            return 0
        except Exception:
            traceback.print_exc()
            return -1

    def compute(self, nodes, count):
        n = self.native
        begin = clock()
        first, last = tensor(nodes[0]), tensor(nodes[count-1])
        w, x = tensor(first.src[0]), tensor(first.src[1])
        k, m = w.ne[:2]
        batch = x.ne[1]
        width = last.ne[0]
        if last.ne[:] != [width,batch,1,1] or not (w.data and x.data and last.data):
            raise ValueError('Invalid output layout')
        idx, sig = self.identify(w)
        bias = down = None
        tail, sig2 = -1, bytes(32)
        if count == 4:
            bias = tensor(tensor(nodes[1]).src[1]).data
            other = tensor(last.src[0])
            tail, sig2 = self.identify(other)
            down = other.data
        elif count != 1:
            raise ValueError('Unexpected graph match')
        if self.a.equal_thirds:
            if count != 4:
                raise RuntimeError('Three-way execution requires the fused FFN')
            split = equal_third(batch)
        else:
            split = spans(batch - batch%16, self.a.shares)[0][1]
        part = batch - split
        packed = n.pack(x.data, k * batch)
        stride = length(k,1,self.layout.activation)
        payload = c.string_at(c.addressof(packed) + stride*split, stride*part)
        extra = c.string_at(bias, m*4) if bias else b''
        header = struct.pack('<iii32s32s', idx, tail, part, sig, sig2)
        future = self.pool.submit(self.peer, header, extra + payload, width*part*4)
        t = clock()
        self.projector.project(w.data, c.addressof(packed), last.data, k, m, split, bias, down)
        local = clock() - t
        remote, result = future.result()
        c.memmove(last.data + width*split*4, result, len(result))
        elapsed = clock() - begin
        if self.verified < self.a.verify_ops or (self.a.check_every and
                (self.calls+1) % self.a.check_every == 0):
            ref = c.create_string_buffer(width*batch*4)
            verify_start = clock()
            n.project(w.data,c.addressof(packed),c.addressof(ref),k,m,batch,bias,down,reference=True)
            control = clock()-verify_start
            if ref.raw != c.string_at(last.data, len(ref)):
                raise ArithmeticError('Distributed projection differs from reference')
            self.verified += 1
            log(control_s=round(control,4),distributed_s=round(elapsed,4),
                operation=self.calls+1, exact=True)
        self.calls += 1
        self.fusions += int(count == 4)
        self.wall += elapsed
        self.overlap += max(0., local + remote - elapsed)
        if self.calls <= 4 or self.calls % 15 == 0:
            log(calls=self.calls, ffn=self.fusions, rows=m,
                positions=[split]*3 if self.a.equal_thirds else [split,part],
                local=round(local,3), worker=round(remote,3), seconds=round(elapsed,3),
                overlap=round(self.overlap,3), checked=self.verified, wire=self.bytes)

    def finish(self):
        self.pool.shutdown()
        send(self.channel[0], self.seq + 1, struct.pack('<iii32s32s',-1,-1,0,bytes(32),bytes(32)))
        receive(self.channel[1], self.seq + 1, 1, 20)
        log(distributed_calls=self.calls, fused=self.fusions, checked=self.verified,
            overlap_s=self.overlap, wire=self.bytes, projection_s=self.wall)


FFN_REQUEST = struct.Struct('<ii32s32s')
FFN_WIDTH = 3072
FFN_HIDDEN = 14336
FFN_WEIGHT_BYTES = length(FFN_WIDTH, FFN_HIDDEN)


def relay_cut(total, share):
    if total < 32 or not 1 <= share <= 99:
        raise ValueError('Invalid relay allocation')
    return 16 * min(total // 16 - 1, max(1, total * (100 - share) // 1600))


class Relay:
    """Only the local PC opens both SMB connections. No shared credentials on workers."""
    def __init__(self, a, stack):
        self.src, self.dst = connect(a.relay, a.job, stack)
        self.layout = ANI_LAYOUT if getattr(a,'anisora',False) else FAST_LAYOUT
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.share = a.relay_percent
        self.equal = getattr(a,'equal_thirds', False)
        self.cached = set()
        self.calls = 0
        self.seconds = self.overlap = self.wire = 0
        self.prefetched = 0

    def preload(self, pair, w, down):
        """Warm an idle helper while the host prepares the input, without a dummy projection."""
        if pair in self.cached:
            return
        a, b = weight_sizes(self.layout)
        header = FFN_REQUEST.pack(-1, 1, *pair)
        self.prefetched += 1
        seq = self.calls + self.prefetched
        send(self.src,seq,b''.join((header,c.string_at(w,a),c.string_at(down,b))))
        if receive(self.dst,seq,1,90) != b'1':
            raise ValueError('Helper failed to confirm the weight pair')
        self.wire += len(header)+a+b+1
        self.cached.add(pair)

    def exchange(self, x, bias, pair, w, down):
        spec = self.layout
        size = length(spec.width, 1, spec.activation)
        batch, remainder = divmod(len(x), size)
        if remainder or not 0 < batch <= 8192:
            raise ValueError('Invalid relay payload')
        self.calls += 1
        extra = pair not in self.cached
        header = FFN_REQUEST.pack(batch, int(extra), *pair)
        pieces = [header, bias, x]
        if extra:
            sizes = weight_sizes(spec)
            pieces.extend([c.string_at(w,sizes[0]), c.string_at(down,sizes[1])])
        seq = self.calls + self.prefetched
        send(self.src, seq, b''.join(pieces))
        reply = receive(self.dst, seq, batch*spec.width*4 + 8, 90)
        self.wire += sum(map(len,pieces)) + len(reply)
        self.cached.add(pair)
        return struct.unpack_from('<d', reply)[0], reply[8:]

    def compute(self, n, data, w, down, bias, pair, total, y):
        spec = self.layout
        cut = relay_cut(total,self.share)
        if self.equal and cut * 2 != total:
            raise ValueError('Unequal helper assignments')
        start = clock()
        pending = self.pool.submit(self.exchange, data[length(spec.width, cut,spec.activation):], bias, pair, w, down)
        local_begin = clock()
        n.project(w, data, c.addressof(y), spec.width, spec.hidden, cut, bias, down)
        local_time = clock() - local_begin
        other_time, answer = pending.result()
        c.memmove(c.addressof(y) + cut*spec.width*4, answer, len(answer))
        elapsed = clock() - start
        self.seconds += other_time
        # Start the overlap bound at submission, before either compute begins.
        self.overlap += max(0, local_time + other_time - elapsed)
        if self.calls <= 3 or self.calls % 15 == 0:
            log(relay=self.calls, position_counts=[cut,total-cut], relay_seconds=other_time,
                worker_seconds=local_time, elapsed=elapsed, weight_pairs=len(self.cached))

    def finish(self):
        seq = self.calls+self.prefetched+1
        send(self.src,seq, FFN_REQUEST.pack(0,0,bytes(32),bytes(32)))
        receive(self.dst,seq,1,15)
        self.src.close()
        self.dst.close()
        log(relay_calls=self.calls, compute_seconds=self.seconds, wire=self.wire, overlap_s=self.overlap)


def exact_read(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise IOError('Short network packet')
    return data


def weight_sizes(spec):
    if spec == FAST_LAYOUT:
        return (FFN_WEIGHT_BYTES,FFN_WEIGHT_BYTES)
    return spec.weight_length(spec.width,spec.hidden),spec.weight_length(spec.hidden,spec.width)


def mapped_cache(stack, capacity, directory):
    if shutil.disk_usage(directory).free < capacity + (2 << 30):
        raise MemoryError('Insufficient temporary disk reserve')
    disk = stack.enter_context(tempfile.TemporaryFile(dir=directory))
    disk.truncate(capacity)
    return stack.enter_context(mmap.mmap(disk.fileno(),capacity))


def helper(a,n):
    """Single-job FFN helper, no model installation and no listening socket."""
    with tempfile.TemporaryDirectory(dir=a.exchange,prefix=a.job+'-') as tmp, ExitStack() as stack:
        src, dst = [stack.enter_context((Path(tmp)/name).open('x+b',buffering=0))
                    for name in ('inputs','outputs')]
        src.write(bytes(8))
        dst.write(bytes(8))
        cache = {}
        spec = getattr(n, 'layout', FAST_LAYOUT)
        sizes = weight_sizes(spec)
        if spec == ANI_LAYOUT:
            pairs = 1 if getattr(a,'core_trial',False) else spec.layers
            weights = mapped_cache(stack, sum(sizes)*pairs, tmp)
            address = c.addressof(c.c_byte.from_buffer(weights))
        seq = 0
        while True:
            seq += 1
            count, new, h1, h2 = FFN_REQUEST.unpack(receive(src,seq,FFN_REQUEST.size,1200))
            if count == 0:
                send(dst,seq,b'1')
                time.sleep(0.4)
                break
            preload = count == -1 and new == 1
            if (not preload and not 0 < count <= 8192) or new not in (0,1) or seq > 8192:
                raise ValueError('Invalid FFN request')
            if not preload:
                bias = exact_read(src,spec.hidden * 4)
                x = exact_read(src,length(spec.width,count,spec.activation))
            pair = (h1,h2)
            if new:
                if len(cache) >= spec.layers or pair in cache:
                    raise ValueError('Unexpected transformer weights')
                up = exact_read(src,sizes[0])
                down = exact_read(src,sizes[1])
                if hashlib.sha256(up).digest() != h1 or hashlib.sha256(down).digest() != h2:
                    raise ValueError('Weight transmission mismatch')
                if spec == ANI_LAYOUT:
                    pos = len(cache)*sum(sizes)
                    weights[pos:pos+len(up)] = up
                    weights[pos+len(up):pos+sum(sizes)] = down
                    cache[pair] = address+pos,address+pos+len(up)
                else:
                    cache[pair] = up,down
            if preload:
                send(dst,seq,b'1')
                continue
            up,down = cache[pair]
            dst_data = c.create_string_buffer(spec.width*count*4)
            t = clock()
            n.project(up,x,c.addressof(dst_data),spec.width,spec.hidden,count,bias,down)
            send(dst,seq,struct.pack('<d',clock()-t)+dst_data.raw)


def peer_worker(a, n):
    with ExitStack() as stack:
        spec = n.layout
        file = stack.enter_context((a.models / spec.file).open('rb'))
        index = ranges_for_fastwan(file, spec)
        # Bounded file-backed cache in the system temporary directory.
        cache = {}
        capacity = a.cache_mib << 20
        if a.scratch_trial:
            # One resident pair for the short trial, identical in all four modes.
            capacity = sum(weight_sizes(spec))
            buf = stack.enter_context(mmap.mmap(-1,capacity))
        else:
            buf = mapped_cache(stack,capacity,tempfile.gettempdir())
        pos = 0
        address = c.addressof(c.c_byte.from_buffer(buf))

        def weight(i, digest=None):
            nonlocal pos
            if (i,digest) in cache:
                return cache[i,digest]
            w = read_matrix(file,index[i],spec)
            actual = hashlib.sha256(w).digest()
            if digest is not None and actual != digest:
                raise ValueError('Worker GGUF differs from coordinator')
            if pos + len(w) > capacity:
                raise MemoryError('Weight cache capacity')
            buf[pos:pos+len(w)] = w
            cache[i,actual] = address + pos
            pos += len(w)
            return cache[i,actual] if digest is not None else (cache[i,actual],actual)

        relay = Relay(a,stack) if a.relay else None
        stream, out = connect(a.exchange, a.job, stack)
        send(out, 999999, b'1')
        if a.prefetch:
            by_name = {entry[0]:i for i,entry in index.items()}
            start = clock()
            warmed = 0
            for layer in range(spec.layers):
                stream.seek(0)
                if stream.read(8) != bytes(8):
                    break
                w, h1 = weight(by_name[f'blocks.{layer}.ffn.0.weight'])
                d, h2 = weight(by_name[f'blocks.{layer}.ffn.2.weight'])
                if relay:
                    relay.preload((h1,h2),w,d)
                warmed += 1
            log(preloaded=warmed,seconds=round(clock()-start,2),cache_bytes=pos)
        seq = 0
        while True:
            seq += 1
            idx, tail, part, sig, sig2 = struct.unpack('<iii32s32s',receive(stream, seq, 76, 1200))
            if idx == -1:
                send(out,seq,b'1')
                stream.close()
                out.close()
                break
            if a.equal_thirds and (tail == -1 or part % 32 or not relay):
                raise RuntimeError('Missing or uneven helper partition')
            _, _, k, m = index[idx]
            if not 0 < part <= 16384 or (tail != -1 and index[tail][2:] != (m,k)):
                raise ValueError('Invalid partition')
            if tail != -1 and (k,m) != (spec.width,spec.hidden):
                raise ValueError('Invalid fusion')
            bias = exact_read(stream, m*4) if tail != -1 else None
            tile = getattr(a,'stream_rows',0) if tail != -1 and relay is None else 0
            if not tile:
                data = exact_read(stream, length(k,part,spec.activation))
            w = weight(idx,sig)
            down = weight(tail,sig2) if tail != -1 else None
            if tile:
                if __package__:
                    from .wan_stream import reply
                else:
                    from wan_stream import reply
                before = clock()
                dt = reply(stream,out,seq,n,w,down,bias,part,k,m,
                           length(k,1,spec.activation),tile)
                if seq <= 3 or seq % 30 == 0:
                    log(worker_calls=seq,cache_bytes=pos,seconds=round(dt,3),
                        with_io=round(clock()-before,3),stream_rows=tile)
                continue
            y = c.create_string_buffer((k if down else m)*part*4)
            t = clock()
            if relay and down:
                relay.compute(n,data,w,down,bias,(sig,sig2),part,y)
            else:
                n.project(w,data,c.addressof(y),k,m,part,bias,down)
            dt = clock()-t
            send(out, seq, struct.pack('<d',dt) + y.raw)
            if seq <= 3 or seq % 30 == 0:
                log(worker_calls=seq, cache_bytes=pos, seconds=round(dt,3))
        if relay:
            relay.finish()
            if a.equal_thirds and relay.calls != seq-1:
                raise RuntimeError('Incomplete three-way work')
        log(finished=seq-1,cache_bytes=pos)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['solo','host','worker','helper'])
    p.add_argument('--engine-dir', type=Path, required=True)
    p.add_argument('--models', type=Path)
    p.add_argument('--relay', type=Path)
    p.add_argument('--relay-percent',type=int,default=48)
    p.add_argument('--exchange', type=Path)
    p.add_argument('--job')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--cache-mib', type=int, default=2800)
    p.add_argument('--shares',default='2,3')
    p.add_argument('--threshold',type=int,default=512)
    p.add_argument('--verify-ops',type=int,default=2)
    p.add_argument('--check-every',type=int,default=0)
    p.add_argument('--anisora',action='store_true',help='Use AniSora-v3 Q4_K_M and startN.png per shot')
    p.add_argument('--tiny-ani',action='store_true',help='Use the smaller Wan 2.1 video autoencoder for AniSora')
    p.add_argument('--fps',type=int,choices=(8,12,16,24),default=16,help='Output playback rate, no duplicated frames')
    p.add_argument('--stream-rows',type=int,default=0,
                   help='Direct AniSora worker only: overlap reads, FFN tiles and writes')
    p.add_argument('--steps',type=int,default=8,help='AniSora sampling steps')
    p.add_argument('--keep-first',action='store_true',help='Include the conditioned first frame')
    p.add_argument('--prefetch',action='store_true',help='Worker preloads FFN pairs until the first request')
    p.add_argument('--equal-thirds',action='store_true',help='Require three equal FFN slices and a third worker')
    p.add_argument('--core-trial',action='store_true',help='Replay a single AniSora FFN on three physical CPUs')
    p.add_argument('--ffn-workspace',action='store_true',help='Reuse one aligned FP32 buffer for the fused AniSora FFN')
    p.add_argument('--scratch-trial',action='store_true',help='Short FFN comparison using model weights and seeded synthetic activations')
    p.add_argument('--attention-trial',action='store_true',help='Three-way AniSora attention and FFN microbenchmark only')
    p.add_argument('--attention-confirm',action='store_true',help='Repeat just the combined attention trial after a warm-up')
    p.add_argument('--pair-trial',action='store_true',help='Compare two pinned lanes per core on the captured FFN')
    p.add_argument('--pair-queue',choices=('direct','buffer','parked'),
                   help='Experimental two threads per physical core for local AniSora FFN slices only')
    p.add_argument('--replay-dir',type=Path)
    p.add_argument('--end-frame',action='store_true',help='Condition AniSora shots on endN.png as well')
    p.add_argument('--reserve',type=int,default=0,help='Launch with RAM guard, MiB reserved')
    p.add_argument('--ws-mib',type=int,default=0)
    p.add_argument('--require-thermal',action='store_true')
    p.add_argument('--basis-dir',type=Path,help='Sample real AniSora FFNs into a new private directory for offline analysis')
    p.add_argument('--forecast-trace',action='store_true',
                   help='With --basis-dir, sample all steps of a single shot including exact Q8_K inputs')
    p.add_argument('--pause',type=int,default=80)
    p.add_argument('--resume',type=int,default=65)
    p.add_argument('--width', type=int, default=448)
    p.add_argument('--height', type=int, default=256)
    p.add_argument('--frames', type=int, default=161)
    p.add_argument('--seed', type=int, default=321)
    p.add_argument('--tile', type=int, default=0)
    p.add_argument('--prompt')
    p.add_argument('--storyboard',type=Path,help='JSON list of prompt and seed objects with NN-in.rgb and NN-out.rgb alongside')
    p.add_argument('--output',type=Path)
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--dry',action='store_true')
    p.add_argument('--verify-files',action='store_true')
    p.add_argument('--full-vae',action='store_true')
    p.add_argument('--trim-after-sampling',action='store_true',
                   help='On Windows, release the current worker working set before VAE decode')
    p.add_argument('--attention', action='store_true')
    p.add_argument('--fuse',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    if a.forecast_trace and not a.basis_dir:
        p.error('Forecast capture requires --basis-dir')
    if a.stream_rows and (not 1 <= a.stream_rows <= 16384 or a.mode!='worker'
                          or a.relay or not a.anisora or not a.fuse or a.pair_queue
                          or a.attention_trial or a.core_trial):
        p.error('Use a positive tile size up to 16384 on a direct AniSora worker')
    if a.basis_dir and (a.mode != 'solo' or not a.anisora or a.dry or not a.fuse or
                        a.ffn_workspace or not a.storyboard or a.basis_dir.exists()):
        p.error('Use a new sample directory and an unmodified solo AniSora storyboard')
    if a.pause <= a.resume:
        p.error('Cooling must finish below the pause temperature')
    if a.trim_after_sampling and os.name != 'nt':
        p.error('--trim-after-sampling is a Windows process option')
    if a.tiny_ani and (not a.anisora or a.full_vae or a.mode not in ('solo','host')):
        p.error('The Wan 2.1 small autoencoder requires an AniSora renderer')
    a.shares=list(map(int,a.shares.split(',')))
    if len(a.shares)!=2 or min(a.shares)<1 or not 1 <= a.threads <= 64:
        p.error('Invalid shares or threads')
    if a.relay and (a.mode != 'worker' or not 1 <= a.relay_percent <= 99):
        p.error('Only workers can relay a fraction between 1 and 99 percent')
    if a.mode == 'helper' and a.verify_files:
        p.error('Helpers verify the individual weights on receipt')
    if a.mode != 'solo' and (not a.exchange or not re.fullmatch('[0-9a-f]{32}',a.job or '')):
        p.error('Use a private exchange directory and a fresh random job ID')
    if a.mode != 'helper' and not a.models:
        p.error('Missing model directory')
    if a.pair_trial and not a.core_trial:
        p.error('Pair queues are for a three-way core trial only')
    if a.attention_confirm and not a.attention_trial:
        p.error('Confirmation requires the attention trial on all three participants')
    if a.attention_trial:
        if (not a.anisora or not a.equal_thirds or a.pair_queue or a.ffn_workspace or
                a.core_trial or a.scratch_trial or a.replay_dir or a.prefetch or a.dry):
            p.error('Use a standalone three-way AniSora attention trial')
        if a.mode!='helper' and (a.width,a.height,a.frames)!=(256,144,57):
            p.error('Attention trial requires 2160 positions (256x144, 57 frames)')
    if a.scratch_trial:
        if not a.core_trial or not a.anisora or a.replay_dir or a.pair_trial or a.pair_queue or a.ffn_workspace:
            p.error('Use the workspace comparison only with a standalone AniSora core trial')
        if a.mode != 'helper' and (a.width,a.height,a.frames)!=(256,144,57):
            p.error('The comparison uses 2160 positions (256x144, 57 frames)')
    if a.ffn_workspace and (not a.anisora or not a.equal_thirds or a.core_trial or
                            (a.mode=='host' and a.verify_ops<1)):
        p.error('Workspace requires three-way AniSora FFNs with native host verification')
    if a.pair_queue and (a.pair_trial or not a.equal_thirds or not a.anisora or
                         (a.mode=='host' and a.verify_ops<1)):
        p.error('Use a single pair strategy with AniSora, equal thirds and host verification')
    if a.core_trial and (not a.equal_thirds or a.prefetch or (a.mode=='host' and not (a.replay_dir or a.scratch_trial))):
        p.error('Use equal thirds without prefetch and supply the replay directory on the host')
    if a.mode in ('solo','host') and not a.dry and not a.core_trial and not a.attention_trial and (not a.output or a.output.exists() or
                                            a.output.suffix.lower() != '.mp4' or not (a.prompt or a.storyboard)):
        p.error('Use a new MP4 destination and supply a prompt')
    if a.storyboard and (a.mode not in ('solo','host') or not a.output):
        p.error('Storyboard generation requires a host or solo output filename')
    align = 16 if a.anisora else 32
    if a.frames < 5 or a.frames % 4 != 1 or min(a.width,a.height)<64 or a.width%align or a.height%align:
        p.error(f'Expected 4n+1 frames and multiples of {align} pixels')
    if a.anisora and (a.steps < 1 or a.attention or (a.mode in ('host','solo') and not a.storyboard and not a.core_trial and not a.attention_trial)):
        p.error('AniSora requires a storyboard, positive steps and FFN distribution only')
    if a.equal_thirds and not ((a.core_trial or a.pair_queue or a.ffn_workspace or a.attention_trial) and a.mode=='helper'):
        if not a.anisora or a.mode not in ('host','worker') or not a.fuse:
            p.error('Equal thirds need the AniSora host and relay worker')
        if a.mode == 'worker' and (not a.relay or a.relay_percent != 50):
            p.error('A third participant and a 50 percent relay share are required')
        positions = (a.width//16)*(a.height//16)*(1+a.frames//4)
        if positions % 48 or positions < a.threshold:
            p.error('This video shape does not allow an exact three-way partition')
        if a.pair_queue and not a.core_trial and (positions%144 or not 250<=positions//3<=4096):
            p.error('Choose a shape giving 250 to 4096 positions per PC and two equal slices per core')
    if a.reserve:
        if a.reserve < 1 or '--reserve' not in sys.argv or sys.argv.count('--reserve') != 1:
            p.error('Supply --reserve followed by a positive integer')
        if __package__:
            from . import wan_video
        else:
            import wan_video
        args=sys.argv[1:]
        i=args.index('--reserve')
        del args[i:i+2]
        entry='import sys;sys.path.insert(0,sys.argv.pop(1));import wan_live;wan_live.main()'
        cmd=[sys.executable,'-B','-u','-c',entry,str(Path(__file__).resolve().parent),*args]
        with ExitStack() as stack:
            if a.mode == 'helper':
                # A non-interactive worker may have no console. Keep only the
                # supervisor's diagnostics in the job's private staging area.
                out=stack.enter_context((a.exchange/(a.job+'.log')).open('x',encoding='utf-8'))
                stack.enter_context(redirect_stdout(out))
                stack.enter_context(redirect_stderr(out))
            wan_video.guarded(cmd,argparse.Namespace(profile='anisora-v3' if a.anisora else 'fastwan', **vars(a)),dict(os.environ,
                              OMP_NUM_THREADS=str(a.threads),OMP_WAIT_POLICY='PASSIVE'))
        return
    if a.verify_files:
        expected_files = FILES
        if a.anisora:
            if __package__:
                from . import wan_video
            else:
                import wan_video
            expected_files = {f:wan_video.CHECKSUMS[f] for f in (wan_video.ANISORA,wan_video.VISION,
                                                                  wan_video.ENC,wan_video.VAE21)}
            if a.tiny_ani:
                expected_files[ANI_TINY]=ANI_TINY_HASH
        for file,expected in expected_files.items():
            with (a.models / file).open('rb') as fp:
                if hashlib.file_digest(fp,'sha256').hexdigest()!=expected:
                    raise ValueError('Model checksum: '+file)
    start=clock()
    n=Native(a.engine_dir,a.threads,worker_only=a.mode in ('worker','helper'),
             layout=ANI_LAYOUT if a.anisora else FAST_LAYOUT)
    if a.ffn_workspace or a.stream_rows:
        n.enable_workspace()
    with ExitStack() as stack:
        projector = None
        if a.pair_queue:
            if __package__:
                from .wan_cores import queued_executor
            else:
                from wan_cores import queued_executor
            projector = queued_executor(n,stack,a.pair_queue)
        execute_job(a,n,projector,start)


def execute_job(a,n,projector,start):
    if a.attention_trial:
        if __package__:
            from .wan_attention import run
        else:
            from wan_attention import run
        run(a,n)
        return
    if a.core_trial:
        if __package__:
            from .wan_cores import run
        else:
            from wan_cores import run
        run(a,n,projector)
        return
    if a.mode == 'helper':
        helper(a,projector or n)
        return
    if a.mode == 'worker':
        peer_worker(a,projector or n)
        return
    trim = None
    if a.trim_after_sampling:
        trim = api(c.WinDLL('kernel32',use_last_error=True),'K32EmptyWorkingSet',I,P)
    def logging(level, line, user):
        text=line.decode(errors='replace').strip()
        if trim and text.startswith('sample completed in '):
            # -1 is the Windows pseudo-handle for this renderer only.
            log(trimmed_before_decode=bool(trim(-1)))
        if a.dry or any(x in text for x in ('completed in','sampling started','Dry run','dry run','ggml_assert','TAE','taesd','s/it')) or level >= 3:
            print(text.replace(str(a.models),'Models')[:250],flush=True)
    cb=c.CFUNCTYPE(None,I,CS,P)(logging)
    api(n.sd,'sd_set_log_callback',None,P,P,B)(c.cast(cb,P),None,False)
    if a.basis_dir:
        if a.forecast_trace and len(shots(a)) != 1:
            raise ValueError('A temporal trace must come from one shot')
        if __package__:
            from .wan_basis import Probe
        else:
            from wan_basis import Probe
        probe = Probe(n, a)
        try:
            render(n,a,probe)
        finally:
            probe.pool.shutdown()
    elif a.mode=='host':
        with tempfile.TemporaryDirectory(dir=a.exchange, prefix=a.job+'-') as tmp, ExitStack() as stack:
            pair=[stack.enter_context((Path(tmp)/part).open('x+b',buffering=0)) for part in ('inputs','outputs')]
            for ch in pair:
                ch.write(bytes(8))
            runtime=Distributed(n,a,pair,projector)
            log(ready=True)
            receive(pair[1],999999,1,90)
            try:
                render(n,a,runtime)
            finally:
                runtime.finish()
                time.sleep(.3)
            if not a.dry and not runtime.calls:
                raise RuntimeError('No distributed projections were executed')
    else:
        render(n,a)
    log(complete=a.mode, elapsed=round(clock()-start,2))


if __name__ == '__main__':
    main()
