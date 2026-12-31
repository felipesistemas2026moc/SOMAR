"""Tests for isolated Wan jobs, independent of model weights and the network."""
import contextlib
import ctypes
import hashlib
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from research import wan_attention, wan_basis, wan_cores, wan_linux, wan_live, wan_matrix, wan_split, wan_video as wan
from research.wan_stream import project_stream, reply


class StreamTest(unittest.TestCase):
    def test_sequence_only_published_after_complete_output(self):
        import struct
        def write(up,x,y,k,m,count,bias,down):
            ctypes.memmove(y,x,4*count)
        dev=SimpleNamespace(project=write)
        dst=io.BytesIO(bytes(16))
        payload=bytes(range(20))
        reply(io.BytesIO(payload),dst,23,dev,0,0,0,5,1,2,4,2)
        self.assertEqual(struct.unpack('<Q',dst.getvalue()[:8])[0],23)
        self.assertEqual(dst.getvalue()[16:],payload)
        with self.assertRaises(OSError):
            reply(io.BytesIO(payload[:-1]),dst,24,dev,0,0,0,5,1,2,4,2)
        self.assertEqual(struct.unpack('<Q',dst.getvalue()[:8])[0],23)

    def test_order_short_io_and_tail(self):
        class Short(io.BytesIO):
            def readinto(self,view):
                return super().readinto(view[:2])
            def write(self,data):
                return super().write(data[:3])
        for mode in (True,False):
            x,y=bytearray(22),bytearray(11)
            dst=Short()
            calls=[]
            def compute(i,length):
                calls.append((i,length))
                y[i:i+length]=x[2*i:2*(i+length):2]
            project_stream(Short(bytes(range(22))),dst,x,y,11,4,compute,overlap=mode)
            self.assertEqual(dst.getvalue(),bytes(range(0,22,2)))
            self.assertEqual(calls,[(0,4),(4,4),(8,3)])

    def test_invalid_io(self):
        for mode in (True,False):
            buf=bytearray(8)
            with self.assertRaises(ValueError):
                project_stream(io.BytesIO(),io.BytesIO(),buf,buf,4,2,None,overlap=mode)
            with self.assertRaises(OSError):
                project_stream(io.BytesIO(),io.BytesIO(),buf,bytearray(4),4,2,None,overlap=mode)


class BasisTest(unittest.TestCase):
    def test_video_grid_sampling(self):
        rows=wan_basis.sample_rows(1152,144)
        self.assertEqual(len(set(rows)),128)
        self.assertEqual(rows[:3],[0,9,18])
        self.assertEqual(rows[-1],1143)
        for batch,spatial in ((512,144),(1,1),(256,256)):
            with self.assertRaises(ValueError):
                wan_basis.sample_rows(batch,spatial)

    def test_known_subspaces(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('Offline analysis uses NumPy')
        x=np.arange(1,33,dtype=float)[:,None] * np.array([[1.,2.,3.]])
        y=x@np.array([[1.,2.],[5.,6.],[0.,3.]])
        result=wan_basis.spectrum(x,y,np.eye(32))
        self.assertEqual(result['rank_0.01'],1)
        self.assertLess(result['linear'][1],1e-6)
        self.assertAlmostEqual(result['ffn'][16],.5**.5,places=6)
        e=np.eye(32)
        result=wan_basis.spectrum(e,e,e)
        self.assertEqual(result['rank_0.01'],32)
        self.assertEqual(wan_basis.best_rank(e,.01),32)
        self.assertEqual(wan_basis.best_rank(x,.01),1)
        self.assertEqual(wan_basis.best_rank(e*0,.01),0)
        self.assertLess(wan_basis.pilot(x,np.tile(y,(1,20)),1,columns=8)['linear'],1e-6)
        with self.assertRaises(ValueError):
            wan_basis.pilot(x,e,32,columns=16)
        self.assertAlmostEqual(result['linear'][16],.5**.5,places=6)
        with self.assertRaises(ValueError):
            wan_basis.spectrum(e*0,e,e)

    def test_pairing_preserves_identical_rows_and_detects_motion_loss(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('Offline analysis uses NumPy')
        x=np.tile(np.eye(16),(2,1))
        self.assertEqual(wan_basis.paired(x,x,0),dict(saved=16,linear=0.,temporal=None))
        x[16:]*=1.02
        self.assertEqual(wan_basis.paired(x,x,.001)['saved'],0)
        self.assertEqual(wan_basis.paired(x,x,.1)['temporal'],1.)
        self.assertLess(wan_basis.motion_test(x,x,16)['temporal'],1e-6)
        with self.assertRaises(ValueError):
            wan_basis.paired(x[:-1],x[:-1],1.)
        with self.assertRaises(ValueError):
            wan_basis.motion_test(x,x,33)


class LiveProjection(unittest.TestCase):
    def test_linux_transport_preserves_chunked_streams(self):
        class Short(io.BytesIO):
            def readinto(self,view):
                return super().readinto(view[:7])
            def write(self,data):
                return super().write(data[:13])
        buf=Short()
        raw=bytes(range(256))*100
        wan_linux.write_all(buf,memoryview(raw)[:103],raw[103:])
        buf.seek(0)
        self.assertEqual(wan_linux.read_exact(buf,len(raw)),raw)
        with self.assertRaises(EOFError):
            wan_linux.read_exact(buf,1)

    def test_diagnostic_preserves_exact_comparison(self):
        import struct
        x=struct.pack('<ff',3.,4.)
        self.assertEqual(wan_attention.differences(x,x),dict(changed=0))
        e=wan_attention.differences(struct.pack('<ff',3.,4.5),x)
        self.assertEqual(e['changed'],1)
        self.assertAlmostEqual(e['relative_l2'],.1)
        self.assertEqual(e['max_abs'],.5)
        with self.assertRaises(ValueError):
            wan_attention.differences(x,b'')

    def test_full_attention_three_shards(self):
        self.assertEqual(wan_attention.schedule(SimpleNamespace(attention_confirm=True)),('both',)*4)
        self.assertEqual(len(wan_attention.schedule(SimpleNamespace(attention_confirm=False))),16)
        with mock.patch.object(wan_attention,'KV',4):
            keys,values=wan_attention.combine_kv([b'aabb',b'ccdd',b'eeff'])
            self.assertEqual((keys,values),(b'aaccee',b'bbddff'))
            mixed=memoryview(b'ccddeeff')
            self.assertEqual(wan_attention.combine_kv([b'aabb',mixed[:4],mixed[4:]]),(keys,values))
            for invalid in [[b'aabb']*2,[b'aabb',b'ccdd',b'ee']]:
                with self.assertRaises(ValueError):
                    wan_attention.combine_kv(invalid)
        self.assertEqual(wan_attention.PART*3,2160)
        self.assertEqual(wan_attention.HEADS*wan_attention.D,wan_live.ANI_LAYOUT.width)
        self.assertEqual(wan_attention.KV,720*5120*2*2)
        self.assertEqual(wan_attention.SIZES[0],2*wan_live.length(5120,5120,12))
        self.assertEqual(wan_attention.SIZES[1],wan_live.length(5120,5120,14))
        self.assertEqual(set(map(wan_attention.mode_flags,wan_attention.MODES)),
                         {(False,False),(True,False),(False,True),(True,True)})
        with self.assertRaises(ValueError):
            wan_attention.mode_flags('invalid')

    def test_attention_is_separate_from_rendering(self):
        cmd = ['wan_live','host','--engine-dir','.','--exchange','.',
               '--job','b'*32,'--models','.','--anisora','--equal-thirds',
               '--width','256','--height','144','--frames','57','--attention-trial']
        with mock.patch.object(wan_live,'Native') as native,contextlib.redirect_stderr(io.StringIO()):
            for extra in (['--pair-queue','direct'],['--ffn-workspace'],['--core-trial'],['--dry']):
                with mock.patch('sys.argv',cmd+extra),self.assertRaises(SystemExit):
                    wan_live.main()
            native.assert_not_called()
            with mock.patch('sys.argv',cmd), mock.patch.object(wan_live,'execute_job') as run:
                wan_live.main()
                self.assertTrue(run.call_args.args[0].attention_trial)

    def test_scratch_reuses_aligned_memory_and_grows(self):
        area = wan_live.FFNWorkspace()
        with self.assertRaises(ValueError):
            area.reserve(0)
        first = area.reserve(71)
        self.assertEqual(first%64,0)
        ctypes.memset(first,123,71*4)
        self.assertEqual(area.reserve(71),first)
        self.assertEqual(area.reserve(64),first)
        self.assertEqual(ctypes.string_at(first,71*4),bytes([123])*(71*4))
        second = area.reserve(211)
        self.assertEqual(second%64,0)
        self.assertLessEqual(second+211*4,ctypes.addressof(area.buffer)+len(area.buffer))
        self.assertNotEqual(wan_live.FFNWorkspace().reserve(211),second)

    def test_scratch_trial_keeps_native_and_memory_policy_separate(self):
        order = wan_cores.WORKSPACE_MODES
        for host in [False,True]:
            tags = []
            class Dummy:
                workspace = False
                def enable_workspace(self):
                    self.workspace = True
                def project(self,*args):
                    tags.append((False,self.workspace))
            def pinned(dev,stack,policy):
                self.assertEqual(policy,'direct')
                return SimpleNamespace(project=lambda *args:tags.append((True,dev.workspace)))
            with mock.patch.object(wan_cores,'physical_masks',return_value=[3,12,48,192]), \
                    mock.patch.object(wan_cores,'queued_executor',pinned):
                device = wan_cores.WorkspaceTrial(Dummy(),None,order,host)
                for _ in order:
                    device.project(1,2,3,4,5,720,6,7)
                self.assertEqual(tags,[(False,False),(False,True),(host,False),(host,True)])

    def test_workspace_rejects_unverified_or_mixed_flags(self):
        base = ['wan_live','host','--engine-dir','.','--exchange','.',
                '--job','a'*32,'--models','.','--anisora','--equal-thirds',
                '--width','256','--height','144','--frames','57','--storyboard','.','--dry']
        with mock.patch.object(wan_live,'Native') as native, contextlib.redirect_stderr(io.StringIO()):
            for extra in (['--scratch-trial'],['--ffn-workspace','--verify-ops','0'],
                          ['--core-trial','--scratch-trial','--pair-trial'],
                          ['--core-trial','--scratch-trial','--ffn-workspace']):
                with mock.patch('sys.argv',base+extra), self.assertRaises(SystemExit):
                    wan_live.main()
            native.assert_not_called()

    def test_pair_queues_and_smt(self):
        for masks in ([1,2,4,8,16,32],[3,12,48,192]):
            for count in (480,720):
                for mode in wan_cores.PAIRED[1:]:
                    plans = wan_cores.pair_plan(count,masks,mode=='pair_tiled')
                    result = (ctypes.c_int*count)()
                    with ThreadPoolExecutor(2) as pool:
                        for mask,plan in zip(masks,plans):
                            self.assertEqual(plan[0][0]|plan[0][1],mask)
                            self.assertEqual(len(set(plan[0])),mask.bit_count())
                            seen = [[],[]]
                            q = wan_cores.PairQueue(plan,mode,4)
                            def worker(lane):
                                def project(lo,n,dst):
                                    self.assertLessEqual(lo+n,count)
                                    seen[lane].extend(range(lo,lo+n))
                                    target = (ctypes.c_int*n).from_address(dst)
                                    target[:] = range(lo+1,lo+n+1)
                                q.consume(lane,project,ctypes.addressof(result))
                            list(pool.map(worker,(0,1)))
                            self.assertEqual(len(seen[1]),0 if mode=='pair_parked' else count//len(masks)//2)
                            self.assertEqual(len(set(seen[0]+seen[1])), count//len(masks))
                    self.assertEqual(list(result),list(range(1,count+1)))
        for args in [(21,[1,2]),(16,[3,2]),(16,[7]),(8,[0]),(0,[1])]:
            with self.assertRaises(ValueError):
                wan_cores.pair_plan(*args)

    def test_pair_abort_releases_waiter(self):
        q = wan_cores.PairQueue(((1,1),[(0,1)]),'pair_parked',4)
        import threading
        def fail(*args):
            raise ArithmeticError()
        with ThreadPoolExecutor(2) as pool:
            idle = pool.submit(q.consume,1,fail,0)
            with self.assertRaises(ArithmeticError):
                q.consume(0,fail,0)
            with self.assertRaises(threading.BrokenBarrierError):
                idle.result(timeout=2)

    def test_pair_strategy_keeps_native_control_independent(self):
        executor = object.__new__(wan_cores.Executor)
        executor.order = iter(['pair_direct','native'])
        executor.counter = 0
        executor.n = SimpleNamespace(inside=False,project=mock.Mock())
        def fail(*args):
            self.assertTrue(executor.n.inside)
            raise ArithmeticError()
        executor._dispatch = fail
        args = (1,2,3,wan_cores.K,wan_cores.M,480,4,5)
        with self.assertRaises(ArithmeticError):
            executor.project(*args)
        self.assertFalse(executor.n.inside)
        executor.project(*args)
        executor.n.project.assert_called_once_with(*args)
        with self.assertRaises(ValueError):
            wan_cores.queued_executor(None,None,'tiled')

    def test_pair_options_validate_before_initializing_engine(self):
        common = ['wan_live','host','--engine-dir','.','--exchange','.',
                  '--job','a'*32,'--models','.','--anisora','--core-trial',
                  '--equal-thirds','--replay-dir','.','--pair-queue','buffer']
        with mock.patch.object(wan_live,'Native') as native, contextlib.redirect_stderr(io.StringIO()):
            for extra in (['--pair-trial'],['--verify-ops','0']):
                with mock.patch('sys.argv',common+extra),self.assertRaises(SystemExit):
                    wan_live.main()
            native.assert_not_called()
        with mock.patch.object(wan_live,'helper') as helper:
            q = mock.Mock()
            wan_live.execute_job(SimpleNamespace(mode='helper',core_trial=False,attention_trial=False),None,q,0)
            helper.assert_called_once_with(mock.ANY,q)

    def test_250_jobs_balance_physical_cores(self):
        for cores in [4,6]:
            for count in [384,480,720]:
                groups = wan_cores.distribute(count,cores,250)
                self.assertEqual(sum(map(len,groups)),250)
                for i,g in enumerate(groups):
                    expected = list(range(i*(count//cores),(i+1)*(count//cores)))
                    for plan in [g,wan_cores.group_work(g)]:
                        self.assertEqual([k for lo,hi in plan for k in range(lo,hi)],expected)
        for args in [(479,6,250),(144,4,250),(480,6,4)]:
            with self.assertRaises(ValueError):
                wan_cores.distribute(*args)
    def test_equal_ani_positions_and_unaligned_rejection(self):
        for batch in (720,1152,2160):
            local = wan_live.equal_third(batch)
            second = wan_live.relay_cut(batch-local,50)
            self.assertEqual([local,second,batch-local-second],[batch//3]*3)
        for batch in [0,32,704,721]:
            with self.assertRaises(ValueError):
                wan_live.equal_third(batch)

    def test_anisora_block_formats_and_split_geometry(self):
        spec = wan_live.ANI_LAYOUT
        self.assertEqual(wan_live.weight_sizes(spec), (39813120,58060800))
        self.assertEqual(wan_live.length(5120, 1, spec.activation),5840)
        self.assertEqual(spec.layers, 40)
        with self.assertRaises(ValueError):
            wan_live.length(5121,1,15)
        with self.assertRaises(ValueError):
            spec.kind(3072)

    def test_ani_storyboard_only_uses_first_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp)/'shots.json'
            spec.write_text('[{"prompt":"A","seed":1}]')
            args = SimpleNamespace(storyboard=spec, anisora=True, output=Path(tmp)/'cut.mp4')
            with self.assertRaises(ValueError):
                wan_live.shots(args)
            ref = spec.with_name('start1.png')
            ref.write_bytes(b'fixture')
            self.assertEqual(wan_live.shots(args)[0].anchors, {b'init_image':ref})
            args.end_frame=True
            with self.assertRaises(ValueError):
                wan_live.shots(args)
            end=spec.with_name('end1.png')
            end.write_bytes(b'fixture')
            self.assertEqual(wan_live.shots(args)[0].anchors[b'end_image'],end)

    def test_storyboard_validated_before_first_shot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = root/'shots.json'
            spec.write_text('[{"prompt":"A","seed":1},{"prompt":"B","seed":2}]')
            a = SimpleNamespace(storyboard=spec, output=root/'cut.mp4', width=64, height=96)
            for name in ['01-in', '01-out', '02-in', '02-out']:
                (root/(name+'.rgb')).write_bytes(bytes(64*96*3))
            one, two = wan_live.shots(a)
            self.assertEqual(one.output.name, 'cut-01.mp4')
            self.assertEqual(two.anchors[b'end_image'], root/'02-out.rgb')
            self.assertEqual(two.seed, 2)
            two.output.touch()
            with self.assertRaises(FileExistsError):
                wan_live.shots(a)
            (root/'02-out.rgb').write_bytes(b'x')
            with self.assertRaises(ValueError):
                wan_live.shots(a)

    def test_only_one_frame_trimmed_per_conditioned_shot(self):
        a = SimpleNamespace(anchors={b'init_image': True}, width=64, height=64,
                            ffmpeg='ffmpeg', output='shot.mp4', threads=4)
        size = 64*64*3
        data = ctypes.create_string_buffer(b'x'*size + b'y'*size*56)
        with mock.patch.object(wan_live.subprocess, 'Popen') as popen, \
                contextlib.redirect_stdout(io.StringIO()):
            proc = popen.return_value.__enter__.return_value
            proc.wait.return_value = 0
            wan_live.encode(a, ctypes.addressof(data), size*57)
            proc.stdin.write.assert_called_once_with(b'y'*size*56)

    def test_relay_allocates_unique_complete_positions(self):
        self.assertEqual(wan_live.relay_cut(3456, 48), 1792)
        for total in [32, 33, 512, 3456]:
            for ratio in [1, 30, 48, 99]:
                cut = wan_live.relay_cut(total, ratio)
                self.assertTrue(16 <= cut <= total - 16)
                self.assertEqual(cut % 16, 0)
        for bad in [(31, 50), (256, 0), (256, 100)]:
            with self.assertRaises(ValueError):
                wan_live.relay_cut(*bad)

    def test_q8_sizes_and_truncation(self):
        self.assertEqual(wan_live.FFN_WEIGHT_BYTES, 46792704)
        with self.assertRaises(IOError):
            wan_live.exact_read(io.BytesIO(b'x'), 2)
        with self.assertRaises(ValueError):
            wan_live.ranges_for_fastwan(io.BytesIO(b'bad!'))
        with self.assertRaises(ValueError):
            wan_live.read_matrix(io.BytesIO(bytes(1)), ('w', 0, 32, 1))

    def test_two_rounds_send_weights_only_once_and_preserve_order(self):
        # A tiny deterministic stand-in for GEMM exercises the real framing,
        # cache hits, return sizes, sequencing and shutdown without a network.
        class Project:
            def project(self, w, x, ptr, k, m, columns, bias, down):
                stride = wan_live.length(k, 1)
                for i in range(columns):
                    ctypes.memset(ptr+i*k*4, x[i*stride], k*4)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                wan_live, 'FFN_WEIGHT_BYTES', 64), ThreadPoolExecutor(1) as pool:
            args = SimpleNamespace(exchange=Path(tmp), relay=Path(tmp), job='d'*32,
                                   relay_percent=48)
            remote = pool.submit(wan_live.helper, args, Project())
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                peer = wan_live.Relay(args, stack)
                weights = (b'w'*64, b'y'*64)
                digests = tuple(hashlib.sha256(w).digest() for w in weights)
                k = wan_live.FFN_WIDTH
                out = ctypes.create_string_buffer(k*64*4)
                traffic = []
                try:
                    dummy = (b'b'*64,b'r'*64)
                    signature = tuple(hashlib.sha256(w).digest() for w in dummy)
                    peer.preload(signature,*dummy)
                    peer.preload(signature,*dummy)
                    self.assertEqual((peer.calls,peer.prefetched),(0,1))
                    for seed in [1,2]:
                        start = peer.wire
                        x = b''.join(bytes([seed+i])*wan_live.length(k,1) for i in range(64))
                        peer.compute(Project(), x, *weights, bytes(wan_live.FFN_HIDDEN*4),
                                     digests, 64, out)
                        traffic.append(peer.wire-start)
                        self.assertEqual(out.raw, b''.join(bytes([seed+i])*k*4 for i in range(64)))
                finally:
                    peer.finish()
                remote.result(timeout=5)
                self.assertEqual(traffic[0] - traffic[1], 128)
                self.assertEqual(list(Path(tmp).iterdir()), [])


class SplitProjection(unittest.TestCase):
    def test_cpu_selection_never_expands_permissions(self):
        self.assertEqual(wan_split.core_mask([1, 3], 15), 10)
        for invalid in ([], [-1], [0, 0], [4], [64]):
            with self.assertRaises(ValueError):
                wan_split.core_mask(invalid, 15)

    def test_three_exclusive_ranges_cover_one_product(self):
        ranges = wan_split.spans(13824, [1, 1, 1])
        self.assertEqual(ranges, [(0, 4608), (4608, 9216), (9216, 13824)])
        self.assertEqual(wan_split.spans(13824, [3, 1]), [(0, 10368), (10368, 13824)])
        for bad in ([1], [0, 1], [-1, 1], [1, 99999]):
            with self.assertRaises(ValueError):
                wan_split.spans(13824, bad)

    def test_reassemble_positions_in_the_original_order(self):
        source = bytes(range(192)) * 2
        ranges = wan_split.spans(48, [1, 1, 1])
        parts = [b"".join(source[k + 4 * lo:k + 4 * hi] for k in (0, 192))
                 for lo, hi in ranges]
        self.assertEqual(wan_split.merge(parts, ranges, 48, 2), source)
        with self.assertRaises(ValueError):
            wan_split.merge(parts[:2], ranges[:2], 48, 2)
        with self.assertRaises(ValueError):
            wan_split.merge(parts, [ranges[0], ranges[0], ranges[2]], 48, 2)
        with self.assertRaises(ValueError):
            wan_split.merge([parts[0][:-1]] + parts[1:], ranges, 48, 2)

    def test_persistent_channel_rejects_stale_sequence_and_short_payload(self):
        stream = io.BytesIO()
        wan_split.send(stream, 1, b"test")
        self.assertEqual(wan_split.receive(stream, 1, 4), b"test")
        with self.assertRaises(TimeoutError):
            wan_split.receive(stream, 2, 4, timeout=0.005)
        with self.assertRaises(ValueError):
            wan_split.receive(stream, 1, 5)
        wan_split.send(stream, 2, b"next")
        self.assertEqual(wan_split.receive(stream, 2, 4), b"next")


class VideoLab(unittest.TestCase):
    def test_wan_matrix_schedules_cover_each_vector_once(self):
        for total in (128, 256):
            for cores in (1, 4, 6, 8):
                cases = wan_matrix.scenarios(cores, total)
                self.assertEqual(len(cases), len(set(cases)))
                self.assertIn((1, total, total), cases)
                self.assertIn((cores, 1, 1), cases)
                for _, workers, jobs in cases:
                    self.assertLessEqual(workers, jobs)
                    self.assertEqual(total % jobs, 0)
                    batch = total // jobs
                    vectors = [j * batch + k for i in range(workers)
                               for j in range(i, jobs, workers) for k in range(batch)]
                    self.assertEqual(sorted(vectors), list(range(total)))

    def test_wan_matrix_rejects_wrong_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.gguf"
            file.write_bytes(b"truncated")
            for name in wan_matrix.RANGES:
                with self.assertRaisesRegex(ValueError, "verified"):
                    wan_matrix.weights(file, name)

    def test_tiles_cover_all_weight_rows(self):
        for _, rows, _ in wan_matrix.RANGES.values():
            cases = wan_matrix.scenarios(6, 256, weight_tiles=True)
            self.assertIn((1, 6, 64), cases)
            self.assertIn((1, 256, 256), cases)
            for _, workers, jobs in cases:
                self.assertLessEqual(workers, jobs)
                self.assertEqual(rows % jobs, 0)

    def args(self, profile="a14b", *more):
        return wan.parser().parse_args([
            profile, "--models", "models", "--shared", "shared",
            "--output", "result.mp4", "--engine", "sd-cli", "--prompt", "A red fish.",
            *more,
        ])

    def test_wan21_encoder_and_vae(self):
        paths = list(wan.inputs(self.args("1.3b")))
        self.assertEqual(paths[1:], [Path("shared") / wan.ENC, Path("shared") / wan.VAE21])
        self.assertIn("1.3B", paths[0].name)

    def test_five_requires_its_own_vae(self):
        a = self.args("5b")
        self.assertEqual(list(wan.inputs(a))[-1], Path("models") / wan.VAE22)
        args = wan.plan(a, "out")
        self.assertEqual(args[args.index("--fps") + 1], "24")
        self.assertNotIn("--high-noise-steps", args)

    def test_anisora_uses_wan21_vision_and_one_denoiser(self):
        with self.assertRaisesRegex(ValueError, "starting image"):
            wan.plan(self.args("anisora-v3"), "out")
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)/"sample.png"
            image.touch()
            a = self.args("anisora-v3", "--image", str(image), "--dry-run")
            self.assertEqual(list(wan.inputs(a)), [Path("models") / wan.ANISORA,
                Path("shared") / wan.ENC, Path("shared") / wan.VAE21, Path("shared") / wan.VISION])
            plan = wan.plan(a, "out")
            self.assertEqual(plan[plan.index("--clip_vision")+1], str(Path("shared")/wan.VISION))
            self.assertIn("--dry-run", plan)
            self.assertNotIn("--high-noise-diffusion-model", plan)
            self.assertNotIn("--high-noise-steps", plan)

    def test_moe_steps_are_additive(self):
        a = self.args("a14b", "--steps", "4", "--lightning", "--cfg", "1", "--shift", "5")
        args = wan.plan(a, "out")
        self.assertEqual(args[args.index("--steps") + 1], "2")
        self.assertEqual(args[args.index("--high-noise-steps") + 1], "2")
        self.assertIn("LowNoise", args[args.index("--diffusion-model") + 1])
        self.assertIn("HighNoise", args[args.index("--high-noise-diffusion-model") + 1])
        self.assertIn("|high_noise|", args[args.index("-p") + 1])
        self.assertEqual(len(list(wan.inputs(a))), 6)

    def test_image_conditioning_requires_ti2v(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "sample frame.png"
            img.touch()
            args = wan.plan(self.args("5b", "--image", str(img)), "out")
            self.assertEqual(args[args.index("-i") + 1], str(img.resolve()))
            with self.assertRaises(ValueError):
                wan.plan(self.args("a14b", "--image", str(img)), "out")

    def test_known_digests(self):
        for profile in wan.MODELS:
            for f in wan.inputs(self.args(profile, "--lightning")):
                self.assertEqual(len(bytes.fromhex(wan.CHECKSUMS[f.name])), 32)

    def test_bad_settings(self):
        for args in (("5b", "--width", "272"), ("a14b", "--frames", "12"),
                     ("a14b", "--high", "14"), ("1.3b", "--lightning"),
                     ("a14b", "--lightning"), ("a14b", "--prompt", "<lora:test:1>")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                wan.plan(self.args(*args), "out")

    def test_do_not_overwrite_an_existing_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actual.mp4"
            path.write_bytes(b"old")
            with self.assertRaises(ValueError):
                wan.run(self.args("5b", "--output", str(path)))
            self.assertEqual(path.read_bytes(), b"old")

    def test_incomplete_frames_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                wan.encode(self.args(), Path(tmp), "ignored")

    def test_memory_reserve_before_launch(self):
        with mock.patch.object(wan, "free_mib", return_value=500), \
                mock.patch.object(wan.subprocess, "Popen") as popen:
            with self.assertRaises(MemoryError):
                wan.guarded(["dummy"], self.args(), {})
            popen.assert_not_called()

    def test_memory_shortage_stops_only_the_worker(self):
        with mock.patch.object(wan, "free_mib", side_effect=[4096, 500]), \
                mock.patch.object(wan.subprocess, "Popen") as popen, \
                contextlib.redirect_stdout(io.StringIO()) as log:
            child = popen.return_value
            child.poll.return_value = None
            with self.assertRaises(MemoryError):
                wan.guarded(["dummy"], self.args(), {})
            child.kill.assert_called_once_with()
            child.wait.assert_called_once_with()
        self.assertIn("min_available_mib=500", log.getvalue())

    def test_quota_failure_leaves_no_worker_running(self):
        with mock.patch.object(wan, "free_mib", return_value=4096), \
                mock.patch.object(wan.subprocess, "Popen") as popen, \
                mock.patch.object(wan, "bound_resident_memory", side_effect=OSError) as bound, \
                contextlib.redirect_stdout(io.StringIO()):
            child = popen.return_value
            child.poll.return_value = None
            with self.assertRaises(OSError):
                wan.guarded(["dummy"], self.args("a14b", "--ws-mib", "2030"), {})
            bound.assert_called_once_with(child, 2030)
            child.kill.assert_called_once_with()
            child.wait.assert_called_once_with()

    def test_missing_required_thermal_sensor_does_not_start_job(self):
        with mock.patch.object(Path, "glob", return_value=iter(())), \
                mock.patch.object(wan.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "k10temp"):
                wan.guarded(["dummy"], self.args("a14b", "--require-thermal"), {})
            popen.assert_not_called()
