import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy is optional for the renderer')
class ForecastTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from research import wan_forecast
        self.f=wan_forecast
        self.np=np

    def test_finite_differences_and_regression(self):
        f,np=self.f,self.np
        t=np.arange(4,dtype=np.float32)
        for key,degree in [('linear_fit',1),('quadratic_fit',2),('difference_1',1),
                           ('difference_2',2),('difference_3',3)]:
            for p in range(degree+1):
                self.assertAlmostEqual(float(f.combine((t**p)[:,None],f.COEFFICIENTS[key])[0]),
                                       float(4**p),places=5)
        self.assertAlmostEqual(float(f.kalman_weights().sum()),1.)

    def test_packed_metadata_counts(self):
        f,np=self.f,self.np
        q=np.zeros((2,2,584),np.uint8)
        q[:,1,-1]=4
        q[1,0,0]=1
        r=f.repetition(q)
        self.assertEqual(r['consecutive_rows'],1)
        self.assertEqual(r['consecutive_blocks'],3)
        self.assertEqual(r['any_previous'],1)
        self.assertEqual(r['blocks_compared'],4)

    def test_trace_rejects_incomplete_quantized_data(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            stem=Path(directory)/'s00-b05'
            self.np.zeros((48,24064),dtype='<f4').tofile(stem.with_suffix('.bin'))
            q8=stem.with_suffix('.q8')
            q8.write_bytes(bytes(48*5840-1))
            with self.assertRaisesRegex(ValueError,'Incomplete Q8_K data'):
                self.f.read_trace(directory,5,1)
            q8.write_bytes(bytes(48*5840))
            x,y,z,q=self.f.read_trace(directory,5,1)
            self.assertEqual([d.shape for d in (x,y,z,q)],
                             [(1,48,n) for n in (5120,13824,5120,5840)])

    def test_gpu_projection_indices_and_digests(self):
        from research import wan_replay
        self.assertEqual(set(wan_replay.WEIGHTS),set(self.f.LAYERS))
        for slot,digest in wan_replay.WEIGHTS.values():
            self.assertGreater(slot,0)
            self.assertEqual(len(bytes.fromhex(digest)),32)
        self.assertEqual(len(set(wan_replay.IDS)),64)
        self.assertTrue(all(0<=i<wan_replay.M for i in wan_replay.IDS))

    def test_gate_can_miss_error(self):
        f,np=self.f,self.np
        x=np.ones((8,8,12),dtype=np.float32)
        y=np.ones((8,8,256),dtype=np.float32)
        y[5,1,1]=10
        before=y.copy()
        fit=f.fit_temporal(y[:5])
        case=f.check_step(x,y,5,fit)
        summary=f.summarize([case])
        self.assertEqual(summary['reuse']['exact'],3)
        self.assertEqual(summary['pilot_select']['gates'][.01]['accepted'],4)
        self.assertEqual(summary['pilot_select']['gates'][.01]['above_limit'],1)
        np.testing.assert_array_equal(y,before)

    def test_future_does_not_influence_estimates(self):
        f,np=self.f,self.np
        rng=np.random.default_rng(53)
        x=rng.normal(size=(8,8,16)).astype(np.float32)
        y=rng.normal(size=(8,8,256)).astype(np.float32)
        model=f.fit_temporal(y[:5])
        first=f.check_step(x,y,5,model)[0]
        y[6:]*=100
        x[6:]=0
        other=f.check_step(x,y,5,model)[0]
        for key in first:
            np.testing.assert_array_equal(first[key]['error'],other[key]['error'])
        for key in ('reuse','neural','input_projection','kalman','trained_linear'):
            self.assertTrue(np.all(first['offline_bound']['error'] <= first[key]['error']+1e-6))
        with self.assertRaises(ValueError):
            f.check_step(x,y,4,model)
        with self.assertRaises(ValueError):
            f.fit_temporal(y)

    def test_holdout_channels_and_positions(self):
        f,np=self.f,self.np
        series=np.random.default_rng(73).normal(size=(5,8,256)).astype(np.float32)
        p1,params=f.fit_temporal(series)
        series[:,1::2]+=100
        p2,other=f.fit_temporal(series)
        for a,b in zip([p1,*params],[p2,*other]):
            np.testing.assert_array_equal(a,b)

    def test_replay_uses_own_output_and_recomputes_rejected_rows(self):
        from research import wan_replay as replay
        np=self.np
        ids=np.array([0,2])
        events=[]
        def op(x,pilot=False):
            events.append((len(x),pilot))
            return x[:,ids].copy() if pilot else x.copy()
        x=np.ones((3,2,4),np.float32)
        x[1,0,1]=9
        x[1,1,:]=5
        x[2,0,1]=6
        x[2,1,:]=5
        before=x.copy()
        out,mask=replay.replay(op,x,.01,ids)
        self.assertEqual(events,[(2,False),(2,True),(1,False),(2,True)])
        self.assertEqual(out[-1][0,1],1)
        self.assertEqual(out[-1][1,1],5)
        stats=replay.assess(x,out,mask,.01,ids)
        self.assertEqual(stats['kept'],3)
        self.assertEqual(stats['over_limit'],2)
        np.testing.assert_array_equal(x,before)

    def test_replay_pilot_replaces_observed_columns(self):
        from research import wan_replay as replay
        np=self.np
        ids=np.array([0])
        def op(x,pilot=False):
            return x[:,ids].copy() if pilot else x.copy()
        x=np.array([[[10,4]],[[11,6]],[[25,9]]],np.float32)
        ref, _=replay.replay(op,x,None,ids)
        out,mask=replay.replay(op,x,.1,ids)
        np.testing.assert_array_equal(out[1],[[11,4]])
        np.testing.assert_array_equal(out[2],x[2])
        out[2][0,1]+=1
        with self.assertRaises(ArithmeticError):
            replay.assess(ref,out,mask,.1,ids)

    def test_anchor_rejects_small_changes_that_accumulate(self):
        from research import wan_replay as replay
        np=self.np
        ids=np.array([0])
        def op(x,pilot=False):
            return x[:,ids].copy() if pilot else x.copy()
        x=np.array([[[10,10]],[[11,11]],[[12,12]],[[13,13]]],np.float32)
        out,mask=replay.replay(op,x,.1,ids)
        control,other=replay.replay(op,x,.1,ids,anchored=False)
        self.assertEqual([int(m[0]) for m in mask],[0,1,0,1])
        self.assertEqual([int(m[0]) for m in other],[0,1,1,1])
        self.assertEqual(out[-1][0,1],12)
        self.assertEqual(control[-1][0,1],10)

    def test_whole_ffn_gate_separates_probe_and_answer(self):
        from research import wan_replay_ffn as ffn
        np=self.np
        probes=np.array([[[10],[1]],[[11],[2]],[[12],[2]]],np.float32)
        truth=np.array([[[1,1],[2,2]],[[2,2],[3,3]],[[4,4],[3,3]]],np.float32)
        def full(i,ids):
            return truth[i] if ids is None else truth[i,ids]
        predicted,masks=ffn.replay([2]*3,full,lambda i: probes[i],.1)
        np.testing.assert_array_equal(predicted[1],[[1,1],[3,3]])
        np.testing.assert_array_equal(predicted[2],truth[2])
        stats=ffn.scores(truth,predicted,masks,.1)
        self.assertEqual((stats['kept'],stats['above']),(2,1))
        baseline,_=ffn.replay([2]*3,full,lambda i:self.fail('unneeded pilot'),None)
        np.testing.assert_array_equal(baseline,truth)
