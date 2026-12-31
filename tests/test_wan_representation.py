import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy required')
class RepresentationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from research import wan_representation as rep
        self.np, self.rep = np, rep
        self.rng = np.random.default_rng(7357)

    def test_factorized_update_matches_dense_ridge(self):
        np, r = self.np, self.rep
        x = self.rng.standard_normal((4,5,8), dtype=np.float32)
        y = self.rng.standard_normal((4,5,6), dtype=np.float32)
        left, right = r.fit_skip(x, y)
        dx = (x[:-1]-x[-1]).reshape(-1,8).astype(np.float64)
        dy = (y[:-1]-y[-1]).reshape(-1,6)
        reg = .01*(dx*dx).sum()/len(dx)
        dense = np.linalg.solve(dx.T@dx+reg*np.eye(8), dx.T@dy)
        current = self.rng.standard_normal((5,8), dtype=np.float32)
        np.testing.assert_allclose((current@left)@right, current@dense, atol=2e-5)
        with self.assertRaises(ValueError):
            r.fit_skip(x[:3],y[:3])
        with self.assertRaises(ValueError):
            r.fit_skip(x,y,ridge=0)

    def test_constant_input_has_no_linear_correction(self):
        np, r = self.np, self.rep
        x = np.ones((4,5,8), np.float32)
        left, right = r.fit_skip(x, x)
        self.assertFalse((left@right).any())

    def test_change_matches_original_selector(self):
        np, r = self.np, self.rep
        x = np.zeros((4,2,3),np.float32)
        y = self.rng.standard_normal((4,2,r.M),dtype=np.float32)
        bias = np.zeros(r.M,np.float32)
        score = r.scores(x,y,bias,'change')
        expected, _ = r.d.select_channels(y,bias,27,neurons=True)
        np.testing.assert_array_equal(r.choose(score,27,True),expected)
        self.assertEqual(len(r.choose(score,27,False)),27)
        with self.assertRaises(ValueError):
            r.choose(score,54,True)
        with self.assertRaises(ValueError):
            r.scores(x[:3],y[:3],bias,'change')

    def test_weighted_score_and_leave_one_out(self):
        np, r = self.np, self.rep
        x = np.eye(4,dtype=np.float32)[:,None,:]
        y = np.ones((4,1,3),np.float32)
        y[0] += 1
        bias = np.zeros(3)
        weight = np.array([1,3,0])
        for method in ('weighted','residual'):
            score = r.scores(x,y,bias,method,weight)
            self.assertGreater(score[0],0)
            self.assertAlmostEqual(score[1],score[0]*3)
            self.assertEqual(score[2],0)
        with self.assertRaises(ValueError):
            r.scores(x,y,bias,'weighted')

    def test_audit_includes_change_at_the_prefix_boundary(self):
        np, r = self.np, self.rep
        y = np.zeros((8,1,2),np.float32)
        y[1:,:,0] = 1
        y[4:,:,1] = 1
        self.assertEqual(r.heldout_share(y,np.zeros(2),[0],True),
                         {'prefix':100., 'heldout':0.})

    def test_packed_indices_have_no_aliases(self):
        from research.wan_delta_gpu import neuron_ids, group_ids
        np, r = self.np, self.rep
        v = np.arange(256)
        np.testing.assert_array_equal(neuron_ids(v[::-1]),v[::-1])
        for ids in (v-1,v+r.M,v[:255],v*0,v.astype(float),v[None,:],[]):
            with self.assertRaises(ValueError):
                neuron_ids(ids)
        np.testing.assert_array_equal(group_ids([53,0]),[53,0])
        for ids in ([54],[0,0],[-1],[.2],[],[[0]]):
            with self.assertRaises(ValueError):
                group_ids(ids)

    def test_control_rejects_bad_permutation(self):
        np, r = self.np, self.rep
        class Queue:
            def finish(self):
                pass
        class Mock:
            quantized = False
            queue = Queue()
            indexed = False
            def partition(self,ids,*,layout):
                if layout not in ('host','gather','indexed'):
                    raise ValueError(layout)
                return len(ids)
            def host_partition(self,ids):
                return 1
            def neuron_partition(self,ids):
                return 2
            def product(self,part,i):
                return np.array([part*i])
        with self.assertRaises(ArithmeticError):
            r.pack_benchmark(Mock(),[1],1)
        op = Mock()
        result = r.pack_benchmark(op,np.array([1]),1,groups=True)
        self.assertFalse(op.indexed)
        self.assertEqual(result['equal_elements_per_trial'],8)

    def test_replay_keeps_future_data_out_of_selection(self):
        np, r = self.np, self.rep
        class Op:
            quantized = True
            full = 54
            raw = (None,np.zeros(r.M,np.float32))
            def partition(self,ids):
                self.ids = ids
                return len(ids)
            def product(self,part,i):
                return np.full((2,r.K),part*(i+1),np.float32)
        op = Op()
        x = np.ones((8,2,4),np.float32)
        y = self.rng.standard_normal((8,2,r.M),dtype=np.float32)
        z = np.stack([op.product(54,i) for i in range(8)])
        s = r.compare(op,x,y,z,27,'change',1)
        ids = op.ids.copy()
        y[4:] *= -30
        t = r.compare(op,x,y,z,27,'change',1)
        np.testing.assert_array_equal(ids,op.ids)
        for key in ('position','skip'):
            self.assertEqual(s['stats'][key]['l2'],t['stats'][key]['l2'])
            self.assertGreater(t['stats'][key]['prep_ms'],0)
