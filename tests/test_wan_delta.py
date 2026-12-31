import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'),'NumPy required')
class DeltaTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from research import wan_delta as d
        self.np=np
        self.d=d

    def test_selection_only_uses_prefix_and_keeps_groups_whole(self):
        np,d=self.np,self.d
        y=np.ones((4,2,d.M),np.float32)
        y[2,0,6*d.GROUP:7*d.GROUP]=8
        bias=np.zeros(d.M,np.float32)
        selected,other=d.select_channels(y,bias,1)
        self.assertEqual(list(selected),[6])
        self.assertEqual(set(selected)|set(other),set(range(54)))
        selected,other=d.select_channels(y,bias,1,neurons=True)
        self.assertEqual(list(selected),list(range(6*256,7*256)))
        self.assertEqual(len(other),d.M-256)
        for count in [0,54]:
            with self.assertRaises(ValueError):
                d.select_channels(y,bias,count)
        with self.assertRaises(ValueError):
            d.select_channels(y[:3],bias,2)

    def test_spatial_group_stays_within_frame(self):
        np,d=self.np,self.d
        x=np.tile(np.eye(16,dtype=np.float32),(4,3,1))
        z=np.tile(np.arange(48,dtype=np.float32)[None,:,None],(4,1,1))
        order=np.arange(48).reshape(3,16)[:,::-1].reshape(-1)
        y=d.spatial_projection(x,z,x[0,order])
        np.testing.assert_allclose(y[:,0],order,atol=.001)

    def test_attention_chunks_match_dense_with_extreme_logits(self):
        from research.wan_online_attention import attention
        np=self.np
        rng=np.random.default_rng(7357)
        q,k,v=[rng.standard_normal((n,16),dtype=np.float32) for n in (12,29,29)]
        for scale in (1,50):
            baseline=attention(q*scale,k,v,1)
            for parts in [3,7,29]:
                result=attention(q*scale,k,v,parts)
                np.testing.assert_allclose(result,baseline,atol=2e-5)
        with self.assertRaises(ValueError):
            attention(q,k,v,30)

    def test_refresh_counts_and_additive_split(self):
        np,d=self.np,self.d
        class Matrix:
            full=54
            def partition(self,ids):
                return len(ids)
            def product(self,group,step):
                return np.full((2,d.K),group*(1+step),np.float32)
        x=np.arange(1,9,dtype=np.float32)[:,None,None]*np.ones((8,2,8),np.float32)
        stats=d.trajectory(Matrix(),x,27,1)['stats']
        self.assertEqual(stats['split']['l2'],0)
        self.assertGreater(stats['refresh']['l2'],0)
        self.assertLess(stats['predict']['l2'],.01)

    def test_replay_gate_never_chains_forecasts(self):
        np,d=self.np,self.d
        class Matrix:
            full=54
            def product(self,group,step):
                return np.full((2,d.K),step+1,np.float32)
        x=np.arange(1,9,dtype=np.float32)[:,None,None]*np.ones((8,2,8),np.float32)
        stats=d.gated(Matrix(),x,1)
        self.assertEqual(stats['0.05']['skipped'],[2,4,6])
        self.assertLess(stats['0.05']['l2'],.01)
        x=np.repeat(np.eye(8,dtype=np.float32)[:,None],2,axis=1)
        stats=d.gated(Matrix(),x,1)
        self.assertEqual(stats['0.15']['skipped'],[])
        self.assertEqual(stats['0.15']['l2'],0)

    def test_recursive_forecast_uses_no_future_inputs(self):
        np=self.np
        from research.wan_forecast import rollout
        y=np.ones((8,8,32),np.float32)
        y[5]=4
        y[6]=2
        r=rollout(y)
        self.assertEqual(r['reuse'],[.75,.5,0.])
        y[5]=10
        new=rollout(y)
        for method in r:
            self.assertEqual(r[method][1:],new[method][1:])

    def test_precision_budget_is_in_percent(self):
        from research.wan_precision import select_mode
        k=self.d.K
        pilot={(0,k):(.1,0.),(2,k):(.08,.02),(3,k):(.04,.9)}
        self.assertEqual(select_mode(pilot,.05),(2,k))
        self.assertEqual(select_mode(pilot,0),(0,k))
        self.assertEqual(select_mode(pilot,1),(3,k))
        with self.assertRaises(ValueError):
            select_mode(pilot,-.5)
