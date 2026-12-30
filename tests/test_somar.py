"""SOMAR 0.9. Offline, no GGUF or network required."""
import sys
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gestor"))
from somar import History, Planner, choose, batches, groups, signature
from fluxo import validar, rodada
from test_fluxo import Simulado, pc


class Somar(unittest.TestCase):
    def test_widths(self):
        for width in range(1,33):
            for count in range(129):
                parts=batches(count,width)
                self.assertEqual(sum(parts),count)
                self.assertTrue(all(0<v<=width for v in parts))
        self.assertEqual(batches(63,32),[32,16,8,4,2,1])
        self.assertEqual(groups(8,6),[6,2])

    def test_paired(self):
        self.assertEqual(choose({8:[1,1,1],4:[.97,.97,.97]}),8)
        self.assertEqual(choose({8:[1,1,1],4:[.8,.8,2]}),4)
        self.assertEqual(choose({8:[1,10,10],4:[1,12,2]}),8)

    def test_policy(self):
        base=dict(bloco=32,estagios=[pc(24)])
        self.assertTrue(validar(base)[3][0]['adaptar'])
        for k in ('adaptar','historico','verificar'):
            with self.assertRaises(ValueError):
                validar(dict(base,**{k:1}))
        for bad in ({"24":{"up":[32]}},{"2":{"gate":[1,1]}},{"1":{"x":[32]}}):
            with self.assertRaises(ValueError):
                validar(dict(base,estagios=[pc(24,grupos='projecoes',camadas=bad)]))
        with self.assertRaises(ValueError):
            validar(dict(base,estagios=[pc(24,por_camada=True,grupos='inteiro')]))

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,SOMAR_HOME=d,SOMAR_HISTORY='1'):
            h=History()
            key=signature('simulado')
            h.save(key,[4,{}])
            h.close()
            h=History()
            self.assertEqual(h.read(key),[4,{}])
            self.assertIsNone(h.read(key,-1))
            h.close()
            with patch.dict(os.environ,SOMAR_HISTORY='0'):
                self.assertIsNone(History().read(key))

    @patch('somar.calibrate',return_value=[4,{}])
    def test_projection(self,measure):
        cfg=dict(threads=2,cpus=[],amostras=5,bloco=8,grupos='projecoes',
                 camadas={'1':{'gate':[6,2]}})
        m=SimpleNamespace(kinds={1:6,2:6,3:14})
        dim=SimpleNamespace(largura=8,ffn=12,sha='model')
        p=Planner(m,dim,cfg,'test',History(False))
        self.assertEqual(p.plan(1,'gate',1,8),[6,2])
        for layer,i in enumerate([1,2,3]):
            self.assertEqual(p.plan(layer,'up',i,8),[4,4])
        self.assertEqual(measure.call_count,2)
        cfg['por_camada']=True
        for layer in [0,1]:
            p.plan(layer,'up',1,8)
        self.assertEqual(measure.call_count,4)

    def test_same_tokens(self):
        questions=[list(range(1,10+i)) for i in range(7)]
        def run(n,enable):
            parts=[Simulado(False) for _ in range(n-1)]+[Simulado(True)]
            for p in parts:
                p.cfg={'adaptar':True}
            return rodada(parts,questions,32,4,enable,enable)[0]
        self.assertEqual(run(1,False),run(3,True))
