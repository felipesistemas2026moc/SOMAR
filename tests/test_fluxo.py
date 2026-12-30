"""Regras de particionamento e escalonamento. Sem SSH, senhas ou pesos."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gestor"))
from fluxo import MODELOS, entrada, rodada, validar, particao
import struct


def pc(fim, **kw):
    return dict(modelo="/modelos/qwen.gguf",threads=2,fim=fim,**kw)


class Simulado:
    def __init__(self,final):
        self.final=final
        self.dim=SimpleNamespace(vocab=151936)
        self.pos={}
        self.grupos=[]

    def calcular(self,lugares,data,emitir,otimizar):
        for s,p in lugares:
            if p!=self.pos.get(s,0):
                raise ValueError((s,p))
            self.pos[s]=p+1
        self.grupos.append(otimizar)
        if self.final and emitir:
            ids=struct.unpack('<%di'%len(lugares),data)
            data=struct.pack('<%di'%len(lugares),*(v+1 for v in ids))
        return data,1000


class Fluxo(unittest.TestCase):
    def test_cortes(self):
        for k,dim in MODELOS.items():
            arq,q,n,c=validar(dict(arquitetura=k,estagios=[pc(5),pc(13),pc(dim.camadas)]))
            self.assertEqual([v['inicio'] for v in c],[0,5,13])
            self.assertEqual(arq,dim)
        for pontos in [[4,4,24],[7,6,24],[8,9],[24,25],[0,24]]:
            with self.assertRaises(ValueError):
                validar(dict(estagios=[pc(v) for v in pontos]))

    def test_grupos(self):
        self.assertEqual(particao('inteiro',8),[8])
        self.assertEqual(particao([7,1],8),[7,1])
        self.assertIsNone(particao('auto',8))
        for ruim in [[0,8],[7],[4,5],[True,7],[],"8"]:
            with self.assertRaises(ValueError):
                particao(ruim,8)

    def test_controles(self):
        for k,v in [('consultas',33),('tokens',65),('bloco',33),('segredo','x'),('arquitetura','MoE')]:
            with self.assertRaises(ValueError):
                validar(dict(estagios=[pc(24)],**{k:v}))
        for valor in ['-o','x;who','x y','x&y']:
            with self.assertRaises(ValueError):
                validar(dict(estagios=[pc(24,ssh=valor,programa='/app/TrioIA')]))
        with self.assertRaises(ValueError):
            validar(dict(estagios=[pc(24,senha="teste")]))

    def test_winrm(self):
        no=pc(12,winrm='servidor',programa=r'C:\Trio IA\TrioIA.exe')
        no['modelo']=r'C:\Modelos\Qwen.gguf'
        validar(dict(estagios=[no,pc(24)]))
        for campo,v in [('programa',r'C:\outro.exe'),('winrm','-flag'),('usuario','-teste'),('ssh','linux')]:
            with self.assertRaises(ValueError):
                validar(dict(estagios=[{**no,campo:v},pc(24)]))

    def test_mascara_e_ordem(self):
        perguntas=[[1],[2,3],[4,5,6,7,8],[9,10],[1,3,5,7]]
        for bloco in (1,4,8):
            lotes=entrada(perguntas,bloco)
            self.assertTrue(all(len(b) in (1,bloco) for b in lotes))
            self.assertEqual(sum(lotes,[]),[(s,i) for s,q in enumerate(perguntas) for i in range(len(q)-1)])

    def test_retorno_e_dependencias(self):
        for n in [1,2,3,5]:
            for modo in [False,True]:
                for grupos in [False,True]:
                    ps=[Simulado(i==n-1) for i in range(n)]
                    qs=[[i]*((i%5)+1) for i in range(17)]
                    saidas,m=rodada(ps,qs,8,4,modo,grupos)
                    self.assertEqual(saidas,[list(range(i+1,i+5)) for i in range(17)])
                    self.assertEqual(m['tokens'],68)
                    self.assertTrue(all(set(p.grupos)=={grupos} for p in ps))
                    self.assertEqual(len(set(m['chamadas'])),1)

    def test_parada_individual(self):
        v=SimpleNamespace(vocab=None,eos=lambda _,x:x==2)
        out,m=rodada([Simulado(False),Simulado(True)],[[1],[10],[0],[3]],4,4,True,True,v)
        self.assertEqual(out,[[2],[11,12,13,14],[1,2],[4,5,6,7]])
        self.assertEqual(m['tokens'],11)


if __name__=='__main__':
    unittest.main()
