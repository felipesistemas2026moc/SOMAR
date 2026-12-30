import sys, json, unittest, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gestor"))
import laboratorio_telemetria as lab


def amostra(ro, n):
    return dict(host="W", clock=10*ro+n, round=ro, config=dict(cores=[0, 1, 2, 3], n=n),
                rows=[dict(tps=n+ro, g=10+n, tt=20/n, dt=160/n, pp=80, pn=8, gn=16,
                           text="sigilo", ids=[1029], sys=dict(chave="sigilo", rss=365))])


class Laboratorio(unittest.TestCase):
    def test_filtro(self):
        d = json.dumps(lab.limpar(amostra(0, 1)))
        self.assertNotIn("sigilo", d)
        self.assertNotIn("1029", d)
        self.assertIn("365", d)

    def test_rejeita(self):
        a = amostra(0, 1)
        a["rows"][0]["tt"] = float("nan")
        with self.assertRaises(ValueError):
            lab.limpar(a)
        with self.assertRaises(ValueError):
            lab.avaliar([lab.limpar(amostra(0, 1))], "W", 4, "tps")

    def test_persistencia(self):
        with tempfile.TemporaryDirectory() as d:
            raiz = Path(d)
            f = raiz / "fonte"
            f.write_text(json.dumps(amostra(0, 1)), encoding="utf-8")
            a = lab.atualizar(raiz, "a", [f, f])
            self.assertEqual(1, len(a))
            self.assertEqual(a, lab.atualizar(raiz, "a", []))
            with self.assertRaises(ValueError):
                lab.atualizar(raiz, "b", [f])
            v = amostra(0, 1)
            v["rows"][0]["g"] = 500
            f.write_text(json.dumps(v), encoding="utf-8")
            with self.assertRaises(ValueError):
                lab.atualizar(raiz, "a", [f])
            self.assertEqual(a, lab.atualizar(raiz, "a", []))

    def test_tamanho(self):
        dados = [lab.limpar(amostra(ro, n)) for ro in (0, 1) for n in range(1, 6)]
        tt, _ = lab.avaliar(dados, "W", 4, "tt")
        g, _ = lab.avaliar(dados, "W", 4, "g")
        configs = [dados[0]["config"]]
        primeiro = lab.estimar_duracao(tt, g, configs, 8, 1)[0]
        self.assertAlmostEqual(lab.estimar_duracao(tt, g, configs, 16, 1)[0], primeiro * 2)
        self.assertGreater(lab.estimar_duracao(tt, g, configs, 8, 2)[0], primeiro)
        with self.assertRaises(ValueError):
            lab.estimar_duracao(tt, dict(g, host="L"), configs, 8, 2)

    def test_ordenacao(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            fonte = p / "registros"
            fonte.write_text("\n".join(json.dumps(amostra(ro, n)) for ro in range(2)
                                       for n in range(1, 6)), encoding="utf-8")
            dados = lab.atualizar(p, "a", [fonte])
            for metrica in ("tt", "g"):
                modelo, _ = lab.avaliar(dados, "W", 4, metrica)
                lab.gravar(p / f"rede-W-{metrica}.json", dict(lote="a", modelo=modelo))
            ordem = lab.estimar_lote(p, "a", "W", 4, 256, 24)
            self.assertEqual(len(ordem), 5)
            self.assertEqual(ordem, sorted(ordem, key=lambda r: r["estimativa_ms"]))
            with self.assertRaises(ValueError):
                lab.estimar_lote(p, "b", "W", 4, 256, 24)

    def test_agrupamento(self):
        custos = {1: 9, 7: 55, 8: 104, 16: 109}
        self.assertEqual(lab.agrupar_por_tempo(custos, 8), [7, 1])
        self.assertEqual(lab.agrupar_por_tempo(custos, 17), [16, 1])
        self.assertEqual(lab.agrupar_por_tempo({2: 2, 3: 1}, 4), [2, 2])
        with self.assertRaises(ValueError):
            lab.agrupar_por_tempo({2: 2}, 3)
        with self.assertRaises(ValueError):
            lab.agrupar_por_tempo({1: 0}, 3)

    def test_independencia(self):
        dados = [lab.limpar(amostra(ro, n)) for ro in (0, 1) for n in range(1, 6)]
        modelo, res = lab.avaliar(dados, "W", 4, "tps")
        dados[-1]["amostras"][0]["tps"] = 1
        modelo2, res2 = lab.avaliar(dados, "W", 4, "tps")
        self.assertEqual(modelo, modelo2)
        self.assertNotEqual(res["melhor"], res2["melhor"])
        teste = [lab.atributos(r["config"], 4) for r in dados]
        self.assertTrue((lab.prever(modelo, teste) == lab.prever(json.loads(json.dumps(modelo)), teste)).all())


if __name__ == "__main__":
    unittest.main()
