"""Laboratório offline do Trio IA. Python 3.10+ e NumPy, sem acesso à rede.

Entrada JSONL com host W ou L, round, config e rows do ensaio de threads.
Use um diretório privado diferente por par de máquinas, versão, GGUF e carga.
O lote final é reservado exclusivamente para validação, inclusive após reiniciar.
Nenhum resultado muda automaticamente a configuração do painel.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # A partição por custo da FFN só precisa da biblioteca padrão.


def numero(valor):
    if type(valor) not in (float, int) or not math.isfinite(valor) or valor < 0:
        raise ValueError("Esperada uma medida finita não negativa")
    return valor


def limpar(item):
    """Lista positiva. Nunca transportar textos, tokens, endereços ou chaves."""
    host = item["host"]
    if host not in ("W", "L") or type(item["round"]) is not int or item["round"] < 0:
        raise ValueError("Ensaio incompatível")
    c = item["config"]
    n, ids = c["n"], c["cores"]
    tb = c.get("tb", n)
    if not ids or any(type(v) is not int or v < 0 for v in ids) or len(set(ids)) != len(ids):
        raise ValueError("Afinidade inválida")
    if any(type(v) is not int or v < 1 for v in (n, tb)):
        raise ValueError("Número de threads inválido")
    registros = []
    for linha in item["rows"]:
        medidas = {k: numero(linha[k]) for k in ("tt", "dt", "g", "tps", "pp", "pn", "gn")}
        if not min(medidas["tps"], medidas["g"], medidas["tt"], medidas["gn"]) > 0:
            raise ValueError("Execução incompleta")
        medidas["eventos_ms"] = [numero(v) for v in linha.get("events", [])]
        for origem, chaves in (("sys", ("rss", "free", "pressure", "io", "busy")),
                               ("diff", ("cpu", "ctx", "major", "read"))):
            for k in chaves:
                if k in linha.get(origem, {}):
                    medidas[k] = numero(linha[origem][k])
        registros.append(medidas)
    if not registros:
        raise ValueError("Sem medidas")
    return dict(host=host, rodada=item["round"], instante=numero(item["clock"]),
                config=[n, tb, sorted(ids), int(bool(c.get("strict"))), int(bool(c.get("nopoll")))],
                amostras=registros)


def gravar(destino, dados):
    destino = Path(destino)
    destino.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destino.parent,
                                     delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(dados, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, destino)
    finally:
        tmp.unlink(missing_ok=True)


def atualizar(pasta, lote, fontes):
    """Um escritor por pasta. Reimportação da mesma medição é idempotente."""
    arquivo = pasta / "historico.json"
    banco = json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else {
        "versao": 1, "lote": lote, "ensaios": []}
    if banco["versao"] != 1 or banco["lote"] != lote:
        raise ValueError("Use uma pasta separada para outro lote")
    def chave(a):
        return a["host"], a["rodada"], a["instante"]
    registros = {chave(d): d for d in banco["ensaios"]}
    for fonte in fontes:
        with Path(fonte).open(encoding="utf-8") as f:
            for linha in f:
                a = limpar(json.loads(linha))
                if registros.setdefault(chave(a), a) != a:
                    raise ValueError("Conflito no histórico. Verifique os dados de entrada")
    banco["ensaios"] = [registros[k] for k in sorted(registros)]
    if fontes:
        gravar(arquivo, banco)
    return banco["ensaios"]


def atributos(config, fisicos):
    # Para a bancada em que o segundo irmão de i é i + fisicos.
    n, tb, ids, fixa, espera_zero = config
    if max(ids) >= 2 * fisicos:
        raise ValueError("Topologia diferente da bancada")
    p = len({i % fisicos for i in ids})
    l = len(ids)
    return [math.log(n), math.log(tb), math.log(p), math.log(l), p / fisicos,
            min(n, p) / fisicos, min(tb, p) / fisicos, l / p - 1,
            max(0, math.log(n / l)), max(0, math.log(tb / l)),
            int(n > l), int(tb > l), fixa, espera_zero]


def treinar(x, y, semente):
    """Rede de uma camada oculta com penalização L2. Alvo em log."""
    rng = np.random.default_rng(semente)
    w = rng.normal(0, .18, (x.shape[1], 12))
    b = np.zeros(12)
    v = rng.normal(0, .18, 12)
    a = 0.
    for _ in range(550):
        h = np.tanh(x @ w + b)
        erro = (h @ v + a - y) / len(x)
        grad = erro[:, None] * v * (1 - h ** 2)
        w -= .04 * (x.T @ grad + .002 * w)
        b -= .04 * grad.sum(0)
        v -= .04 * (h.T @ erro + .002 * v)
        a -= .04 * erro.sum()
    return [w.tolist(), b.tolist(), v.tolist(), float(a)]


def prever(modelo, dados):
    x = (np.asarray(dados) - modelo["centro"]) / modelo["escala"]
    pred = [np.tanh(x @ np.array(w) + b) @ v + a for w, b, v, a in modelo["redes"]]
    return np.exp(modelo["media"] + np.mean(pred, axis=0))


def agrupar_por_tempo(custos_ms, quantidade):
    """Partição de menor custo aditivo entre tamanhos de lote já medidos."""
    if type(quantidade) is not int or quantidade < 1:
        raise ValueError("Quantidade inválida")
    for k, v in custos_ms.items():
        if type(k) is not int or k <= 0 or numero(v) <= 0:
            raise ValueError("Tamanhos e custos precisam ser positivos")
    planos = [(0., 0, 0)]
    for n in range(1, quantidade + 1):
        candidatos = ((planos[n-k][0] + v, planos[n-k][1] + 1, k)
                      for k, v in custos_ms.items() if k <= n)
        planos.append(min(candidatos, default=(math.inf, 0, 0)))
    if not math.isfinite(planos[-1][0]):
        raise ValueError("Sem partição completa com os tamanhos medidos")
    grupos = []
    while quantidade:
        k = planos[quantidade][2]
        grupos.append(k)
        quantidade -= k
    return sorted(grupos, reverse=True)


def estimar_duracao(modelo_tt, modelo_g, configuracoes, entrada, saida):
    """Milissegundos até a última emissão. Aproximação para consultas sem prefixo."""
    if modelo_tt["metrica"] != "tt" or modelo_g["metrica"] != "g":
        raise ValueError("Informe os modelos de primeira emissão e de geração")
    for campo in ("host", "fisicos", "rodada_reservada", "entrada_referencia"):
        if modelo_tt[campo] != modelo_g[campo]:
            raise ValueError("Os modelos precisam descrever a mesma bancada")
    if any(type(n) is not int or n < 1 for n in (entrada, saida)):
        raise ValueError("Informe os comprimentos em tokens")
    x = [atributos(c, modelo_tt["fisicos"]) for c in configuracoes]
    tt = prever(modelo_tt, x)
    g = prever(modelo_g, x)
    return tt * (entrada / modelo_tt["entrada_referencia"]) + (saida - 1) * 1000 / g


def avaliar(registros, host, fisicos, metrica):
    if fisicos < 1:
        raise ValueError("Informe o número de núcleos físicos")
    dados = [z for z in registros if z["host"] == host]
    if len({z["rodada"] for z in dados}) < 2:
        raise ValueError("São necessárias pelo menos duas rodadas por equipamento")
    ultima = max(z["rodada"] for z in dados)
    def agrupar(validacao):
        d = {}
        for z in dados:
            if (z["rodada"] == ultima) == validacao:
                chave = json.dumps(z["config"])
                d.setdefault(chave, []).extend(r[metrica] for r in z["amostras"])
        return {k: statistics.median(v) for k, v in d.items()}
    treino, teste = agrupar(False), agrupar(True)
    comuns = sorted(treino.keys() & teste.keys())
    if len(comuns) < 4:
        raise ValueError("Poucas configurações em comum")
    configs = list(map(json.loads, comuns))
    x = np.asarray([atributos(c, fisicos) for c in configs])
    y = np.array([treino[k] for k in comuns])
    real = np.array([teste[k] for k in comuns])
    sinal = -1 if metrica in ("tt", "dt") else 1
    centro, escala = x.mean(0), x.std(0).clip(.1)
    xn = (x - centro) / escala
    log = np.log(y)
    yc = log - log.mean()
    referencia = statistics.median(r["pn"] for z in dados if z["rodada"] < ultima
                                    for r in z["amostras"])
    if referencia <= 0:
        raise ValueError("Treino sem entrada")
    modelo = dict(host=host, fisicos=fisicos, metrica=metrica, rodada_reservada=ultima,
                  entrada_referencia=referencia,
                  centro=centro.tolist(), escala=escala.tolist(), media=float(log.mean()),
                  redes=[treinar(xn, yc, i) for i in range(5)])
    linear = np.linalg.solve(xn.T @ xn + .3 * np.eye(x.shape[1]), xn.T @ yc)
    def resultado(p):
        i = int(np.argmax(p * sinal))
        return dict(config=configs[i], previsto=float(p[i]), medido=float(real[i]),
                    erro_percentual_medio=float(100 * np.mean(abs(p / real - 1))),
                    perda_percentual=float(100 * abs(real[i] / real[np.argmax(real*sinal)] - 1)))
    indicadores = dict(n=len(comuns), melhor=float(real[np.argmax(real*sinal)]),
                       historico=resultado(y), linear=resultado(np.exp(log.mean() + xn @ linear)),
                       rede=resultado(prever(modelo, x)))
    return modelo, indicadores


def estimar_lote(pasta, lote, host, fisicos, entrada, saida):
    def ler(metrica):
        arquivo = pasta / f"rede-{host}-{metrica}.json"
        d = json.loads(arquivo.read_text(encoding="utf-8"))
        m = d["modelo"]
        if (d["lote"], m["host"], m["fisicos"]) != (lote, host, fisicos):
            raise ValueError("Bancada ou lote incompatível")
        return m
    tt, g = ler("tt"), ler("g")
    banco = atualizar(pasta, lote, [])
    locais = [a for a in banco if a["host"] == host]
    if not locais or max(a["rodada"] for a in locais) != tt["rodada_reservada"]:
        raise ValueError("Atualize os modelos de primeira emissão e geração")
    chaves = sorted({json.dumps(a["config"]) for a in locais
                     if a["rodada"] < tt["rodada_reservada"]})
    configs = list(map(json.loads, chaves))
    tempos = estimar_duracao(tt, g, configs, entrada, saida)
    return [dict(geracao=c[0], leitura=c[1], ids=c[2], fixar=bool(c[3]),
                 sem_espera=bool(c[4]), estimativa_ms=round(float(v), 2))
            for v, c in sorted(zip(tempos, configs))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pasta", type=Path, required=True)
    p.add_argument("--lote", required=True, help="Identificador público da bancada e da carga")
    p.add_argument("--host", choices=["W", "L"], required=True)
    p.add_argument("--fisicos", type=int, required=True)
    p.add_argument("--metrica", choices=["tps", "g", "tt", "dt"], default="tps")
    p.add_argument("--estimar", nargs=2, type=int, metavar=("ENTRADA", "SAIDA"),
                   help="Ordenar configurações pelo tempo previsto para estes tamanhos em tokens")
    p.add_argument("fontes", nargs="*", type=Path)
    a = p.parse_args()
    if np is None:
        p.error('o comando telemetria requer NumPy')
    if a.estimar:
        if a.fontes:
            p.error("Importe dados e treine as duas fases antes de estimar")
        resultado = estimar_lote(a.pasta, a.lote, a.host, a.fisicos, *a.estimar)
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
        return
    dados = atualizar(a.pasta, a.lote, a.fontes)
    modelo, indicadores = avaliar(dados, a.host, a.fisicos, a.metrica)
    gravar(a.pasta / f"rede-{a.host}-{a.metrica}.json",
           dict(lote=a.lote, modelo=modelo, validacao=indicadores))
    print(json.dumps(indicadores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
