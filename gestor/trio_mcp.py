"""MCP opcional de leitura local. TRIO_PAINEL recebe a URL privada da sessão.
Use Python com o SDK mcp. O servidor só aceita stdio e não altera recursos.
"""
import http.client
import json
import os
import re
from mcp.server.fastmcp import FastMCP

mcp = FastMCP('Trio IA')


def estado():
    match = re.fullmatch(r'http://127\.0\.0\.1:([0-9]{1,5})/#([0-9A-HJKMNP-TV-Z]{32})',
                         os.environ.get('TRIO_PAINEL', ''))
    if not match or not 1 <= int(match[1]) <= 65535:
        raise ValueError("Configure TRIO_PAINEL com o endereço local atual.")
    # Não usar proxy, redirecionamento, nem URL informada pela ferramenta.
    conn = http.client.HTTPConnection('127.0.0.1', int(match[1]), timeout=5)
    try:
        conn.request('GET', '/estado', headers={'Authorization': 'Bearer '+match[2]})
        resp = conn.getresponse()
        if resp.status == 200:
            return json.load(resp)
    except (ValueError, OSError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    raise RuntimeError('Painel indisponível. Confira a sessão local.')


def campos(item, keys):
    return {k: item.get(k) for k in keys.split()}


@mcp.tool()
def recursos_trio() -> dict:
    """Lista RAM disponível em MiB e recursos anônimos disponíveis nesta sessão."""
    d = estado()
    result = campos(d, 'Pronto Operacao Recuperacoes Ajustes')
    result['computadores'] = [
        dict(ordem=i+1, sistema=no['HW']['SO'], nucleos=len(no['HW']['Cores']),
             threads_oferecidas=no['HW']['Limite'], ram_mib=no['Livre'],
             uso_cpu=no['Uso'], rtt_us=no['RTT'], trafego=no['Bytes'])
        for i,no in enumerate(d['Nos'])]
    if d.get('Pronto'):
        result['plano'] = [campos(x,'Motor Etapas Threads CustoMiB OrcamentoMiB Alerta')
                           for x in d['Plano']['Nos']]
    return result


@mcp.tool()
def desempenho_trio() -> dict:
    """Consulta o último lote e as métricas do laboratório, sem textos nem caminhos."""
    d = estado()
    study = d.get('Estudo') or {}
    rows = []
    for i, r in enumerate(study.get('Resultados') or []):
        item = campos(r, 'Velocidade PrimeiroMS P95MS EntradaTPS GeracaoTPS Carga '
                      'Trafego Originais DemandaMiB Nota TotalThreads Propostos Aceitos')
        item.update(escolhido=i == study['Melhor'], valido=not r['Erro'])
        rows.append(item)
    return dict(lote=campos(d.get('Medicao') or {},'Tokens Perguntas Respostas Segundos Velocidade'),
                objetivo=study.get('Objetivo'), ensaios=rows)


if __name__ == '__main__':
    mcp.run(transport='stdio')

