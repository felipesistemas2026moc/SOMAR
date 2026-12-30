package main

import (
	"encoding/json"
	"runtime"
)

// O preditor de threads só aceita uma CPU local e uma consulta por vez.
// Não misturar mudanças de cache, motor, lotes ou pesos com o efeito das threads.
func bancadaLocal(p plano, base opcoes, pref preferencias) bool {
	o := p.Op
	return pref.consultas == 1 && o.Paralelo == 1 && len(p.Nos) == 1 && p.Nos[0].ID == "local" && p.Nos[0].Dispositivo == "CPU" &&
		!o.Antecipar && !o.Duplo && o.Rascunho == "" && o.Micro == base.Micro && o.Lote == base.Lote &&
		precisao(o.Cache) == precisao(base.Cache) && o.Residente == base.Residente && o.Economico == base.Economico &&
		o.Reempacotar == base.Reempacotar && len(p.Local.IDs) > 0 && p.Local.N > 0
}

// A lista positiva exclui caminhos, prompts, texto gerado, IPs, nomes e chaves.
func exportarMedidas(p plano, r *prova, rodada int64, indice, tokens int) json.RawMessage {
	if r.Erro != "" || r.PausaLocal > 0 || len(r.fases) == 0 || len(r.fases) != len(r.Amostras) {
		return nil
	}
	host := "L"
	if runtime.GOOS == "windows" {
		host = "W"
	}
	n := p.Local.N
	for i, linha := range r.fases {
		taxa := r.Amostras[i]
		if taxa <= 0 {
			return nil
		}
		linha["tps"] = taxa
		linha["gn"] = float64(tokens)
		linha["dt"] = float64(tokens) * 1000 / taxa
	}
	b, _ := json.Marshal(map[string]any{
		"host": host, "round": rodada, "clock": float64(rodada)/1000 + float64(indice)/1e6,
		"config": map[string]any{"n": n, "tb": p.Op.threadsLote(n, 0), "cores": p.Local.IDs, "strict": p.Op.FixarCPU, "nopoll": p.Op.SemEspera},
		"rows":   r.fases,
	})
	return b
}
