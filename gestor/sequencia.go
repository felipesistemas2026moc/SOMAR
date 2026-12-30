package main

import "math"

// Um token precisa atravessar todos os dispositivos. Além do equilíbrio
// pelo maior tempo, testar a menor soma prevista, sem ultrapassar a memória
// de cada trecho. A proposta só entra no ranking após uma inferência real.
//
// Para um trecho [i,j), custo = anterior[i] + (j-i)*tempo. A fila guarda
// os menores valores de anterior[i]-i*tempo que ainda cabem na memória.
// Cada fronteira entra e sai da fila uma vez por dispositivo.
func sequencia(p plano, medidas map[string]int64) map[string]int {
	n := p.Blocos + 1
	if len(p.prefixo) != n+1 || p.FaltaLocalMiB > 0 {
		return nil
	}
	anterior := make([]float64, n+1)
	cortes := make([][]int, len(p.Nos))
	for i := 1; i <= n; i++ {
		anterior[i] = math.Inf(1)
	}
	for a, d := range p.Nos {
		if d.Etapas <= 0 || medidas[d.Motor] <= 0 {
			return nil
		}
		porEtapa := float64(medidas[d.Motor]) / float64(d.Etapas)
		valor := func(i int) float64 { return anterior[i] - float64(i)*porEtapa }
		atual := make([]float64, n+1)
		cortes[a] = make([]int, n+1)
		var fila []int
		for j := a + 1; j <= n-(len(p.Nos)-a-1); j++ {
			k := j - 1
			if !math.IsInf(anterior[k], 1) {
				for len(fila) > 0 && valor(fila[len(fila)-1]) >= valor(k) {
					fila = fila[:len(fila)-1]
				}
				fila = append(fila, k)
			}
			for len(fila) > 0 && p.custo(fila[0], j) > d.OrcamentoMiB {
				fila = fila[1:]
			}
			atual[j] = math.Inf(1)
			if len(fila) > 0 {
				atual[j] = valor(fila[0]) + float64(j)*porEtapa
				cortes[a][j] = fila[0]
			}
		}
		anterior = atual
	}
	if math.IsInf(anterior[n], 1) {
		return nil
	}
	saida := map[string]int{}
	for i := len(p.Nos) - 1; i >= 0; i-- {
		k := cortes[i][n]
		saida[p.Nos[i].Chave] = n - k
		n = k
	}
	return saida
}
