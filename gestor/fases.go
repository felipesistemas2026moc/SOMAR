package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"math"
	"math/big"
	"slices"
	"strings"
	"sync"
	"time"
)

func validarFases(op opcoes, limite int) error {
	if op.ThreadsEntrada < 0 || op.ThreadsEntrada > min(limite, maxThreads) || (op.Duplo && op.ThreadsEntrada == 1) {
		return errors.New("threads de entrada fora do limite do coordenador. Use zero para automático ou pelo menos duas para réplicas")
	}
	if op.LinkMbps < 0 {
		return errors.New("a velocidade de rede não pode ser negativa")
	}
	if op.PrefixoMiB < 0 || op.PrefixoMiB > math.MaxInt32 {
		return errors.New("cache de prefixos em MiB inválido")
	}
	return nil
}
func (o opcoes) threadsLote(n, via int) int {
	if o.ThreadsEntrada == 0 {
		return n
	}
	return dividir(o.ThreadsEntrada, o.Duplo, via)
}
func (o opcoes) afinidade(r recursos) []string {
	var a []string
	if o.SemEspera {
		a = append(a, "--poll", "0", "--poll-batch", "0")
	}
	if o.FixarCPU && len(r.IDs) > 0 {
		var mask big.Int
		for _, i := range r.IDs {
			mask.SetBit(&mask, i, 1)
		}
		m := mask.Text(16)
		a = append(a, "--cpu-mask", m, "--cpu-strict", "1", "--cpu-mask-batch", m, "--cpu-strict-batch", "1")
	}
	return a
}

func (p plano) reservaExtra() float64 {
	return p.RascunhoMiB + float64(p.Op.PrefixoMiB)*p.Op.copias()
}

// Tempos de cada consulta no evento final do servidor, sem barreira entre dispositivos.
type perfilFases struct {
	mu                                   sync.Mutex
	entrada, geracao, primeiro, tamanhos []float64
}

func (p *perfilFases) incluir(in, out, first float64, tokens ...int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if in > 0 {
		p.entrada = append(p.entrada, in)
	}
	if out > 0 {
		p.geracao = append(p.geracao, out)
	}
	p.primeiro = append(p.primeiro, first)
	if len(tokens) > 0 && tokens[0] > 0 {
		p.tamanhos = append(p.tamanhos, float64(tokens[0]))
	}
}
func (p *perfilFases) recolher(in, out, first, tam *[]float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	*in = append(*in, p.entrada...)
	*out = append(*out, p.geracao...)
	*first = append(*first, p.primeiro...)
	p.entrada = nil
	p.geracao = nil
	p.primeiro = nil
	*tam = append(*tam, p.tamanhos...)
	p.tamanhos = nil
}
func (s *sessao) finalizarFases(r *prova) {
	var in, out, first, tam []float64
	for _, sess := range []*sessao{s, s.segunda} {
		if sess != nil {
			sess.fases.recolher(&in, &out, &first, &tam)
		}
	}
	if s.plano.Op.Paralelo == 1 && len(tam) == len(first) && len(tam) == len(out) && len(tam) == len(in) {
		for i, t := range first {
			r.fases = append(r.fases, map[string]float64{"tt": t, "g": out[i], "pp": in[i], "pn": tam[i]})
		}
	}
	if len(tam) > 0 {
		r.EntradaReal = mediana(tam)
	}
	if len(in) > 0 {
		r.EntradaTPS = mediana(in)
	}
	if len(out) > 0 {
		r.GeracaoTPS = mediana(out)
	}
	if len(first) > 0 {
		slices.Sort(first)
		r.P95MS = first[int(math.Ceil(.95*float64(len(first))))-1]
	}
}

// Mesmo estimador por fase do laboratório offline. A primeira emissão
// já é um dos tokens de saída. O custo fixo também escala nesta aproximação.
func (r prova) estimar(entrada, saida int) float64 {
	if entrada < 1 || saida < 1 || r.PrimeiroMS <= 0 || r.EntradaReal <= 0 {
		return 0
	}
	t := r.PrimeiroMS * float64(entrada) / r.EntradaReal
	if saida == 1 {
		return t
	}
	if r.GeracaoTPS <= 0 {
		return 0
	}
	return t + float64(saida-1)*1000/r.GeracaoTPS
}

func (r prova) nota(meta string) float64 {
	if r.Erro != "" || r.Velocidade <= 0 {
		return 0
	}
	switch meta {
	case "duracao":
		if r.PrevisaoMS > 0 {
			return 1000 / r.PrevisaoMS
		}
	case "primeiro":
		if r.PrimeiroMS > 0 {
			return 1000 / r.PrimeiroMS
		}
	case "p95":
		if r.P95MS > 0 {
			return 1000 / r.P95MS
		}
	case "geracao":
		return r.GeracaoTPS
	case "memoria":
		if r.DemandaMiB > 0 {
			return r.Velocidade * 1024 / r.DemandaMiB
		}
	case "threads":
		if r.TotalThreads > 0 {
			return r.Velocidade / float64(r.TotalThreads)
		}
	case "", "vazao":
		return r.Velocidade
	}
	return 0
}

// Cache privado de uma instância. A chave cobre o sistema e todos os parâmetros
// de geração. Uma resposta reaproveitada nunca contribui para os tokens/s.
type lembranca struct {
	chave         [32]byte
	texto, motivo string
}
type respostasRecentes struct {
	mu   sync.Mutex
	fila []lembranca
}
type gerarTexto func(context.Context, string, geracao, func(string)) (metricas, error)

func (c *respostasRecentes) responder(ctx context.Context, q string, g geracao, delta func(string), gerar gerarTexto) (metricas, error) {
	inicio := time.Now()
	if ctx.Err() != nil {
		return metricas{}, ctx.Err()
	}
	b, _ := json.Marshal([]any{q, g})
	key := sha256.Sum256(b)
	c.mu.Lock()
	for _, x := range c.fila {
		if x.chave == key {
			c.mu.Unlock()
			delta(x.texto)
			dt := max(time.Since(inicio).Seconds(), 1e-9)
			return metricas{Reutilizada: true, Motivo: x.motivo, Segundos: dt, PrimeiroMS: dt * 1000}, nil
		}
	}
	c.mu.Unlock()
	var buf strings.Builder
	const limite = 256 << 10
	guardar := true
	m, err := gerar(ctx, q, g, func(t string) {
		if guardar && buf.Len()+len(t) <= limite {
			buf.WriteString(t)
		} else {
			guardar = false
		}
		delta(t)
	})
	if err == nil && ctx.Err() == nil && m.Motivo == "stop" && guardar && buf.Len() > 0 {
		c.mu.Lock()
		if len(c.fila) >= 32 {
			c.fila = slices.Delete(c.fila, 0, 1)
		}
		c.fila = append(c.fila, lembranca{key, buf.String(), m.Motivo})
		c.mu.Unlock()
	}
	return m, err
}
