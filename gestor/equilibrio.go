package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// O motor envia uma linha após sincronizar cada segmento no modo adaptativo.
type temposCalculo struct {
	mu               sync.Mutex
	totais, chamadas map[string]int64
}

func (t *temposCalculo) adicionar(linha string) {
	f := strings.Fields(linha)
	if len(f) != 3 || f[0] != "TRIO_US" {
		return
	}
	us, e := strconv.ParseInt(f[2], 10, 64)
	if e != nil || us <= 0 {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.totais == nil {
		t.totais = map[string]int64{}
		t.chamadas = map[string]int64{}
	}
	t.totais[f[1]] += us
	t.chamadas[f[1]]++
}
func (t *temposCalculo) retirar() map[string]int64 {
	m, _ := t.fecharJanela()
	return m
}
func (t *temposCalculo) fecharJanela() (map[string]int64, map[string]int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	m, n := t.totais, t.chamadas
	t.totais, t.chamadas = nil, nil
	return m, n
}

type ajuste struct {
	RedeEstimada map[string]int64
	Micros       map[string]int64
	Etapas       map[string]int
	Ganho        float64
	Aplicavel    bool
	Mensagem     string
}

// Minimiza a maior soma de tempos por dispositivo. Mantém pelo menos uma etapa
// por dispositivo e limita as transferências pela estimativa de memória livre.
func recomendar(p plano, amostras map[string]int64) *ajuste {
	return ajustarRede(p, amostras, nil)
}

func ajustarRede(p plano, amostras, base map[string]int64) *ajuste {
	a := &ajuste{RedeEstimada: base, Micros: map[string]int64{}, Etapas: map[string]int{}}
	if len(p.Nos) < 2 {
		return nil
	}
	pico := 0.0
	custos := map[string]float64{}
	capacidade := map[string]int{}
	for _, d := range p.Nos {
		us := amostras[d.Motor]
		if us <= 0 {
			a.Mensagem = "Sem amostra para " + d.Nome + " · " + d.Dispositivo + ". Mantida a divisão."
			return a
		}
		a.Micros[d.Chave] = us
		custos[d.Chave] = float64(us-base[d.Chave]) / float64(d.Etapas)
		a.Etapas[d.Chave] = 1
		maxMem := int(math.Floor((float64(d.Livre)*.8 - 256) * 1048576 * float64(p.Blocos+1) / (1.12 * p.Op.copias() * float64(p.Bytes))))
		capacidade[d.Chave] = max(d.Etapas, maxMem)
		pico = max(pico, float64(us))
	}
	if p.Op.PriorizarSoma {
		cortes := sequencia(p, temposVariaveis(p, amostras, base))
		if cortes == nil {
			a.Mensagem = "Sem divisão sequencial válida na memória disponível."
			return a
		}
		var antes, depois float64
		for _, d := range p.Nos {
			k := d.Chave
			antes += float64(a.Micros[k])
			depois += float64(base[k]) + custos[k]*float64(cortes[k])
		}
		a.Etapas = cortes
		a.Ganho = max(0, 100*(1-depois/antes))
		a.Aplicavel = a.Ganho > 0.001 && a.Ganho >= float64(p.Op.Limiar)
		a.Mensagem = fmt.Sprintf("Redução estimada da soma dos tempos em %.1f%%. A estimativa exclui a recarga.", a.Ganho)
		if !a.Aplicavel {
			a.Mensagem += " Mantida a divisão."
		} else if p.Op.Reequilibrar {
			a.Mensagem += " O próximo lote recarregará o modelo."
		}
		return a
	}
	// Procura a menor duração máxima por busca binária. A quantidade de
	// iterações independe do tamanho do GGUF.
	total := p.Blocos + 1
	lo, hi := 0.0, pico
	for i := 0; i < 54; i++ {
		mid := (lo + hi) / 2
		n := 0
		for k, c := range custos {
			n += min(capacidade[k], max(1, int((mid-float64(base[k]))/c)))
		}
		if n < total {
			lo = mid
		} else {
			hi = mid
		}
	}
	restante := total
	for _, d := range p.Nos {
		k := d.Chave
		a.Etapas[k] = min(capacidade[k], max(1, int((lo-float64(base[k]))/custos[k])))
		restante -= a.Etapas[k]
	}
	for ; restante > 0; restante-- {
		melhor := ""
		custo := math.Inf(1)
		for _, d := range p.Nos {
			k := d.Chave
			if a.Etapas[k] >= capacidade[k] {
				continue
			}
			valor := float64(base[k]) + float64(a.Etapas[k]+1)*custos[k]
			if valor < custo {
				custo = valor
				melhor = k
			}
		}
		if melhor == "" {
			a.Mensagem = "Sem margem de memória para ajuste."
			return a
		}
		a.Etapas[melhor]++
	}
	novo := 0.0
	for k, n := range a.Etapas {
		novo = max(novo, float64(base[k])+float64(n)*custos[k])
	}
	if len(p.prefixo) > 0 {
		p.Nos = slices.Clone(p.Nos)
		for i, d := range p.Nos {
			p.Nos[i].Etapas = a.Etapas[d.Chave]
		}
		p.conferir()
		if p.Alerta {
			a.Mensagem = "A proposta excederia o orçamento de memória. Mantida a divisão."
			return a
		}
	}
	a.Ganho = max(0, 100*(1-novo/pico))
	a.Aplicavel = a.Ganho > 0.001 && a.Ganho >= float64(p.Op.Limiar)
	a.Mensagem = fmt.Sprintf("Redução estimada do maior tempo por dispositivo em %.1f%%. O tempo total pode variar.", a.Ganho)
	if !a.Aplicavel {
		a.Mensagem += " Mantida a divisão."
	} else if p.Op.Reequilibrar {
		a.Mensagem += " O próximo lote recarregará o modelo."
	}
	return a
}
func (p plano) quantidade() int {
	ids := map[string]bool{}
	for _, d := range p.Nos {
		ids[d.ID] = true
	}
	return len(ids)
}
func (s *sessao) falhou() bool {
	if s.ctx.Err() != nil {
		return true
	}
	for _, d := range s.plano.Nos {
		if d.par != nil && d.par.ctx.Err() != nil {
			return true
		}
	}
	select {
	case <-s.processo.fim:
		return true
	default:
		return false
	}
}

// Mantém o cancelamento da carga independente da vida da sessão já confirmada.
func (c *controle) ativar(ctx context.Context, p plano) (*sessao, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	vida, cancel := context.WithCancel(c.ctx)
	stop := context.AfterFunc(ctx, cancel)
	s, e := carregar(vida, p)
	if !stop() || e != nil || ctx.Err() != nil {
		cancel()
		if s != nil {
			s.fechar()
		}
		if e == nil {
			e = context.Canceled
		}
		return nil, e
	}
	c.mu.Lock()
	if ctx.Err() != nil || c.ctx.Err() != nil {
		c.mu.Unlock()
		s.fechar()
		cancel()
		return nil, context.Canceled
	}
	c.s = s
	c.view.Plano = &s.plano
	c.view.Ajuste = nil
	c.jobs.Add(1)
	c.mu.Unlock()
	go func() {
		defer c.jobs.Done()
		defer cancel()
		<-s.processo.fim
		s.cancelar()
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.s == s && c.view.Operacao == "" && c.ctx.Err() == nil {
			c.tratarFalha(s)
		}
	}()
	return s, nil
}

// Chamado com c.mu e sem operação concorrente.
func (c *controle) tratarFalha(s *sessao) {
	if !s.plano.Op.Recuperar {
		c.s = nil
		s.fechar()
		c.view.Ajuste = nil
		c.view.Status = "Motor interrompido. Revise os dispositivos e recarregue o modelo."
		return
	}
	c.view.Status = "Participante ou motor indisponível. Reorganizando o modelo…"
	c.tarefa("recuperacao", func(ctx context.Context) (string, error) {
		novo, e := c.recuperar(ctx, s)
		if e != nil {
			return "", e
		}
		return fmt.Sprintf("Recuperação concluída em %d PC(s).", novo.plano.quantidade()), nil
	})
}
func sobreviventes(p plano, pares []*parceiro) (opcoes, int) {
	op := p.Op
	op.distribuicao = nil
	op.Nos = nil
	saidas := 0
	for _, x := range p.Op.Nos {
		if x.ID != "local" && !slices.ContainsFunc(pares, func(a *parceiro) bool { return a.id == x.ID && a.ctx.Err() == nil }) {
			if x.Papel != "off" {
				saidas++
			}
			continue
		}
		op.Nos = append(op.Nos, x)
	}
	if saidas > 0 {
		vagas := saidas
		for i, x := range op.Nos {
			if x.Papel == "off" && x.Reserva != "" && vagas > 0 {
				x.Papel = x.Reserva
				x.Reserva = ""
				op.Nos[i] = x
				vagas--
			}
		}
		if op.Divisao == "manual" {
			op.Divisao = "memoria"
		}
	}
	return op, saidas
}
func (c *controle) soltar(s *sessao) {
	c.mu.Lock()
	if c.s == s {
		c.s = nil
	}
	c.view.Ajuste = nil
	c.mu.Unlock()
	s.fechar()
}
func (c *controle) recuperar(ctx context.Context, s *sessao) (*sessao, error) {
	c.soltar(s)
	return c.repor(ctx, s.plano)
}
func (c *controle) repor(ctx context.Context, anterior plano) (*sessao, error) {
	if !anterior.Op.Recuperar {
		return nil, errors.New("motor interrompido. Recuperação automática desativada")
	}
	c.mu.Lock()
	c.view.Status = "Recuperando o modelo nos dispositivos autorizados…"
	c.mu.Unlock()
	// A queda do canal de dados pode anteceder o prazo do último sinal de vida.
	remotos := slices.ContainsFunc(anterior.Nos, func(d destino) bool { return d.par != nil })
	prazo := time.Now().Add(26 * time.Second)
	var pares []*parceiro
	var op opcoes
	var n int
	for {
		c.mu.Lock()
		pares = c.pares()
		c.mu.Unlock()
		op, n = sobreviventes(anterior, pares)
		if n > 0 || !remotos || time.Now().After(prazo) {
			break
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
	if n == 0 {
		return nil, errors.New("o motor parou sem perda de participante. Revise a memória e os dispositivos antes de recarregar")
	}
	p, e := calcular(op, localHW, pares)
	if e != nil {
		return nil, fmt.Errorf("recuperação sem recursos suficientes. %w", e)
	}
	if p.Alerta && !p.Op.AceitarRisco {
		return nil, errors.New("recuperação suspensa por pouca memória estimada. Revise o plano ou autorize o risco antes da carga")
	}
	novo, e := c.ativar(ctx, p)
	if e != nil {
		return nil, fmt.Errorf("falha ao recarregar após a saída de %d PC(s). %w", n, e)
	}
	c.mu.Lock()
	c.view.Recuperacoes++
	c.view.Evento = fmt.Sprintf("Modelo recuperado em %d PC(s) após a perda de %d participante(s).", p.quantidade(), n)
	if anterior.Op.Divisao == "manual" {
		c.view.Evento += " A divisão manual passou a usar a memória disponível."
	}
	c.mu.Unlock()
	return novo, nil
}

func (c *controle) ajustar(ctx context.Context, s *sessao, a *ajuste) (*sessao, error) {
	op := s.plano.Op
	op.distribuicao = a.Etapas
	p := s.plano
	p.Op = op
	p.Nos = slices.Clone(p.Nos)
	for i, d := range p.Nos {
		p.Nos[i].Etapas = a.Etapas[d.Chave]
	}
	p.conferir()
	c.mu.Lock()
	c.view.Status = "Redistribuindo as etapas de acordo com o último lote…"
	c.mu.Unlock()
	c.soltar(s)
	novo, e := c.ativar(ctx, p)
	if e != nil && ctx.Err() == nil {
		if s.plano.Op.Recuperar && slices.ContainsFunc(s.plano.Nos, func(d destino) bool { return d.par != nil && d.par.ctx.Err() != nil }) {
			return c.recuperar(ctx, s)
		}
		if anterior, volta := c.ativar(ctx, s.plano); volta == nil {
			c.mu.Lock()
			c.view.Evento = "O ajuste falhou. O plano anterior foi restaurado."
			c.mu.Unlock()
			return anterior, nil
		}
	}
	if e == nil {
		c.mu.Lock()
		c.view.Ajustes++
		c.view.Evento = "Modelo redistribuído com as medições do último lote."
		c.mu.Unlock()
	}
	return novo, e
}
