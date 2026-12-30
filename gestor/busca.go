package main

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
)

type ensaio func(string, opcoes) (plano, prova)

// Mantém a quantidade de consultas do estudo. Só varia quantas das
// mesmas perguntas podem avançar em paralelo sem exceder o teto inicial.
func testarLotes(op opcoes, testar ensaio) {
	for n := 2; n < op.Paralelo; n *= 2 {
		item := op
		item.Paralelo = n
		testar(fmt.Sprintf("Mesmo lote · até %d consultas simultâneas", n), item)
	}
}

func equipamentoDo(id string, h equipamento, ps []*parceiro) equipamento {
	if id == "local" {
		return h
	}
	for _, p := range ps {
		if p.id == id {
			return p.hw
		}
	}
	return equipamento{}
}

// Mantém o conjunto de núcleos oferecido pelo usuário. Só testa irmãos
// lógicos quando a permissão de SMT já está marcada para o participante.
func testarFases(op opcoes, h equipamento, ps []*parceiro, pref preferencias, testar ensaio) {
	if op.Divisao == "adaptativa" && op.distribuicao != nil {
		op.Divisao = "capacidade"
	}
	for i, e := range op.Nos {
		if !slices.Contains(strings.Split(e.Papel, ","), "CPU") {
			continue
		}
		hw := equipamentoDo(e.ID, h, ps)
		r, err := hw.resolver(e)
		if err != nil {
			continue
		}
		ids := slices.Clone(e.Cores)
		if len(ids) == 0 {
			for j := range hw.Cores {
				ids = append(ids, j)
			}
		}
		if e.ID == "local" && pref.CompararFases {
			for _, n := range []int{len(r.IDs), len(ids), max(1, len(ids)/2)} {
				if n > hw.Limite || op.Duplo && n < 2 {
					continue
				}
				t := op
				t.ThreadsEntrada = n
				testar(fmt.Sprintf("Entrada com %d threads", n), t)
			}
			t := op
			t.SemEspera = !t.SemEspera
			testar("Alternar espera ativa", t)
			t = op
			t.FixarCPU = !t.FixarCPU
			testar("Alternar afinidade estrita", t)
		}
		if !pref.CompararAfinidade || !e.SMT || len(r.IDs) <= len(ids) {
			continue
		}
		t := variarCPU(op, i, min(len(ids), hw.Limite))
		t.Nos[i].SMT = false
		testar(hw.Nome+" · um ID por núcleo", t)
		t = variarCPU(op, i, min(len(r.IDs), hw.Limite))
		testar(hw.Nome+" · todos os IDs autorizados", t)
		t.Nos = slices.Clone(t.Nos)
		t.Nos[i].Cores = ids[:(len(ids)+1)/2]
		t.Nos[i].Threads = 0
		if pequeno, err := hw.resolver(t.Nos[i]); err == nil && (!op.Duplo || pequeno.N >= 2) {
			t.Nos[i].Threads = pequeno.N
			testar(hw.Nome+" · SMT em metade dos núcleos", t)
		}
	}
}

// Regressão linear bayesiana sobre log(nota/primeira). A atualização de
// posto um evita inverter matrizes por candidato. O histórico só vive no
// estudo, sem prompts, identificadores persistentes nem medições simuladas.
const dimensao = 13

type atributos [dimensao]float64
type preditor struct {
	mu         atributos
	cov        [dimensao]atributos
	referencia float64
}

func novoPreditor() *preditor {
	p := new(preditor)
	for i := range p.cov {
		p.cov[i][i] = .09
	}
	return p
}
func produto(a, b atributos) float64 {
	v := 0.
	for i := range a {
		v += a[i] * b[i]
	}
	return v
}
func (p *preditor) projecao(x atributos) (float64, float64, atributos) {
	var k atributos
	for i := range k {
		k[i] = produto(p.cov[i], x)
	}
	return produto(x, p.mu), max(0., produto(x, k)), k
}
func (p *preditor) aprender(x atributos, y float64) {
	if y <= 0 || math.IsInf(y, 0) || math.IsNaN(y) {
		return
	}
	if p.referencia == 0 {
		p.referencia = y
	}
	m, v, k := p.projecao(x)
	for i := range x {
		ganho := k[i] / (v + .01)
		p.mu[i] += ganho * (math.Log(y/p.referencia) - m)
		for j := range x {
			p.cov[i][j] -= ganho * k[j]
		}
	}
}
func (p *preditor) valor(x atributos) float64 {
	m, v, _ := p.projecao(x)
	return m + .75*math.Sqrt(v)
}
func descrever(op opcoes, h equipamento, ps []*parceiro) atributos {
	x := atributos{1}
	for i, b := range []bool{op.Comprimir, op.Reempacotar, op.FixarCPU, op.SemEspera, op.Antecipar} {
		if b {
			x[i+1] = 1
		}
	}
	var total, loc float64
	for _, e := range op.Nos {
		if e.Papel == "off" {
			continue
		}
		hw := equipamentoDo(e.ID, h, ps)
		r, err := hw.resolver(e)
		if err != nil {
			continue
		}
		v := float64(r.N) / float64(max(1, len(hw.Cores)))
		if e.ID == "local" {
			x[6] = v
			x[7] = v * v
			x[8] = float64(op.threadsLote(r.N, 0)) / float64(max(1, len(hw.Cores)))
			x[9] = float64(len(r.IDs)) / float64(max(1, len(hw.Cores)))
		} else {
			x[10] += v
		}
		for _, n := range e.Etapas {
			total += float64(n)
			if e.ID == "local" {
				loc += float64(n)
			}
		}
	}
	x[11] = loc / max(1., total)
	x[12] = x[11] * x[11]
	return x
}

func explorar(ctx context.Context, base opcoes, h equipamento, ps []*parceiro, pref preferencias, est *estudo, testar ensaio) {
	if len(est.Resultados) == 0 || est.Resultados[0].Nota <= 0 {
		return
	}
	orig := est.Resultados[0].Config // fixar mantém os cortes, remove a medição síncrona
	i := slices.IndexFunc(orig.Nos, func(e escolha) bool { return e.ID == "local" && slices.Contains(strings.Split(e.Papel, ","), "CPU") })
	if i < 0 {
		return
	}
	e := orig.Nos[i]
	r, err := h.resolver(e)
	if err != nil {
		return
	}
	n := len(e.Cores)
	if n == 0 {
		n = len(h.Cores)
	}
	var grade []opcoes
	for _, total := range []int{max(1, n/2), max(1, n-1), n, len(r.IDs)} {
		if total > h.Limite || orig.Duplo && total < 2 {
			continue
		}
		for _, tb := range []int{n, len(r.IDs), total} {
			if tb > h.Limite || orig.Duplo && tb < 2 {
				continue
			}
			for _, fix := range []bool{false, true} {
				for _, sem := range []bool{false, true} {
					op := variarCPU(orig, i, total)
					op.ThreadsEntrada = tb
					op.FixarCPU = fix
					op.SemEspera = sem
					grade = append(grade, op)
					if pref.CompararRede && len(ps) > 0 {
						alt := op
						alt.Comprimir = !op.Comprimir
						grade = append(grade, alt)
					}
					if pref.CompararRepack && op.Economico {
						alt := op
						alt.Reempacotar = !op.Reempacotar
						grade = append(grade, alt)
					}
				}
			}
		}
	}
	// Vizinhos do corte inicial, apenas quando o usuário não fixou etapas.
	if base.Divisao != "manual" && len(orig.Nos) == 2 && orig.Nos[1-i].Papel == "CPU" && e.Papel == "CPU" {
		a, b := e.Etapas["CPU"], orig.Nos[1-i].Etapas["CPU"]
		for _, d := range []int{-1, 1, -(a + b) / 5, (a + b) / 5} {
			if a+d < 1 || b-d < 1 {
				continue
			}
			t := orig
			t.Nos = slices.Clone(orig.Nos)
			t.Nos[i].Etapas = map[string]int{"CPU": a + d}
			t.Nos[1-i].Etapas = map[string]int{"CPU": b - d}
			grade = append(grade, t)
		}
	}
	modelo := novoPreditor()
	rede := novaRede()
	atualizar := func(a prova) {
		x := descrever(a.Config, h, ps)
		if pref.Neural {
			rede.observar(modelo, x, a.Nota)
		} else {
			modelo.aprender(x, a.Nota)
		}
	}
	for _, a := range est.Resultados {
		atualizar(a)
	}
	restantes := pref.Busca
	for len(grade) > 0 && restantes > 0 && ctx.Err() == nil {
		best, val := 0, math.Inf(-1)
		for j, t := range grade {
			if v := rede.prioridade(modelo, descrever(t, h, ps)); v > val {
				best, val = j, v
			}
		}
		op := grade[best]
		grade = slices.Delete(grade, best, best+1)
		antes := len(est.Resultados)
		nome := "Busca bayesiana · CPU e rede"
		if pref.Neural && rede.comparacoes > 0 {
			modo := "validação"
			if rede.ativa() {
				modo = "ordem híbrida"
			}
			nome = fmt.Sprintf("Rede em %s · erro log médio %.3f × base %.3f (%d)", modo, rede.erroRede/float64(rede.comparacoes), rede.erroBase/float64(rede.comparacoes), rede.comparacoes)
		}
		_, a := testar(nome, op)
		if len(est.Resultados) == antes {
			continue
		}
		restantes--
		atualizar(a)
	}
}
