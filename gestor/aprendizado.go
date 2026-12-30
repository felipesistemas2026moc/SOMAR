package main

import (
	"math"
	"math/rand"
)

// Rede de regressão pequena, treinada do zero com as notas desta sessão.
// A avaliação ocorre ANTES de aprender cada nova medição. Só influencia a
// ordem dos próximos testes enquanto superar a regressão sozinha.
const ocultas = 8

type regressor struct {
	pesos               [ocultas]atributos
	saida               [ocultas]float64
	deslocamento        float64
	passos, comparacoes int
	erroRede, erroBase  float64
}

func novaRede() *regressor {
	r := new(regressor)
	sorte := rand.New(rand.NewSource(42))
	for i := range r.pesos {
		r.saida[i] = sorte.NormFloat64() * .08
		for j := range r.pesos[i] {
			r.pesos[i][j] = sorte.NormFloat64() * .18
		}
	}
	return r
}
func normalizar(x atributos) atributos {
	for i, v := range x {
		x[i] = math.Tanh(v)
	}
	x[0] = 1
	return x
}
func (r *regressor) prever(x atributos) (float64, [ocultas]float64) {
	var h [ocultas]float64
	y := r.deslocamento
	for j := range h {
		h[j] = math.Tanh(produto(x, r.pesos[j]))
		y += r.saida[j] * h[j]
	}
	return y, h
}
func (r *regressor) observar(p *preditor, x atributos, nota float64) {
	if nota <= 0 || math.IsInf(nota, 0) || math.IsNaN(nota) {
		return
	}
	if p.referencia == 0 {
		p.referencia = nota
	}
	base, _, _ := p.projecao(x)
	p.aprender(x, nota)
	alvo := math.Log(nota / p.referencia)
	x = normalizar(x)
	if r.passos >= 5 {
		y, _ := r.prever(x)
		r.erroRede += math.Abs(y - alvo)
		r.erroBase += math.Abs(base - alvo)
		r.comparacoes++
	}
	r.passos++
	for range 4 {
		y, h := r.prever(x)
		ajuste := .025 * min(1., max(-1., alvo-y))
		r.deslocamento += ajuste
		for i, v := range h {
			delta := ajuste * r.saida[i] * (1 - v*v)
			r.saida[i] += ajuste * v
			for j, z := range x {
				r.pesos[i][j] += delta * z
			}
		}
	}
}
func (r *regressor) ativa() bool {
	return r.comparacoes >= 3 && r.erroRede < r.erroBase
}
func (r *regressor) prioridade(p *preditor, x atributos) float64 {
	if !r.ativa() {
		return p.valor(x)
	}
	m, v, _ := p.projecao(x)
	y, _ := r.prever(normalizar(x))
	return .5*(m+y) + .75*math.Sqrt(v)
}
