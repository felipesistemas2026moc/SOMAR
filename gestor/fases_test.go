package main

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestAfinidadeFases(t *testing.T) {
	o := opcoes{ThreadsEntrada: 7, Duplo: true, FixarCPU: true, SemEspera: true}
	if o.threadsLote(2, 0) != 4 || o.threadsLote(2, 1) != 3 || validarFases(o, 6) == nil || validarFases(o, 8) != nil {
		t.Fatal(o)
	}
	args := strings.Join(o.afinidade(recursos{IDs: []int{0, 1, 4, 5}}), " ")
	for _, s := range []string{"--cpu-mask 33", "--cpu-mask-batch 33", "--cpu-strict 1", "--poll 0"} {
		if !strings.Contains(args, s) {
			t.Fatal(args)
		}
	}
	if (opcoes{}).threadsLote(3, 1) != 3 || validarFases(opcoes{ThreadsEntrada: 1, Duplo: true}, 6) == nil {
		t.Fatal("réplicas")
	}
}
func TestPreferenciasMedidas(t *testing.T) {
	r := prova{Velocidade: 15, GeracaoTPS: 25, PrimeiroMS: 100, P95MS: 200, DemandaMiB: 3072, TotalThreads: 3}
	for k, v := range map[string]float64{"": 15, "vazao": 15, "primeiro": 10, "geracao": 25, "p95": 5, "memoria": 5, "threads": 5, "invalido": 0} {
		if r.nota(k) != v {
			t.Fatal(k, r.nota(k))
		}
	}
	gpu := prova{Velocidade: 10, Config: opcoes{Nos: []escolha{{Papel: "Vulkan0", Threads: 4}}}}
	if gpu.nota("threads") != 0 {
		t.Fatal("GPU sem etapa CPU")
	}
	r.Erro = "falha"
	if r.nota("vazao") != 0 {
		t.Fatal("ranking inválido")
	}
}
func TestFasesDoisMotores(t *testing.T) {
	s := &sessao{segunda: &sessao{}}
	for i := 1; i <= 20; i++ {
		s.instancia(i%2).fases.incluir(float64(i), float64(i*2), float64(i))
	}
	var r prova
	s.finalizarFases(&r)
	if r.EntradaTPS != 10.5 || r.GeracaoTPS != 21 || r.P95MS != 19 {
		t.Fatal(r)
	}
	var v prova
	s.finalizarFases(&v)
	if v.EntradaTPS != 0 {
		t.Fatal("aquecimento")
	}
}
func TestReusoExato(t *testing.T) {
	s := &sessao{plano: plano{Op: opcoes{Memorizar: true}}}
	calls := 0
	fn := func(ctx context.Context, q string, g geracao, delta func(string)) (metricas, error) {
		calls++
		delta("A")
		delta("B")
		if q == "erro" {
			return metricas{}, errors.New("erro")
		}
		if q == "limite" {
			return metricas{Motivo: "length"}, nil
		}
		return metricas{Motivo: "stop", Tokens: 2}, nil
	}
	g := geracao{Seed: 42, Tokens: 12}
	for i, q := range []string{"teste", "teste", "erro", "erro", "limite", "limite", "teste"} {
		if i == 6 {
			g.Sistema = "outra sessão"
		}
		var text string
		m, _ := s.cache.responder(context.Background(), q, g, func(a string) { text += a }, fn)
		if text != "AB" || m.Reutilizada != (i == 1) || m.Reutilizada && m.Tokens != 0 {
			t.Fatal(m, i)
		}
	}
	if calls != 6 {
		t.Fatal(calls)
	}
}
func TestReservaPrefixo(t *testing.T) {
	p := plano{ramLocal: 2048, Op: opcoes{PrefixoMiB: 600, Duplo: true}}
	if p.reservaExtra() != 1200 {
		t.Fatal(p)
	}
	if validarFases(opcoes{PrefixoMiB: -1}, 4) == nil {
		t.Fatal("aceitou valor negativo")
	}
}
func TestAplicaSoma(t *testing.T) {
	p := planoAjustavel()
	p.Op.PriorizarSoma = true
	p.prefixo = make([]float64, 21)
	for i := range p.prefixo {
		p.prefixo[i] = float64(i) * 20
	}
	p.Nos[0].OrcamentoMiB = 500
	p.Nos[1].OrcamentoMiB = 500
	a := ajustarRede(p, map[string]int64{"CPU": 300, "RPC0": 100}, nil)
	if a.Etapas["local/CPU"] != 1 || a.Etapas["b/Vulkan0"] != 19 || !a.Aplicavel || math.Abs(a.Ganho-45) > 1e-6 {
		t.Fatal(a)
	}
}
func TestPreditorAprende(t *testing.T) {
	m := novoPreditor()
	x, y := atributos{1, 1}, atributos{1, 0}
	_, v, _ := m.projecao(x)
	m.aprender(x, 0)
	m.aprender(x, math.NaN())
	if m.referencia != 0 {
		t.Fatal(m)
	}
	for range 4 {
		m.aprender(x, 80)
		m.aprender(y, 20)
	}
	_, w, _ := m.projecao(x)
	if w >= v || m.valor(x) <= m.valor(y) {
		t.Fatal("ordenação")
	}
}
func TestBuscaMantemPermissoes(t *testing.T) {
	h := equipamento{Limite: 4, Cores: [][]int{{0, 4}, {1, 5}, {2, 6}, {3, 7}}}
	op := opcoes{Divisao: "manual", Nos: []escolha{{ID: "local", Papel: "CPU", Cores: []int{1, 3}, Etapas: map[string]int{"CPU": 5}}}}
	est := &estudo{Resultados: []prova{{Config: op, Nota: 10}}}
	f := func(_ string, x opcoes) (plano, prova) {
		q := x.Nos[0]
		if q.SMT || !slices.Equal(q.Cores, []int{1, 3}) || q.Etapas["CPU"] != 5 || q.Threads > 4 || x.ThreadsEntrada > 4 {
			t.Fatal(x)
		}
		r := prova{Config: x, Nota: 15}
		est.Resultados = append(est.Resultados, r)
		return plano{}, r
	}
	explorar(context.Background(), op, h, nil, preferencias{Busca: 3}, est, f)
	if len(est.Resultados) != 4 {
		t.Fatal(len(est.Resultados))
	}
}
func TestEscalaLotes(t *testing.T) {
	for limite := 1; limite <= 20; limite++ {
		n := 2
		testarLotes(opcoes{Paralelo: limite, Duplo: true, Contexto: 512}, func(_ string, op opcoes) (plano, prova) {
			if op.Paralelo != n || op.Paralelo >= limite || !op.Duplo || op.Contexto != 512 {
				t.Fatal(op)
			}
			n *= 2
			return plano{}, prova{}
		})
		if n < limite {
			t.Fatal(limite, n)
		}
	}
}
func TestCatalogoMoE(t *testing.T) {
	for _, m := range catalogo[6:8] {
		n, u := m.origem()
		if !strings.Contains(n, "Qwen3-30B-A3B") || !strings.Contains(u, m.Revisao) || !strings.HasSuffix(u, n+"?download=true") || len(m.Hash) != 64 {
			t.Fatal(m)
		}
	}
}
func TestCacheFixoExclusivo(t *testing.T) {
	base := t.TempDir() + "/cache-a-criar"
	dir, close1, err := abrirCacheFixo(base)
	if err != nil {
		t.Fatal(err)
	}
	if _, f, e := abrirCacheFixo(base); e == nil {
		f()
		t.Fatal("cache simultâneo")
	}
	close1()
	d, f, e := abrirCacheFixo(base)
	if e != nil || d != dir {
		t.Fatal(e, d)
	}
	f()
}
func TestLatenciaCancelavel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	if memoria() >= 384 && fluxoRemoto(ctx, equipamento{Limite: 1}, "READ@16") <= 0 {
		t.Fatal("amostra ausente")
	}
	cancel()
	if medirAcesso(ctx, 65536) != 0 {
		t.Fatal("cancelamento")
	}
}
func TestSondaRespeitaLimites(t *testing.T) {
	h := equipamento{Limite: 2, Cores: [][]int{{0}, {1}}}
	for _, v := range []string{"READ9", "WRITE3", "READ-1", "READ", "READ@999999", "READ@0", "READ@-1"} {
		if fluxoRemoto(context.Background(), h, v) != 0 {
			t.Fatal(v)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if medirFluxo(ctx, 1, false) != 0 {
		t.Fatal("cancelamento")
	}
}
