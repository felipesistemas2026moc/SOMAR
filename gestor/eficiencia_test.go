package main

import (
	"context"
	"encoding/json"
	"io"
	"slices"
	"strings"
	"testing"
)

func TestEstimativaComPrimeiraEmissao(t *testing.T) {
	p := prova{PrimeiroMS: 200, EntradaReal: 40, GeracaoTPS: 20, Velocidade: 11}
	if p.estimar(80, 1) != 400 || p.estimar(80, 13) != 1000 {
		t.Fatal(p)
	}
	p.PrevisaoMS = p.estimar(80, 13)
	if p.nota("duracao") != 1 {
		t.Fatal(p)
	}
	p.GeracaoTPS = 0
	if p.estimar(80, 2) != 0 || p.estimar(80, 1) != 400 || p.estimar(0, 1) != 0 {
		t.Fatal(p)
	}
	p.EntradaReal = 0
	if p.estimar(40, 1) != 0 {
		t.Fatal(p)
	}
}

func TestPausaComHisterese(t *testing.T) {
	for _, v := range []struct {
		cfg    string
		hi, lo float64
	}{{"", 82, 66}, {"0", 0, 0}, {"90,70", 90, 70}, {"12,12", 82, 66}, {"abc", 82, 66}} {
		hi, lo := limitesTermicos(v.cfg)
		if hi != v.hi || lo != v.lo {
			t.Fatal(v)
		}
	}
	v := leituraTermica{Limite: 82, Retomar: 66}
	pausa := false
	for _, x := range []struct {
		temp     float64
		esperado bool
	}{{81, false}, {82, true}, {75, true}, {66, false}, {70, false}} {
		v.Atual = x.temp
		pausa = v.pausar(pausa)
		if pausa != x.esperado {
			t.Fatal(x)
		}
	}
}

func TestOrdemMistaSemPerda(t *testing.T) {
	qs := []trabalho{{Tokens: 4}, {Tokens: 16}, {Tokens: 4}, {Tokens: 32}, {Tokens: 8}}
	if !slices.Equal(ordemFila(qs, "dinamica"), []int{0, 1, 2, 3, 4}) {
		t.Fatal("FIFO")
	}
	plano := ordemFila(qs, "adaptativa")
	if !slices.Equal(plano, []int{3, 1, 4, 0, 2}) {
		t.Fatal(plano)
	}
	var saida []int
	for _, curta := range []bool{false, true, false, true, false} {
		var id int
		id, plano = escolherIndice(plano, qs, curta)
		saida = append(saida, id)
	}
	if !slices.Equal(saida, []int{3, 2, 1, 0, 4}) {
		t.Fatal(saida)
	}
}

func TestFilaLimites(t *testing.T) {
	p := planoFila{PCs: []pcFila{{Arquivo: "q", Contexto: 128, Slots: 1}}, Teste: &testeFila{Consultas: 2, Repeticoes: 1, Tokens: 16}, Politica: "adaptativa", Limites: []int{4, 16}}
	if err := p.validar(); err != nil {
		t.Fatal(err)
	}
	for _, v := range [][]int{{4, -1}, {0, 1}, {8, 17}, {4}} {
		p.Limites = v
		if p.validar() == nil {
			t.Fatal(v)
		}
	}
	p.Limites = nil
	p.Politica = "desconhecida"
	if p.validar() == nil {
		t.Fatal("política")
	}
}

func TestFilaPrioridadeMantemPerguntas(t *testing.T) {
	a, b := io.Pipe()
	c, d := io.Pipe()
	defer a.Close()
	defer b.Close()
	defer c.Close()
	defer d.Close()
	ag := &agenteFila{id: 1, vagas: 1, enc: json.NewEncoder(b), dec: json.NewDecoder(c)}
	seq := make(chan int, 3)
	go func() {
		dec, enc := json.NewDecoder(a), json.NewEncoder(d)
		for range 3 {
			var x trabalho
			if dec.Decode(&x) != nil {
				return
			}
			seq <- x.ID
			if enc.Encode(retorno{ID: x.ID, Texto: x.Pergunta}) != nil {
				return
			}
		}
	}()
	qs := []trabalho{{Pergunta: "a", Geracao: geracao{Tokens: 1}}, {Pergunta: "b", Geracao: geracao{Tokens: 4}}, {Pergunta: "c", Geracao: geracao{Tokens: 3}}}
	r, e := agendar(context.Background(), []*agenteFila{ag}, qs, "longas")
	if e != nil || <-seq != 1 || <-seq != 2 || <-seq != 0 {
		t.Fatal(e)
	}
	for i, v := range r {
		if v.Texto != qs[i].Pergunta || v.ID != i || v.PC != 1 {
			t.Fatal(r)
		}
	}
}

func TestExportacaoPrivada(t *testing.T) {
	op := opcoes{Arquivo: "privado.gguf", Paralelo: 1, Cache: "f16", Micro: 128, Lote: 128}
	p := plano{Op: op, Local: recursos{N: 6, IDs: []int{0, 1, 2, 3, 4, 5}}, Nos: []destino{{ID: "local", Dispositivo: "CPU"}}}
	pref := preferencias{consultas: 1}
	if !bancadaLocal(p, op, pref) {
		t.Fatal(p)
	}
	r := prova{Nome: "privado", Amostras: []float64{25}, fases: []map[string]float64{{"tt": 10, "pp": 100, "g": 50, "pn": 41}}}
	b := exportarMedidas(p, &r, 1, 1, 16)
	if !json.Valid(b) || strings.Contains(string(b), "privado") || !strings.Contains(string(b), `"dt":640`) {
		t.Fatal(string(b))
	}
	r.PausaLocal = 1
	if exportarMedidas(p, &r, 1, 1, 16) != nil {
		t.Fatal("misturou pausa")
	}
	op.Micro = 32
	if bancadaLocal(p, op, pref) {
		t.Fatal("misturou microlotes")
	}
	if precisao("") != "f16" || p.Op.modoCarga() != "mmap" || (opcoes{Residente: true}).modoCarga() != "none" {
		t.Fatal("configuração")
	}
}
