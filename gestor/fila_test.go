package main

import (
	"context"
	"encoding/json"
	"io"
	"testing"
)

func TestFilaValidaCanais(t *testing.T) {
	p := planoFila{PCs: []pcFila{{Slots: 1, Contexto: 256, Arquivo: "modelo"}, {SSH: "cpu-2", Programa: "/tmp/teste/TrioIA", Slots: 1, Contexto: 512, Arquivo: "outro"}}, Teste: &testeFila{Consultas: 4, Repeticoes: 3, Tokens: 12}}
	if err := p.validar(); err != nil {
		t.Fatal(err)
	}
	for _, v := range []string{"-opcao", "c ; echo", "endereco\n", "user@host"} {
		p.PCs[1].SSH = v
		if p.validar() == nil {
			t.Fatal(v)
		}
	}
	p.PCs[1].SSH = "normal"
	for _, v := range []string{"./path", "/tmp/;echo", "/tmp/x | exec", "C:\\Projeto\\x&y"} {
		p.PCs[1].Programa = v
		if p.validar() == nil {
			t.Fatal(v)
		}
	}
	p.PCs[1].SSH = ""
	if p.validar() == nil {
		t.Fatal("duplicado")
	}
	p.PCs = p.PCs[:1]
	p.Perguntas = []string{"a"}
	if p.validar() == nil {
		t.Fatal("teste com texto pessoal")
	}
}
func TestFilaResultadosForaDeOrdem(t *testing.T) {
	// O primeiro canal devolve dois resultados invertidos.
	a, b := io.Pipe()
	c, d := io.Pipe()
	ag := &agenteFila{id: 1, vagas: 2, enc: json.NewEncoder(b), dec: json.NewDecoder(c)}
	defer a.Close()
	defer b.Close()
	defer c.Close()
	defer d.Close()
	go func() {
		dec := json.NewDecoder(a)
		enc := json.NewEncoder(d)
		var x, y trabalho
		if dec.Decode(&x) != nil || dec.Decode(&y) != nil {
			return
		}
		enc.Encode(retorno{ID: y.ID, Texto: y.Pergunta})
		enc.Encode(retorno{ID: x.ID, Texto: x.Pergunta})
		if dec.Decode(&x) == nil {
			enc.Encode(retorno{ID: x.ID, Texto: x.Pergunta})
		}
	}()
	qs := []trabalho{{Pergunta: "a"}, {Pergunta: "b"}, {Pergunta: "c"}}
	r, e := distribuir(context.Background(), []*agenteFila{ag}, qs)
	if e != nil || len(r) != 3 {
		t.Fatal(e)
	}
	for i, v := range r {
		if v.PC != 1 || v.ID != i || v.Texto != qs[i].Pergunta {
			t.Fatal(r)
		}
	}
}
func TestFilaIdentificadorInvalido(t *testing.T) {
	a, b := io.Pipe()
	c, d := io.Pipe()
	defer a.Close()
	defer b.Close()
	defer c.Close()
	defer d.Close()
	ag := &agenteFila{id: 1, vagas: 1, enc: json.NewEncoder(b), dec: json.NewDecoder(c)}
	go func() { var q trabalho; json.NewDecoder(a).Decode(&q); json.NewEncoder(d).Encode(retorno{ID: 9}) }()
	if _, e := distribuir(context.Background(), []*agenteFila{ag}, []trabalho{{}}); e == nil {
		t.Fatal("aceitou resposta inválida")
	}
}
