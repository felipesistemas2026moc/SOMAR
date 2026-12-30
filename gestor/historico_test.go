package main

import (
	"os"
	"strings"
	"testing"
)

func TestSustentavel(t *testing.T) {
	a := agenteFila{vagas: 3}
	var r retorno
	r.Dados.Tokens = 4
	a.aprender(40, r)
	if a.capacidade() != 3 || a.latenciaMS != 10 {
		t.Fatal(a)
	}
	r.Termico = leituraTermica{Sensor: "mock", Atual: 79, Limite: 80, Retomar: 60}
	a.aprender(80, r)
	if a.capacidade() != 2 || a.latenciaMS != 12.5 {
		t.Fatal(a)
	}
	r.Termico.Atual = 55
	r.Termico.Pausas = 1
	a.aprender(80, r)
	if a.capacidade() != 1 {
		t.Fatal(a)
	}
	for range 3 {
		a.aprender(20, r)
	}
	if a.capacidade() != 2 {
		t.Fatal(a)
	}
	for range 7 {
		a.aprender(20, r)
	}
	if a.capacidade() != 3 {
		t.Fatal(a)
	}
}
func TestPerfilProtegido(t *testing.T) {
	t.Setenv("SOMAR_HOME", t.TempDir())
	t.Setenv("SOMAR_HISTORY", "1")
	key := chavePerfil("host-test", "modelo-test")
	p := perfilLocal{Vagas: 2}
	p.comparar(77, 100)
	p.salvar(key)
	p = lerPerfil(key)
	p.comparar(79, 100)
	if p.Perdas != 2 || p.Vagas != 2 {
		t.Fatal(p)
	}
	p.comparar(95, 100)
	p.salvar(key)
	b, err := os.ReadFile(nomePerfil(key))
	if err != nil || strings.Contains(string(b), "host-test") || lerPerfil(key).Perdas != 0 {
		t.Fatal(err)
	}
	os.WriteFile(nomePerfil(key), []byte(`{"Data":100,"Vagas":1}`), 0600)
	if lerPerfil(key).Vagas != 0 {
		t.Fatal("expirado")
	}
	p.salvar(key)
	t.Setenv("SOMAR_HISTORY", "0")
	if lerPerfil(key).Vagas != 0 || nomePerfil(key) != "" {
		t.Fatal("desativado")
	}
}
func TestPlanoSustentavel(t *testing.T) {
	p := planoFila{Politica: "sustentavel", PCs: []pcFila{{Arquivo: "a.gguf", Slots: 2, Contexto: 512, Threads: 2}}, Teste: &testeFila{4, 16, 1}}
	if err := p.validar(); err != nil {
		t.Fatal(err)
	}
}
