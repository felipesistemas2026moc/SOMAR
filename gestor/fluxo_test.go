package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestFluxoBloqueiaPedidoIncompleto(t *testing.T) {
	c := controle{ctx: context.Background()}
	for _, p := range []pedido{
		{Repetir: 1},
		{Fluxo: json.RawMessage("{}")},
		{Fluxo: json.RawMessage("{}"), Repetir: 21},
		{Fluxo: json.RawMessage("{}"), Repetir: 1, Perguntas: make([]string, 33)},
		{Fluxo: json.RawMessage("{}"), Repetir: 1, Perguntas: []string{strings.Repeat("x", 4097)}},
	} {
		p.Acao = "fluxo"
		if err := c.acao(p); err == nil || c.view.Operacao != "" {
			t.Fatal("pedido inválido agendado")
		}
	}
}
func TestFluxoNaoDisputaMotorDoPainel(t *testing.T) {
	c := controle{ctx: context.Background(), s: &sessao{}}
	p := pedido{Acao: "fluxo", Repetir: 1, Fluxo: json.RawMessage("{}")}
	if err := c.acao(p); err == nil || !strings.Contains(err.Error(), "descarregue") {
		t.Fatal(err)
	}
	c.s = nil
	c.view.Operacao = "otimizacao"
	if err := c.acao(p); err == nil || c.view.Operacao != "otimizacao" {
		t.Fatal(err)
	}
}
func TestFluxoIncluiComando(t *testing.T) {
	if ferramentas["fluxo"] != "fluxo.py" || !strings.Contains(html, "flowResults") || !strings.Contains(html, "flowThree") {
		t.Fatal("painel incompleto")
	}
}
