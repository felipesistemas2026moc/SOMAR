package main

import (
	"context"
	"slices"
	"strings"
	"testing"
)

func multigpu() equipamento {
	return equipamento{Nome: "PC", Limite: 8, Cores: [][]int{{0, 2}, {1, 3}}, GPUs: []gpu{{"Vulkan0", "A", 4096, 3100}, {"Vulkan1", "B", 8192, 7600}}}
}
func TestMultiplasGPUsPorPC(t *testing.T) {
	h := multigpu()
	x := escolha{ID: "local", Papel: "CPU,Vulkan0,Vulkan1", Etapas: map[string]int{"CPU": 5, "Vulkan0": 4, "Vulkan1": 6}, SMT: true, PorNucleo: 2}
	y := escolha{ID: "b", Papel: "CPU,Vulkan1,Vulkan0", Etapas: map[string]int{"CPU": 3, "Vulkan0": 2, "Vulkan1": 5}, Cores: []int{1}, PorNucleo: 3}
	par := &parceiro{ctx: context.Background(), id: "b", hw: h}
	par.ram.Store(4100)
	op := opcoes{Arquivo: arquivoSintetico(t), Nos: []escolha{x, y}, Divisao: "manual", Contexto: 128, Lote: 16, Micro: 16, Paralelo: 1}
	p, e := calcular(op, h, []*parceiro{par})
	if e != nil || len(p.Nos) != 6 || p.quantidade() != 2 {
		t.Fatal(p, e)
	}
	for i, d := range p.Nos {
		if d.Motor != []string{"CPU", "RPC0", "RPC1", "RPC2", "RPC3", "RPC4"}[i] || d.Etapas != []int{5, 3, 5, 2, 4, 6}[i] {
			t.Fatal(i, d)
		}
		if d.ID == "b" && (d.Threads != 3 || !slices.Equal(d.IDs, []int{1})) {
			t.Fatal(d)
		}
		if d.ID == "local" && d.Threads != 4 {
			t.Fatal(d)
		}
	}
	if p.Nos[2].Dispositivo != "Vulkan1" || p.Nos[2].Livre != 7600 || p.Nos[3].Livre != 3100 {
		t.Fatal(p)
	}
}
func TestMultiplasGPUsPermissoes(t *testing.T) {
	h, e := multigpu().oferta([]int{1}, []string{"Vulkan1"}, 4)
	if e != nil {
		t.Fatal(e)
	}
	for _, v := range []string{"CPU,Vulkan0,Vulkan1", "Vulkan1,Vulkan1", "CPU,CPU", "CPU,off", "CPU,", ",", "Vulkan1,CPU,Vulkan0"} {
		if _, e = h.resolver(escolha{Papel: v}); e == nil {
			t.Fatal(v)
		}
	}
	r, e := h.resolver(escolha{Papel: "CPU,Vulkan1", PorNucleo: 3, SMT: true})
	if e != nil || r.Dev != "CPU,Vulkan1" || r.N != 3 || !slices.Equal(r.IDs, []int{1, 3}) {
		t.Fatal(r, e)
	}
}
func TestAmostras(t *testing.T) {
	var c temposCalculo
	for _, s := range []string{"TRIO_US CPU 11", "TRIO_US CPU 9", "TRIO_US RPC0 1", "TRIO_US CPU -55", "erro 1 2", "TRIO_US RPC 0", "TRIO_US CPU a"} {
		c.adicionar(s)
	}
	r := c.retirar()
	if len(r) != 2 || r["CPU"] != 20 || r["RPC0"] != 1 || len(c.retirar()) != 0 {
		t.Fatal(r)
	}
}
func planoAjustavel() plano {
	return plano{Blocos: 19, Bytes: 800 << 20, Op: opcoes{Divisao: "adaptativa", Limiar: 20}, Nos: []destino{
		{ID: "local", Chave: "local/CPU", Motor: "CPU", Etapas: 10, Livre: 4096},
		{ID: "b", Chave: "b/Vulkan0", Motor: "RPC0", Etapas: 10, Livre: 4096},
	}}
}
func TestBalancear(t *testing.T) {
	p := planoAjustavel()
	m := map[string]int64{"CPU": 300, "RPC0": 100}
	a := recomendar(p, m)
	if !a.Aplicavel || a.Etapas["local/CPU"] != 5 || a.Etapas["b/Vulkan0"] != 15 || a.Ganho != 50 {
		t.Fatal(a)
	}
	p.Op.Limiar = 51
	if recomendar(p, m).Aplicavel {
		t.Fatal("limiar ignorado")
	}
	p.Op.Limiar = 0
	if recomendar(p, map[string]int64{"CPU": 4}).Aplicavel {
		t.Fatal("amostragem incompleta")
	}
	if recomendar(p, map[string]int64{"CPU": 100, "RPC0": 100}).Aplicavel {
		t.Fatal("proposta sem melhoria")
	}
	p.Nos[1].Livre = 300
	if recomendar(p, m).Aplicavel {
		t.Fatal("aumentou o uso apesar da falta de memória")
	}
}
func TestDistribuicaoMedida(t *testing.T) {
	// Verifica a soma e o mínimo por dispositivo mesmo com grande assimetria nos tempos.
	for n := 2; n < 70; n++ {
		p := plano{Blocos: n + 57, Bytes: 98304}
		amostras := map[string]int64{}
		for i := 0; i < n; i++ {
			k := strings.Repeat("x", i+1)
			p.Nos = append(p.Nos, destino{Chave: k, Motor: k, Livre: 4000, Etapas: 1})
			amostras[k] = int64(i*i*19 + 1)
		}
		p.Nos[0].Etapas += 58
		a := recomendar(p, amostras)
		soma := 0
		for _, d := range p.Nos {
			if a.Etapas[d.Chave] < 1 {
				t.Fatal(n, d)
			}
			soma += a.Etapas[d.Chave]
		}
		if soma != p.Blocos+1 {
			t.Fatal(n, soma)
		}
	}
}
func TestRecuperarSomenteReservaAutorizada(t *testing.T) {
	p := plano{Op: opcoes{Divisao: "manual", Nos: []escolha{{ID: "local", Papel: "off"}, {ID: "x", Papel: "CPU,Vulkan0"}, {ID: "y", Papel: "off"}, {ID: "z", Papel: "off", Reserva: "Vulkan1"}, {ID: "w", Papel: "off", Reserva: "CPU"}}}}
	var pares []*parceiro
	for _, id := range []string{"y", "z", "w"} {
		pares = append(pares, &parceiro{id: id, ctx: context.Background()})
	}
	op, n := sobreviventes(p, pares)
	if n != 1 || len(op.Nos) != 4 || op.Divisao != "memoria" || op.Nos[1].Papel != "off" || op.Nos[2].Papel != "Vulkan1" || op.Nos[3].Papel != "off" || op.Nos[0].Papel != "off" {
		t.Fatal(op, n)
	}
	if p.Op.Nos[3].Papel != "off" {
		t.Fatal("o plano original foi alterado")
	}
}
func TestQuedaSemReserva(t *testing.T) {
	p := plano{Op: opcoes{Divisao: "igual", Nos: []escolha{{ID: "local", Papel: "CPU"}, {ID: "x", Papel: "Vulkan0"}, {ID: "y", Papel: "off"}}}}
	op, n := sobreviventes(p, nil)
	if len(op.Nos) != 1 || n != 1 || op.Nos[0].Papel != "CPU" {
		t.Fatal(op, n)
	}
}
func TestFaixasVPN(t *testing.T) {
	for _, ip := range []string{"100.64.0.1", "100.127.255.254"} {
		if !vpn(ip) || !privado(ip) {
			t.Fatal(ip)
		}
	}
	for _, ip := range []string{"100.63.255.255", "100.128.0.0", "1.1.1.1", "localhost", "0.0.0.0", "127.0.0.1"} {
		if vpn(ip) || privado(ip) {
			t.Fatal(ip)
		}
	}
	if !interfaceVPN("Tailscale") || !interfaceVPN("wg0") || interfaceVPN("Ethernet") {
		t.Fatal("identificação de interface VPN")
	}
}
