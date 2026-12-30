package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestIndiceGGUF(t *testing.T) {
	var b bytes.Buffer
	num := func(n any) {
		if err := binary.Write(&b, binary.LittleEndian, n); err != nil {
			t.Fatal(err)
		}
	}
	texto := func(s string) { num(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	num(uint32(3))
	num(uint64(4))
	num(uint64(5))
	texto("general.architecture")
	num(uint32(8))
	texto("llama")
	for k, v := range map[string]uint32{"block_count": 2, "embedding_length": 512, "attention.head_count": 8, "attention.head_count_kv": 2} {
		texto("llama." + k)
		num(uint32(4))
		num(v)
	}
	for i, name := range []string{"output.weight", "blk.1.attn.weight", "token_embd.weight", "blk.0.attn.weight"} {
		texto(name)
		num(uint32(1))
		num(uint64(2))
		num(uint32(0))
		num([]uint64{224, 96, 0, 32}[i])
	}
	head := (b.Len() + 31) / 32 * 32
	m, e := lerMapa(&b, int64(head+288))
	if e != nil || !m.detalhado || m.kvLinha != 128 || m.entrada != int64(head+32) || !slices.Equal(m.pesos, []int64{64, 128, 64}) {
		t.Fatal(e, m)
	}
}
func TestCacheDoContexto(t *testing.T) {
	m := mapaModelo{kvLinha: 128}
	for k, v := range map[string]float64{"f16": 24, "f16_q8": 18.375, "q8_0": 12.75, "q4_0": 6.75} {
		if x := m.kvPorBloco(opcoes{Cache: k, Contexto: 1024, Paralelo: 2}) * 24; x != v {
			t.Fatal(k, x)
		}
	}
	if _, e := calcularMapa(opcoes{Cache: "nao suportado"}, equipamento{}, nil, m, 0, 1, 0); e == nil {
		t.Fatal("precisão inválida aceita")
	}
}
func TestSomaCompartilhada(t *testing.T) {
	hw := multigpu()
	hw.UMA = map[string]bool{"Vulkan0": true}
	op := opcoes{Contexto: 2048, Paralelo: 1, Lote: 128, Micro: 64, Divisao: "capacidade", Nos: []escolha{{ID: "local", Papel: "CPU,Vulkan0"}}}
	p, err := calcularMapa(op, hw, nil, mapaModelo{blocos: 24, kvLinha: 128}, 3200<<20, 1, 4096)
	if err != nil || !p.Alerta || p.Nos[0].OrcamentoMiB+p.Nos[1].OrcamentoMiB > 4096*.8-512+.001 {
		t.Fatal(err, p)
	}
}
func TestUsuarioSoCoordena(t *testing.T) {
	h := multigpu()
	par := &parceiro{ctx: context.Background(), hw: h, id: "a"}
	par.ram.Store(9000)
	op := opcoes{Contexto: 512, Paralelo: 1, Lote: 64, Micro: 32, SaidaLocal: true, Divisao: "capacidade", Nos: []escolha{{ID: "local", Papel: "off"}, {ID: "a", Papel: "CPU"}}}
	m := mapaModelo{blocos: 1, entrada: 500 << 20, pesos: []int64{100 << 20, 100 << 20}, detalhado: true}
	p, err := calcularMapa(op, h, []*parceiro{par}, m, 700<<20, 1, 600)
	if err != nil || p.Retorno || !p.Alerta || p.FaltaLocalMiB <= 0 {
		t.Fatal(err, p)
	}
}
func TestSaidaVoltaAoCoordenador(t *testing.T) {
	h := multigpu()
	par := &parceiro{ctx: context.Background(), hw: h, id: "b"}
	par.ram.Store(8192)
	op := opcoes{Divisao: "manual", Contexto: 512, Paralelo: 1, Lote: 64, Micro: 32, Nos: []escolha{{ID: "local", Papel: "CPU", Peso: 1}, {ID: "b", Papel: "CPU", Peso: 2}}}
	m := mapaModelo{blocos: 2, kvLinha: 128, detalhado: true, pesos: []int64{100 << 20, 100 << 20, 450 << 20}}
	for _, v := range []bool{true, false} {
		op.SaidaLocal = v
		p, e := calcularMapa(op, h, []*parceiro{par}, m, 650<<20, 1, 8192)
		if e != nil || p.Retorno != v || math.Abs(p.custo(0, 3)-(650*1.12+.5)) > .001 {
			t.Fatal(e, p)
		}
		if (p.Nos[0].CustoMiB > 450) != v {
			t.Fatal(p.Nos)
		}
	}
}
func TestDistribuicoesContraBuscaExaustiva(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for caso := 0; caso < 300; caso++ {
		n := 3 + rng.Intn(24)
		p := plano{Blocos: n - 1, Retorno: caso%2 == 0, Op: opcoes{Contexto: 2048, Paralelo: 1}, mapa: mapaModelo{detalhado: true, kvLinha: 128, blocos: n - 1}}
		for range n {
			p.mapa.pesos = append(p.mapa.pesos, int64(1+rng.Intn(60))<<20)
		}
		tempo := map[string]int64{}
		for i := range 3 {
			k := fmt.Sprint(i)
			p.Nos = append(p.Nos, destino{Chave: k, Motor: k, OrcamentoMiB: float64(20 + rng.Intn(500)), Etapas: 1})
			tempo[k] = int64(1 + rng.Intn(6))
		}
		p.custos()
		pico := math.Inf(1)
		soma := math.Inf(1)
		custo := func(i, j int) float64 {
			return max(p.custo(0, i)/p.Nos[0].OrcamentoMiB, p.custo(i, j)/p.Nos[1].OrcamentoMiB, p.custo(j, n)/p.Nos[2].OrcamentoMiB)
		}
		tempoTotal := func(i, j int) float64 {
			return float64(int64(i)*tempo["0"] + int64(j-i)*tempo["1"] + int64(n-j)*tempo["2"])
		}
		for i := 1; i < n-1; i++ {
			for j := i + 1; j < n; j++ {
				c := custo(i, j)
				pico = min(pico, c)
				if c <= 1 {
					soma = min(soma, tempoTotal(i, j))
				}
			}
		}
		seq := sequencia(p, tempo)
		if math.IsInf(soma, 1) != (seq == nil) {
			t.Fatal(caso, soma, seq)
		}
		if seq != nil {
			i, j := seq["0"], seq["0"]+seq["1"]
			if custo(i, j) > 1 || tempoTotal(i, j) != soma || j+seq["2"] != n {
				t.Fatal(caso, seq, soma)
			}
		}
		p.distribuirCapacidade()
		i, j := p.Nos[0].Etapas, p.Nos[0].Etapas+p.Nos[1].Etapas
		if math.Abs(custo(i, j)-pico) > 1e-8 || i < 1 || i >= j || j >= n || j+p.Nos[2].Etapas != n {
			t.Fatal(caso, pico, p.Nos)
		}
	}
}
func TestAmostraSemReuso(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var p map[string]any
		if json.NewDecoder(r.Body).Decode(&p) != nil || p["cache_prompt"] != false || p["ignore_eos"] != true || p["seed"] != float64(42) {
			t.Error("parâmetros diferentes")
		}
		fmt.Fprintln(w, `data: {"content":"ok"}`)
		fmt.Fprintln(w, `data: {"stop":true,"timings":{"predicted_n":4}}`)
	}))
	defer srv.Close()
	s := sessao{base: srv.URL, http: srv.Client(), plano: plano{Op: opcoes{Paralelo: 2}}}
	if _, e := s.amostra(context.Background(), 8, 0); e == nil {
		t.Error("amostra parcial aceita")
	}
	if taxa, ms, e := s.rodada(context.Background(), 4, 3); e != nil || taxa <= 0 || ms <= 0 {
		t.Fatal(e, taxa, ms)
	}
	ctx, stop := context.WithCancel(context.Background())
	stop()
	if _, _, e := s.rodada(ctx, 4, 3); e == nil {
		t.Error("cancelamento ignorado")
	}
}
func TestMediana(t *testing.T) {
	x := []float64{45, 2, 7, 8}
	if mediana(x) != 7.5 || mediana(x[:3]) != 7 || x[0] != 45 {
		t.Fatal(x)
	}
}
func TestFixarPreservaReservas(t *testing.T) {
	p := plano{Op: opcoes{Divisao: "adaptativa", Nos: []escolha{{ID: "local", Papel: "CPU,Vulkan0"}, {ID: "r", Papel: "off", Reserva: "CPU"}}}, Nos: []destino{{ID: "local", Dispositivo: "CPU", Etapas: 8}, {ID: "local", Dispositivo: "Vulkan0", Etapas: 17}}}
	a := fixar(p)
	b := subconjunto(a, "local", "CPU")
	d := variarCPU(b, 0, 3)
	if a.Divisao != "manual" || a.Nos[0].Etapas["Vulkan0"] != 17 || a.Nos[0].Papel != "CPU,Vulkan0" || d.Nos[1].Reserva != "CPU" || p.Op.Nos[0].Etapas != nil || b.Nos[0].Threads != 0 {
		t.Fatal(a, b, d)
	}
}
func TestSomenteConviteExplicitoDeTunel(t *testing.T) {
	code := segredo() + segredo() + "ABCD"
	if _, e := novoAuxiliar(local + " " + code); e == nil {
		t.Fatal("loopback direto aceito")
	}
	a, e := novoAuxiliar(tunel + " " + code)
	if e != nil || a.ip != local || a.cfg.VerifyConnection == nil {
		t.Fatal(e)
	}
}
func TestModuloEUMA(t *testing.T) {
	var h equipamento
	detalharHardware(&h, "loaded CPU backend from libggml-cpu-haswell.so\nggml_vulkan: 1 = GPU | uma: 1 | foo\nggml_vulkan: 2 = GPU | uma: 0 | foo")
	if h.Modulo != "haswell" || !h.UMA["Vulkan1"] || h.UMA["Vulkan2"] {
		t.Fatal(h)
	}
}
func TestCatalogoCompacto(t *testing.T) {
	m := catalogo[5] // posição de 32-IQ2 nos clientes 0.5
	nome, _ := m.origem()
	if nome != "Qwen2.5-32B-Instruct-IQ2_XXS.gguf" || m.Tamanho != 9028250496 || len(m.Hash) != 64 {
		t.Fatal(m)
	}
}

func TestLimiteDeContexto(t *testing.T) {
	m := mapaModelo{blocos: 24, kvLinha: 128, contexto: 32768}
	p := plano{mapa: m, Bytes: 100 << 20, Blocos: 24, Op: opcoes{Contexto: 512, Paralelo: 1}, Nos: []destino{{Etapas: 25, OrcamentoMiB: 136.001}}}
	p.custos()
	p.conferir()
	if p.Contextos["f16"] != 2048 || p.Contextos["q8_0"] <= p.Contextos["f16"] || p.Contextos["q4_0"] <= p.Contextos["q8_0"] || p.KVMiB != 6 {
		t.Fatal(p.Contextos, p.KVMiB)
	}
	p.Op.Paralelo = 2
	p.custos()
	p.conferir()
	if p.Contextos["f16"] != 1024 {
		t.Fatal(p.Contextos)
	}
	p.Nos[0].OrcamentoMiB = 1 << 18
	p.conferir()
	if p.Contextos["q4_0"] != 32768 {
		t.Fatal(p.Contextos)
	}
}
func TestMemoriaAtualizadaAntesDaProximaProva(t *testing.T) {
	ctx, stop := context.WithTimeout(context.Background(), 2*time.Second)
	defer stop()
	a, b := net.Pipe()
	defer a.Close()
	defer b.Close()
	par := &parceiro{ctx: ctx, hw: equipamento{Sonda: true}, canal: a}
	par.ram.Store(24)
	_, cancel := context.WithCancel(ctx)
	s := &sessao{cancelar: cancel, http: http.DefaultClient, plano: plano{Nos: []destino{
		{par: par, Dispositivo: "CPU", item: escolha{Papel: "CPU,Vulkan0"}},
		{par: par, Dispositivo: "Vulkan0", item: escolha{Papel: "CPU,Vulkan0"}},
	}}}
	done := make(chan struct{})
	go func() { liberarProva(ctx, s); close(done) }()
	if msg, e := linha(b, time.Second); e != nil || msg != "STOP" {
		t.Fatal(msg, e)
	}
	msg, e := linha(b, time.Second)
	if e != nil || !strings.HasPrefix(msg, "FREE ") {
		t.Fatal(msg, e)
	}
	ch, ok := par.respostas.Load(strings.TrimPrefix(msg, "FREE "))
	if !ok {
		t.Fatal("pedido não registrado")
	}
	ch.(chan string) <- "5096"
	<-done
	if par.ram.Load() != 5096 {
		t.Fatal("memória antiga")
	}
}
