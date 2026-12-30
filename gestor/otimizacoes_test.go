package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/rand"
	"net"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"
)

func TestPlanosSSE2(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for _, n := range []int{0, 1, 63, 64, 65, 127, 128, 3101, 32767, 32768} {
		a := make([]byte, n+3)
		r.Read(a)
		b, c := make([]byte, n+3), make([]byte, n+2)
		planos(b[1:], a[3:], false)
		stride := n / 64 * 16
		for i := 0; i < stride*4; i++ {
			if b[i+1] != a[3+4*(i%stride)+i/stride] {
				t.Fatal(n, i)
			}
		}
		planos(c[2:], b[1:n+1], true)
		if !bytes.Equal(a[3:], c[2:]) || b[0] != 0 || b[n+1] != 0 {
			t.Fatal(n)
		}
	}
}
func vetorTeste() []byte {
	a := make([]byte, blocoRPC)
	r := rand.New(rand.NewSource(9))
	for i := 0; i < len(a); i += 4 {
		binary.LittleEndian.PutUint32(a[i:], math.Float32bits(r.Float32()))
	}
	return a
}
func TestRPCExato(t *testing.T) {
	var x, y, e, f atomic.Int64
	var fio, recebido bytes.Buffer
	ruido := make([]byte, blocoRPC)
	rand.New(rand.NewSource(5)).Read(ruido)
	a := bytes.Join([][]byte{vetorTeste(), ruido, make([]byte, 2*blocoRPC), {1, 2, 3}}, nil)
	if err := compactar(&fio, bytes.NewReader(a), &x, &e); err != io.EOF {
		t.Fatal(err)
	}
	if binary.BigEndian.Uint16(fio.Bytes()[2:]) <= blocoRPC {
		t.Fatal("filtro ausente")
	}
	if e.Load() <= 0 || x.Load() != int64(fio.Len()) || x.Load()+e.Load() != int64(len(a)) {
		t.Fatal("contagem")
	}
	if err := expandir(&recebido, iotest.HalfReader(&fio), &y, &f); err != io.EOF || y.Load() != x.Load() || f.Load() != e.Load() || !bytes.Equal(a, recebido.Bytes()) {
		t.Fatal(err)
	}
}
func TestRPCRecusaQuadros(t *testing.T) {
	var x, y atomic.Int64
	var fio bytes.Buffer
	compactar(&fio, bytes.NewReader(make([]byte, 512)), &x, &y)
	quadro := fio.Bytes()
	curto := bytes.Clone(quadro)
	binary.BigEndian.PutUint16(curto, 511)
	longo := bytes.Clone(quadro)
	binary.BigEndian.PutUint16(longo, 513)
	sobra := append(bytes.Clone(quadro), 0)
	binary.BigEndian.PutUint16(sobra[2:], uint16(len(sobra)-4))
	for _, q := range [][]byte{{0, 0, 0, 0}, {1}, {128, 1, 0, 1}, {0, 1, 0, 2}, {0, 1, 128, 1, 0}, quadro[:len(quadro)-1], curto, longo, sobra} {
		var dst bytes.Buffer
		if err := expandir(&dst, bytes.NewReader(q), &x, &y); err == nil || errors.Is(err, io.EOF) || dst.Len() != 0 {
			t.Fatal(len(q), err)
		}
	}
}
func TestRPCBidirecional(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a, b := net.Pipe()
	c, d := net.Pipe()
	e, f := net.Pipe()
	defer a.Close()
	defer f.Close()
	fim := make(chan bool, 2)
	var x, y, z, w atomic.Int64
	go func() { ponteCompacta(ctx, b, c, &x, &y); fim <- true }()
	go func() { ponteCompacta(ctx, e, d, &z, &w); fim <- true }()
	a.SetDeadline(time.Now().Add(3 * time.Second))
	f.SetDeadline(time.Now().Add(3 * time.Second))
	for _, msg := range [][]byte{[]byte("ping"), vetorTeste(), []byte("pong")} {
		go func(c net.Conn) { c.Write(msg) }(a)
		v := make([]byte, len(msg))
		if _, err := io.ReadFull(f, v); err != nil || !bytes.Equal(msg, v) {
			t.Fatal(err)
		}
		a, f = f, a
	}
	cancel()
	for range 2 {
		select {
		case <-fim:
		case <-time.After(time.Second):
			t.Fatal("cancelamento")
		}
	}
}
func TestOrcamentoDuasVias(t *testing.T) {
	op := opcoes{Arquivo: arquivoSintetico(t), Divisao: "igual", Nos: []escolha{{ID: "local", Papel: "CPU"}}, Contexto: 128, Paralelo: 3, Lote: 16, Micro: 16}
	hw := equipamento{Cores: [][]int{{0}, {1}, {2}}, Limite: 3}
	a, e := calcular(op, hw, nil)
	if e != nil {
		t.Fatal(e)
	}
	op.Duplo = true
	p, e := calcular(op, hw, nil)
	if e != nil {
		t.Fatal(e)
	}
	if p.Nos[0].CustoMiB != 2*a.Nos[0].CustoMiB {
		t.Fatal(p)
	}
	x, y := p.Local.via(true, 0), p.Local.via(true, 1)
	if x.N != 2 || y.N != 1 || !slices.Equal(x.IDs, []int{0, 1}) || !slices.Equal(y.IDs, []int{2}) {
		t.Fatal(x, y)
	}
	op.Paralelo = 1
	if _, e = calcular(op, hw, nil); e == nil {
		t.Fatal("uma consulta")
	}
	op.Paralelo = 2
	op.Nos[0].Threads = 1
	if _, e = calcular(op, hw, nil); e == nil {
		t.Fatal("uma thread")
	}
}
func TestRascunhoCPU(t *testing.T) {
	op := opcoes{Arquivo: arquivoSintetico(t), Rascunho: arquivoSintetico(t), Divisao: "igual", Nos: []escolha{{ID: "local", Papel: "CPU"}}, Contexto: 128, Paralelo: 1, Lote: 16, Micro: 16, Economico: true, Reempacotar: true}
	hw := equipamento{Cores: [][]int{{0}}, Limite: 1}
	p, e := calcular(op, hw, nil)
	if e != nil || p.RascunhoMiB < 256 || p.Op.Propostas != 3 {
		t.Fatal(p, e)
	}
	args := strings.Join(p.Op.argumentosExtras(1), " ")
	for _, s := range []string{"--repack", "--cache-ram 0", "--spec-draft-device none", "--spec-draft-n-max 3", "--spec-draft-ngl 0"} {
		if !strings.Contains(args, s) {
			t.Fatal(s)
		}
	}
	for i := range 4 {
		v := op
		switch i {
		case 0:
			v.Antecipar = true
		case 1:
			v.Propostas = 16
		case 2:
			v.Rascunho = op.Arquivo
		case 3:
			v.Rascunho = "invalido"
		}
		if _, e := calcular(v, hw, nil); e == nil {
			t.Fatal(i)
		}
	}
}
func TestRedeFixa(t *testing.T) {
	par := &parceiro{}
	par.latencia.Store(20)
	p := plano{Blocos: 19, Bytes: 4096, Nos: []destino{{Motor: "CPU", Chave: "a", Etapas: 10, Livre: 1024}, {Motor: "RPC0", Chave: "b", par: par, Etapas: 10, Livre: 1024}}}
	m := map[string]int64{"CPU": 300, "RPC0": 150}
	custo := parcelaRede(p, m, map[string]int64{"RPC0": 3})
	if custo["b"] != 60 || temposVariaveis(p, m, custo)["RPC0"] != 90 {
		t.Fatal(custo)
	}
	a := ajustarRede(p, m, custo)
	if a.Etapas["a"] != 6 || a.Etapas["b"] != 14 || !a.Aplicavel {
		t.Fatal(a)
	}
	par.latencia.Store(math.MaxInt64)
	if parcelaRede(p, m, map[string]int64{"RPC0": 4})["b"] != 75 {
		t.Fatal("RTT atípico")
	}
}
func TestNegociacao05(t *testing.T) {
	d := destino{par: &parceiro{}}
	p := plano{Op: opcoes{Comprimir: true}, Nos: []destino{d}}
	if p.prepararExtras() == nil {
		t.Fatal("aceitou compressão sem suporte")
	}
	p.Nos[0].par.hw.Expansoes = true
	if err := p.prepararExtras(); err != nil {
		t.Fatal(err)
	}
}
func BenchmarkPlanosSSE2(b *testing.B) {
	src, dst := vetorTeste(), make([]byte, blocoRPC)
	b.SetBytes(blocoRPC)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		planos(dst, src, false)
	}
}
func TestComparacaoMantemCortes(t *testing.T) {
	hw := equipamento{Cores: [][]int{{0}, {1}}, Limite: 2, Expansoes: true}
	par := &parceiro{ctx: context.Background(), id: "aux", hw: hw}
	par.ram.Store(2000)
	op := opcoes{Divisao: "adaptativa", Nos: []escolha{{ID: "local", Papel: "CPU"}, {ID: "aux", Papel: "CPU"}}, Contexto: 128, Paralelo: 2, Lote: 16, Micro: 16}
	calcularComCarga := func(op opcoes) plano {
		p, e := calcularMapa(op, hw, []*parceiro{par}, mapaModelo{blocos: 24}, 1024*1024, 1, 2000)
		if e != nil {
			t.Fatal(e)
		}
		return p
	}
	a := calcularComCarga(op)
	par.uso.Store(92)
	par.ram.Store(6000)
	b := a.comCortes()
	b.Comprimir = true
	c := calcularComCarga(b)
	if c.Nos[0].Etapas != a.Nos[0].Etapas || c.Op.Divisao != "adaptativa" || !c.Op.Comprimir || a.Op.distribuicao != nil {
		t.Fatal(c)
	}
}
