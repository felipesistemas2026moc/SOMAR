package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"io"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestConvite(t *testing.T) {
	for _, ip := range []string{"0.0.0.0", "127.0.0.1", "8.8.8.8", "::1", "172.32.0.1", "192.169.0.1"} {
		if privado(ip) {
			t.Fatalf("IP não privado aceito %s", ip)
		}
	}
	for _, ip := range []string{"10.1.0.3", "172.16.0.1", "192.168.1.5"} {
		if !privado(ip) {
			t.Fatal(ip)
		}
	}
	cert, err := certificado()
	if err != nil {
		t.Fatal(err)
	}
	der := cert.Certificate[0]
	fingerprint := marca(der)
	token := segredo()
	code := strings.ToLower(fingerprint + "-" + token)
	node, err := novoAuxiliar("10.77.192.55 " + code)
	if err != nil || node.senha != token || node.cfg.MinVersion != tls.VersionTLS12 {
		t.Fatal("convite não preservado", err)
	}
	check := node.cfg.VerifyConnection
	if check == nil || check(tls.ConnectionState{}) == nil {
		t.Fatal("certificado ausente")
	}
	state := tls.ConnectionState{PeerCertificates: []*x509.Certificate{{Raw: der}}}
	if err := check(state); err != nil {
		t.Fatal(err)
	}
	state.PeerCertificates[0].Raw = []byte("outro")
	if check(state) == nil {
		t.Fatal("identidade divergente foi aceita")
	}
	if _, err = novoAuxiliar("10.77.192.55 TEST"); err == nil {
		t.Fatal("convite incompleto")
	}
}

func TestCabecalhoBinario(t *testing.T) {
	a, b := net.Pipe()
	defer a.Close()
	defer b.Close()
	go io.WriteString(b, "DATA abc\n\x00\x01\x02")
	head, err := linha(a, time.Second)
	if err != nil || head != "DATA abc" {
		t.Fatal(head, err)
	}
	buf := make([]byte, 3)
	if _, err = io.ReadFull(a, buf); err != nil || !bytes.Equal(buf, []byte{0, 1, 2}) {
		t.Fatal("bytes de RPC consumidos pelo controle")
	}
}

func TestPonte(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	a, origem := net.Pipe()
	b, destino := net.Pipe()
	defer origem.Close()
	defer destino.Close()
	var soma atomic.Int64
	fim := make(chan struct{})
	go func() { ponte(ctx, a, b, &soma); close(fim) }()
	for i := 0; i < 2; i++ {
		payload := bytes.Repeat([]byte{0, 1, 2, 3, 4, 255}, 4096)
		go func(w net.Conn) { w.Write(payload) }(origem)
		buf := make([]byte, len(payload))
		if _, e := io.ReadFull(destino, buf); e != nil || !bytes.Equal(buf, payload) {
			t.Fatal(e)
		}
		origem, destino = destino, origem
	}
	cancel()
	select {
	case <-fim:
	case <-time.After(time.Second):
		t.Fatal("ponte não encerrou")
	}
	if soma.Load() != 49152 {
		t.Fatal(soma.Load())
	}
}

func arquivoSintetico(t *testing.T) string { return sintetico(t, 24) }
func sintetico(t *testing.T, quantidade uint32) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "teste.gguf")
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	for _, x := range []any{uint32(3), uint64(291), uint64(1), uint64(17)} {
		binary.Write(&buf, binary.LittleEndian, x)
	}
	buf.WriteString("qwen2.block_count")
	binary.Write(&buf, binary.LittleEndian, uint32(4))
	binary.Write(&buf, binary.LittleEndian, quantidade)
	if err := os.WriteFile(path, buf.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}
func TestPlanoGGUF(t *testing.T) {
	path := arquivoSintetico(t)
	pares := [2]*parceiro{{ctx: context.Background()}, {ctx: context.Background()}}
	for _, node := range pares {
		node.ram.Store(4096)
	}
	hw := equipamento{Limite: 512, Cores: [][]int{{0, 1}, {2, 3}}}
	pares[0].id = "a"
	pares[1].id = "b"
	pares[0].hw = hw
	pares[1].hw = hw
	op := opcoes{Arquivo: path, Nos: []escolha{{ID: "local", Papel: "CPU"}, {ID: "a", Papel: "CPU"}, {ID: "b", Papel: "CPU"}}, Divisao: "igual", Lote: 128, Micro: 128, Contexto: 2048, Paralelo: 2}
	p, err := calcular(op, hw, pares[:])
	if err != nil || p.Nos[0].Etapas != 8 || p.Nos[1].Etapas != 9 || p.Nos[2].Etapas != 8 {
		t.Fatal(err, p.Nos)
	}
	if _, err := calcular(op, hw, nil); err == nil {
		t.Fatal("carga com auxiliares ausentes")
	}
	if err := os.WriteFile(path, []byte("xxxx"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := blocos(path); err == nil {
		t.Fatal("GGUF inválido")
	}
}

func TestNucleosEThreads(t *testing.T) {
	h := equipamento{Limite: 512, Cores: [][]int{{1, 7}, {2, 8}, {3, 9}, {4}}}
	for _, tc := range []struct {
		e   escolha
		ids []int
		n   int
	}{
		{escolha{Papel: "CPU", Cores: []int{0, 2}, PorNucleo: 3}, []int{1, 3}, 6},
		{escolha{Papel: "CPU", Cores: []int{1, 3}, SMT: true}, []int{2, 8, 4}, 3},
		{escolha{Papel: "CPU", Threads: 2, PorNucleo: 4}, []int{1, 2, 3, 4}, 2},
		{escolha{Papel: "CPU", Threads: 512, Cores: []int{2}}, []int{3}, 512},
	} {
		r, e := h.resolver(tc.e)
		if e != nil || !slices.Equal(r.IDs, tc.ids) || r.N != tc.n {
			t.Fatal(tc, r, e)
		}
	}
}
func TestRecursosDoAuxiliar(t *testing.T) {
	h := equipamento{Limite: 512, Cores: [][]int{{0, 1}, {2, 3}, {4, 5}}, GPUs: []gpu{{"Vulkan0", "A", 4096, 3000}, {"Vulkan1", "B", 8192, 7000}}}
	oferta, e := h.oferta([]int{2}, []string{"Vulkan1"}, 4)
	if e != nil {
		t.Fatal(e)
	}
	for _, req := range []escolha{
		{Papel: "Vulkan0"}, {Papel: "GPU"}, {Papel: "CPU", Cores: []int{0, 0}}, {Papel: "CPU", Cores: []int{1}}, {Papel: "CPU", PorNucleo: 5}, {Papel: "CPU", Threads: 5},
	} {
		if _, err := oferta.resolver(req); err == nil {
			t.Fatalf("aceitou recurso não autorizado %v", req)
		}
	}
	r, err := oferta.resolver(escolha{Papel: "Vulkan1", Cores: []int{0}, SMT: true, PorNucleo: 4})
	if err != nil || !slices.Equal(r.IDs, []int{4, 5}) || r.N != 4 || r.Dev != "Vulkan1" || oferta.livre(r.Dev, 200) != 7000 {
		t.Fatal(r, err)
	}
	cpu, e := h.oferta(nil, []string{}, 0)
	if e != nil || len(cpu.GPUs) != 0 || len(h.GPUs) != 2 {
		t.Fatal(e)
	}
}
func TestDistribuicaoManual(t *testing.T) {
	hw := equipamento{Limite: 512, Cores: [][]int{{0}}}
	a := &parceiro{ctx: context.Background(), id: "a", hw: hw}
	b := &parceiro{ctx: context.Background(), id: "b", hw: hw}
	b.hw.GPUs = []gpu{{"Vulkan0", "teste", 4096, 3072}}
	pares := []*parceiro{a, b}
	op := opcoes{Arquivo: arquivoSintetico(t), Divisao: "manual", Nos: []escolha{{ID: "local", Papel: "off"}, {ID: "a", Papel: "CPU", Peso: 10}, {ID: "b", Papel: "Vulkan0", Peso: 15}, {ID: "c", Papel: "off"}}, Contexto: 2048, Paralelo: 4, Lote: 256, Micro: 128}
	p, e := calcular(op, hw, pares)
	if e != nil || len(p.Nos) != 2 || p.Nos[0].Etapas != 10 || p.Nos[1].Etapas != 15 || p.Nos[1].Livre != 3072 || p.Local.N != 1 {
		t.Fatal(e, p)
	}
	op.Nos[1].Peso = 9
	if _, e = calcular(op, hw, pares); e == nil {
		t.Error("soma incompleta aceita")
	}
	op.Nos[1].Papel = "off"
	op.Nos[2].Papel = "off"
	if _, e = calcular(op, hw, pares); e == nil {
		t.Error("nenhum recurso ativo")
	}
	op.Nos[0].Papel = "CPU"
	op.Nos[0].Peso = 25
	if p, e = calcular(op, hw, nil); e != nil || len(p.Nos) != 1 || p.Nos[0].Etapas != 25 {
		t.Fatal(e, p)
	}
	op.Paralelo = 1 << 30
	if _, e = calcular(op, hw, nil); e == nil {
		t.Error("contexto total excede motor")
	}
}
func TestQuantidadeDispositivos(t *testing.T) {
	hw := equipamento{Limite: 512, Cores: [][]int{{0}}}
	op := opcoes{Arquivo: sintetico(t, maxDispositivos+24), Divisao: "igual", Nos: []escolha{{ID: "local", Papel: "CPU"}}, Contexto: 2048, Paralelo: 1, Lote: 128, Micro: 128}
	var peers []*parceiro
	for i := 0; i < maxDispositivos+1; i++ {
		id := strconv.Itoa(i)
		peers = append(peers, &parceiro{ctx: context.Background(), id: id, hw: hw})
		op.Nos = append(op.Nos, escolha{ID: id, Papel: "CPU"})
	}
	if _, e := calcular(op, hw, peers); e == nil {
		t.Fatal("excedeu limite físico do motor")
	}
	op.Nos[len(op.Nos)-1].Papel = "off"
	p, e := calcular(op, hw, peers)
	if e != nil || len(p.Nos) != maxDispositivos+1 {
		t.Fatal(e, p)
	}
	soma := 0
	for _, d := range p.Nos {
		if d.Etapas == 0 {
			t.Fatal(d)
		}
		soma += d.Etapas
	}
	if soma != maxDispositivos+25 {
		t.Fatal(soma)
	}
}
func TestModeloEmPartes(t *testing.T) {
	dir := t.TempDir()
	primeira := filepath.Join(dir, "modelo-00001-of-00002.gguf")
	segunda := filepath.Join(dir, "modelo-00002-of-00002.gguf")
	if e := os.WriteFile(primeira, []byte("1234"), 0600); e != nil {
		t.Fatal(e)
	}
	if _, _, e := tamanhoModelo(primeira); e == nil {
		t.Error("parte ausente")
	}
	if e := os.WriteFile(segunda, []byte("56789"), 0600); e != nil {
		t.Fatal(e)
	}
	if _, _, e := tamanhoModelo(segunda); e == nil {
		t.Error("não é primeira parte")
	}
	if size, n, e := tamanhoModelo(primeira); e != nil || size != 9 || n != 2 {
		t.Fatal(size, n, e)
	}
}
