package main

import (
	"bytes"
	"io"
	"math"
	"sync/atomic"
	"testing"
	"time"
)

func TestRedeObservaSemAnteciparAlvo(t *testing.T) {
	r := novaRede()
	p := novoPreditor()
	x := atributos{1, 0, 1, 0, 0, 0, 1, 1, 1}
	inicial := *r
	for i := range 8 {
		if r.ativa() {
			t.Fatal("influência sem três previsões fora do treino")
		}
		r.observar(p, x, float64(10+i))
	}
	if r.comparacoes != 3 || r.passos != 8 || r.pesos == inicial.pesos {
		t.Fatal(r)
	}
	r.erroRede = 3
	r.erroBase = 1
	if r.ativa() || r.prioridade(p, x) != p.valor(x) {
		t.Fatal("sobrepôs a base")
	}
	r.erroRede = .5
	if !r.ativa() || math.IsNaN(r.prioridade(p, x)) {
		t.Fatal(r)
	}
	r.observar(p, x, math.NaN())
	if r.passos != 8 {
		t.Fatal("amostra inválida")
	}
}
func TestCustoCompressao(t *testing.T) {
	if !valeCompactar(4096, 100, 50*time.Microsecond) || valeCompactar(4096, 1000, 50*time.Microsecond) || valeCompactar(2, 1, 0) {
		t.Fatal("limite de custo")
	}
}
func TestBlocosAdaptativos(t *testing.T) {
	src := bytes.Repeat([]byte{3, 0, 0, 0}, blocoRPC*6)
	var fio, dst bytes.Buffer
	var a, b, c, d atomic.Int64
	if e := compactar(&fio, bytes.NewReader(src), &a, &b, 100000000); e != io.EOF {
		t.Fatal(e)
	}
	if e := expandir(&dst, &fio, &c, &d); e != io.EOF {
		t.Fatal(e)
	}
	if !bytes.Equal(src, dst.Bytes()) || a.Load()+b.Load() != int64(len(src)) || a.Load() != c.Load() {
		t.Fatal("quadros corrompidos")
	}
}
