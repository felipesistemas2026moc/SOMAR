package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Uma leitura dependente por linha de 64 bytes. Um ciclo embaralhado evita
// percorrer só uma fração da área e reduz o efeito de prefetch sequencial.
// Inclui TLB, custo do laço, escalonamento e caches. Não mede DRAM isolada.
type acesso struct {
	KiB int
	NS  float64
}

var tamanhosAcesso = []int{16, 256, 2048, 16384, 65536}

func medirAcesso(ctx context.Context, kib int) int {
	if !slices.Contains(tamanhosAcesso, kib) || ctx.Err() != nil || memoria() < 384 {
		return 0
	}
	n := kib * 16
	next := make([][16]uint32, n)
	g := rand.New(rand.NewPCG(42, 37))
	// Insere cada índice depois de um índice já presente no ciclo.
	for i := 1; i < n; i++ {
		j := g.IntN(i)
		next[i][0], next[j][0] = next[j][0], uint32(i)
	}
	const passos = 65536
	var pos uint32
	for range n {
		pos = next[pos][0]
	}
	var amostras [5]int
	for j := range amostras {
		if ctx.Err() != nil {
			return 0
		}
		t := relogioNS()
		for range passos {
			pos = next[pos][0]
		}
		amostras[j] = int((relogioNS() - t) * 1000 / passos)
	}
	runtime.KeepAlive(pos)
	slices.Sort(amostras[:])
	return amostras[len(amostras)/2] // picossegundos por acesso no protocolo
}

func trabalhadores(h equipamento) int {
	return min(len(h.Cores), h.Limite, runtime.GOMAXPROCS(0))
}

// Sonda curta do gerenciador. Os workers dividem uma alocação de 64 MiB.
// Mede bytes úteis. Não infere tráfego no barramento ou a velocidade do motor.
func medirFluxo(ctx context.Context, n int, escrita bool) int {
	if n < 1 || n > maxThreads || ctx.Err() != nil || memoria() < 384 {
		return 0
	}
	const tam = 64 << 20
	buf := make([]uint64, tam/8)
	for i := range buf {
		buf[i] = uint64(i + 3)
	}
	partes := make([]uint64, n)
	resultados := []int{}
	for rodada := range 6 {
		if ctx.Err() != nil {
			return 0
		}
		var prontos, fim sync.WaitGroup
		prontos.Add(n)
		fim.Add(n)
		inicio := make(chan struct{})
		for j := range n {
			go func() {
				defer fim.Done()
				fatia := buf[j*len(buf)/n : (j+1)*len(buf)/n]
				prontos.Done()
				<-inicio
				if escrita {
					for i := range fatia {
						fatia[i] = uint64(rodada + i)
					}
					partes[j] = fatia[len(fatia)-1]
				} else {
					var a, b, c, d uint64
					for len(fatia) >= 4 {
						a += fatia[0]
						b += fatia[1]
						c += fatia[2]
						d += fatia[3]
						fatia = fatia[4:]
					}
					for _, x := range fatia {
						a += x
					}
					partes[j] = a + b + c + d
				}
			}()
		}
		prontos.Wait()
		start := relogioNS()
		close(inicio)
		fim.Wait()
		dt := float64(relogioNS()-start) / 1e9
		if rodada > 0 && dt > 0 {
			resultados = append(resultados, int(64/dt))
		}
	}
	runtime.KeepAlive(partes)
	runtime.KeepAlive(buf)
	slices.Sort(resultados)
	if len(resultados) == 0 {
		return 0
	}
	return resultados[len(resultados)/2]
}

func sondagem(ctx context.Context, h equipamento, p *parceiro, medir bool) sonda {
	s := sonda{Nome: h.Nome, Modulo: h.Modulo}
	if p == nil {
		s.Copia = medirCopia(ctx)
	} else {
		s.Copia = p.sondar(ctx, "COPY")
		s.RTT = p.latencia.Load()
	}
	if !medir || !h.Fluxo {
		return s
	}
	n := min(len(h.Cores), h.Limite)
	if p == nil {
		n = trabalhadores(h)
		s.Leitura = medirFluxo(ctx, n, false)
		s.Escrita = medirFluxo(ctx, n, true)
	} else {
		s.Leitura = p.sondar(ctx, fmt.Sprint("READ", n))
		s.Escrita = p.sondar(ctx, fmt.Sprint("WRITE", n))
	}
	if h.Latencia {
		for _, kib := range tamanhosAcesso {
			if ctx.Err() != nil {
				break
			}
			var ps int
			if p == nil {
				ps = medirAcesso(ctx, kib)
			} else {
				ps = p.sondar(ctx, fmt.Sprint("READ@", kib))
			}
			if ps > 0 {
				s.Acessos = append(s.Acessos, acesso{kib, float64(ps) / 1000})
			}
		}
	}
	s.Trabalhadores = n
	return s
}
func fluxoRemoto(ctx context.Context, h equipamento, cmd string) int {
	if valor, ok := strings.CutPrefix(cmd, "READ@"); ok {
		kib, err := strconv.Atoi(valor)
		if err != nil {
			return 0
		}
		return medirAcesso(ctx, kib)
	}
	gravar := strings.HasPrefix(cmd, "WRITE")
	prefix := "READ"
	if gravar {
		prefix = "WRITE"
	}
	n, err := strconv.Atoi(strings.TrimPrefix(cmd, prefix))
	if err != nil || n < 1 || n > min(h.Limite, len(h.Cores)) {
		return 0
	}
	return medirFluxo(ctx, n, gravar)
}
