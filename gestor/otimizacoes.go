package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// As duas instâncias têm endereços RPC e contextos separados. Os totais
// oferecidos pelo participante valem para o conjunto dos dois motores.
func dividir(n int, duplo bool, via int) int {
	if !duplo {
		return n
	}
	if via == 0 {
		return n - n/2
	}
	return n / 2
}

func (r recursos) via(duplo bool, i int) recursos {
	if !duplo {
		return r
	}
	r.N = dividir(r.N, true, i)
	if n := len(r.IDs); n > 1 {
		meio := (n + 1) / 2
		if i == 0 {
			r.IDs = r.IDs[:meio]
		} else {
			r.IDs = r.IDs[meio:]
		}
	}
	return r
}

func (op opcoes) copias() float64 {
	if op.Duplo {
		return 2
	}
	return 1
}

func (p *plano) prepararExtras() error {
	op := &p.Op
	if op.Duplo && op.Paralelo < 2 {
		return errors.New("ative pelo menos duas consultas simultâneas para usar duas instâncias")
	}
	if op.Duplo && p.Local.N < 2 {
		return errors.New("selecione pelo menos duas threads no coordenador")
	}
	cpu := false
	for _, d := range p.Nos {
		if d.par == nil && d.Dispositivo == "CPU" {
			cpu = true
		}
		if d.par != nil && (op.Duplo || op.Comprimir) && !d.par.hw.Expansoes {
			return fmt.Errorf("atualize %s para o Trio IA 0.8", d.Nome)
		}
		if op.Duplo && d.Threads < 2 {
			return fmt.Errorf("%s precisa de pelo menos duas threads para duas instâncias", d.Nome)
		}
	}
	op.Rascunho = strings.TrimSpace(op.Rascunho)
	if op.Rascunho == "" {
		op.Propostas = 0
		return nil
	}
	if !cpu {
		return errors.New("o rascunho requer CPU ativa no coordenador")
	}
	if op.Antecipar {
		return errors.New("escolha n-gramas ou o modelo de rascunho")
	}
	if !filepath.IsAbs(op.Rascunho) {
		return errors.New("informe o caminho completo do GGUF de rascunho")
	}
	if op.Propostas == 0 {
		op.Propostas = 3
	}
	if op.Propostas < 1 || op.Propostas >= min(op.Contexto, op.Lote) {
		return errors.New("o número de propostas deve ser positivo e menor que o lote e o contexto")
	}
	modelo, n, _, err := mapaLocal(op.Rascunho)
	if err != nil {
		return fmt.Errorf("rascunho · %w", err)
	}
	a, err := os.Stat(op.Arquivo)
	b, err2 := os.Stat(op.Rascunho)
	if err == nil && err2 == nil && os.SameFile(a, b) {
		return errors.New("selecione um modelo de rascunho diferente do principal")
	}
	p.rascunho = modelo
	p.pesosRascunho = float64(n) / (1 << 20) * 1.12 * op.copias()
	p.RascunhoMiB = p.custoRascunho(*op)
	return nil
}

func (p plano) custoRascunho(op opcoes) float64 {
	if p.pesosRascunho == 0 {
		return 0
	}
	op.Cache = "f16"
	return p.pesosRascunho + p.rascunho.kvPorBloco(op)*float64(p.rascunho.blocos) + 256*op.copias()
}

func precisao(kv string) string {
	if kv == "" {
		return "f16"
	}
	return kv
}

func (op opcoes) modoCarga() string {
	if op.Residente {
		return "none"
	}
	return "mmap"
}

func (op opcoes) argumentosExtras(n int) []string {
	var args []string
	if op.Economico {
		if op.PrefixoMiB == 0 {
			args = append(args, "--cache-ram", "0")
		}
		if !op.Reempacotar {
			args = append(args, "--no-repack")
		}
	}
	if op.PrefixoMiB > 0 {
		args = append(args, "--cache-ram", strconv.Itoa(op.PrefixoMiB), "--cache-prompt")
	}
	if op.Reempacotar {
		args = append(args, "--repack")
	}
	if op.Antecipar {
		args = append(args, "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "8")
	}
	if op.Rascunho != "" {
		args = append(args, "--spec-type", "draft-simple", "--spec-draft-model", op.Rascunho, "--spec-draft-device", "none", "--spec-draft-ngl", "0", "--spec-draft-n-max", strconv.Itoa(op.Propostas), "--spec-draft-threads", strconv.Itoa(n), "--spec-draft-threads-batch", strconv.Itoa(n))
	}
	return args
}

func carregar(parent context.Context, p plano) (*sessao, error) {
	s, err := carregarVia(parent, p, 0)
	if err != nil || !p.Op.Duplo {
		return s, err
	}
	segunda, err := carregarVia(s.ctx, p, 1)
	if err != nil {
		s.fechar()
		return nil, fmt.Errorf("segunda instância · %w", err)
	}
	s.segunda = segunda
	go func() {
		select {
		case <-segunda.processo.fim:
			s.cancelar()
		case <-segunda.ctx.Done():
			s.cancelar()
		case <-s.ctx.Done():
		}
	}()
	return s, nil
}

func (s *sessao) instancia(i int) *sessao {
	if s.segunda != nil && i%2 == 1 {
		return s.segunda
	}
	return s
}

// A sincronização de cada segmento RPC em modo adaptativo já inclui a
// espera pela conexão. Estimamos a parcela fixa com um RTT por segmento.
// O canal de controle também sofre variações. Limitar a estimativa a 50%
// do tempo observado evita zerar o custo marginal com uma amostra ruim.
func parcelaRede(p plano, us, segmentos map[string]int64) map[string]int64 {
	fixo := map[string]int64{}
	for _, d := range p.Nos {
		n := segmentos[d.Motor]
		if d.par == nil || n <= 0 || us[d.Motor] <= 0 {
			continue
		}
		lat := d.par.latencia.Load()
		if lat <= 0 {
			continue
		}
		teto := us[d.Motor] / 2
		if lat > teto/n {
			fixo[d.Chave] = teto
		} else {
			fixo[d.Chave] = lat * n
		}
	}
	return fixo
}
func temposVariaveis(p plano, m, rede map[string]int64) map[string]int64 {
	v := map[string]int64{}
	for _, d := range p.Nos {
		v[d.Motor] = m[d.Motor] - rede[d.Chave]
	}
	return v
}
func (s *sessao) tempos() (map[string]int64, map[string]int64) {
	m, n := s.amostras.fecharJanela()
	if s.segunda != nil {
		if m == nil {
			m = map[string]int64{}
			n = map[string]int64{}
		}
		m2, n2 := s.segunda.amostras.fecharJanela()
		for k, t := range m2 {
			m[k] += t
			n[k] += n2[k]
		}
	}
	return m, parcelaRede(s.plano, m, n)
}
