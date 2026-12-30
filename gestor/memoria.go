package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Os intervalos dos tensores incluem o alinhamento. A entrada fica no
// coordenador, os blocos seguem a ordem do GGUF e a saída é a última etapa.
type mapaModelo struct {
	contexto  int
	blocos    int
	entrada   int64
	pesos     []int64
	kvLinha   int
	detalhado bool
}
type tensor struct {
	offset int64
	nome   string
}

func (g gguf) texto() (string, error) {
	n, e := g.numero(8)
	if e != nil || n > 4096 {
		return "", errors.New("nome GGUF inválido")
	}
	b := make([]byte, n)
	_, e = io.ReadFull(g, b)
	return string(b), e
}
func lerMapa(r io.Reader, tamanho int64) (mapaModelo, error) {
	var m mapaModelo
	invalido := errors.New("cabeçalho GGUF v2 ou v3 inválido ou incompleto")
	l := &io.LimitedReader{R: r, N: 512 << 20}
	g := gguf{bufio.NewReader(l)}
	magic, _ := g.numero(4)
	ver, _ := g.numero(4)
	nt, _ := g.numero(8)
	q, e := g.numero(8)
	if e != nil || magic != 0x46554747 || ver < 2 || ver > 3 || q > 200000 || nt > 1000000 {
		return m, invalido
	}
	vals := map[string]int{}
	arch := ""
	for range q {
		k, err := g.texto()
		if err != nil {
			return m, invalido
		}
		kind, err := g.numero(4)
		if err != nil {
			return m, invalido
		}
		if kind == 4 {
			v, err := g.numero(4)
			if err != nil {
				return m, invalido
			}
			vals[k] = int(v)
			if strings.HasSuffix(k, ".block_count") && arch == "" {
				arch = strings.TrimSuffix(k, "block_count")
			}
		} else if kind == 8 && k == "general.architecture" {
			a, err := g.texto()
			if err != nil {
				return m, invalido
			}
			arch = a + "."
		} else if g.ignorar(kind, 1) != nil {
			return m, invalido
		}
	}
	m.contexto = vals[arch+"context_length"]
	m.blocos = vals[arch+"block_count"]
	if m.blocos < 1 || m.blocos > 65536 {
		return m, errors.New("quantidade de blocos inválida ou ausente")
	}
	heads, kv, emb := vals[arch+"attention.head_count"], vals[arch+"attention.head_count_kv"], vals[arch+"embedding_length"]
	if kv == 0 {
		kv = heads
	}
	if heads > 0 && heads <= 65536 && emb > 0 && emb <= 1<<22 && emb%heads == 0 && kv <= heads {
		k, v := vals[arch+"attention.key_length"], vals[arch+"attention.value_length"]
		if k == 0 {
			k = emb / heads
		}
		if v == 0 {
			v = emb / heads
		}
		if k == v && k*kv <= 1<<22 {
			m.kvLinha = k * kv
		}
	}
	// Se o índice de tensores não estiver disponível, mantenha a estimativa
	// proporcional para modelos em partes e formatos com outros nomes.
	var ts []tensor
	for range nt {
		nome, err := g.texto()
		if err != nil {
			return m, nil
		}
		dims, err := g.numero(4)
		if err != nil || dims > 4 || dims == 0 {
			return m, nil
		}
		if _, err = g.Discard(int(dims)*8 + 4); err != nil {
			return m, nil
		}
		off, err := g.numero(8)
		if err != nil || off >= uint64(tamanho) {
			return m, nil
		}
		ts = append(ts, tensor{int64(off), nome})
	}
	if len(ts) == 0 {
		return m, nil
	}
	alinhamento := int64(vals["general.alignment"])
	if alinhamento == 0 {
		alinhamento = 32
	}
	pos := int64(512<<20) - l.N - int64(g.Buffered())
	base := (pos + alinhamento - 1) / alinhamento * alinhamento
	slices.SortFunc(ts, func(a, b tensor) int {
		if a.offset < b.offset {
			return -1
		}
		if a.offset > b.offset {
			return 1
		}
		return 0
	})
	pesos := make([]int64, m.blocos+1)
	entrada := base + ts[0].offset
	var embBytes int64
	saida := false
	for i, t := range ts {
		fim := tamanho - base
		if i+1 < len(ts) {
			fim = ts[i+1].offset
		}
		n := fim - t.offset
		if n <= 0 {
			return m, nil
		}
		switch {
		case strings.HasPrefix(t.nome, "blk."):
			id, _, _ := strings.Cut(t.nome[4:], ".")
			j, err := strconv.Atoi(id)
			if err != nil || j < 0 || j >= m.blocos {
				return m, nil
			}
			pesos[j] += n
		case strings.HasPrefix(t.nome, "output"):
			pesos[m.blocos] += n
			if t.nome == "output.weight" {
				saida = true
			}
		default:
			entrada += n
			if t.nome == "token_embd.weight" {
				embBytes = n
			}
		}
	}
	if !saida {
		pesos[m.blocos] += embBytes
	}
	if slices.Contains(pesos, int64(0)) {
		return m, nil
	}
	m.pesos, m.entrada, m.detalhado = pesos, entrada, true
	return m, nil
}

func mapaLocal(path string) (mapaModelo, int64, int, error) {
	if !strings.HasSuffix(strings.ToLower(path), ".gguf") {
		return mapaModelo{}, 0, 0, errors.New("selecione o GGUF de texto ou sua primeira parte")
	}
	n, partes, e := tamanhoModelo(path)
	if e != nil {
		return mapaModelo{}, 0, 0, e
	}
	f, e := os.Open(path)
	if e != nil {
		return mapaModelo{}, 0, 0, e
	}
	defer f.Close()
	m, e := lerMapa(f, n)
	if partes > 1 {
		m.pesos = nil
		m.entrada = 0
		m.detalhado = false
	}
	return m, n, partes, e
}
func blocos(path string) (int, error) { m, _, _, e := mapaLocal(path); return m.blocos, e }

// A simulação nunca passa bytes baixados ao motor. O download de verdade
// continua exigindo o SHA-256 integral do catálogo.
func (m modelo) cabecalho(ctx context.Context) (mapaModelo, error) {
	_, url := m.origem()
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return mapaModelo{}, err
	}
	const n = 8 << 20
	req.Header.Set("Range", fmt.Sprintf("bytes=0-%d", n-1))
	cli := http.Client{Timeout: 90 * time.Second, CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if len(via) > 6 || r.URL.Scheme != "https" {
			return errors.New("redirecionamento recusado")
		}
		return nil
	}}
	res, err := cli.Do(req)
	if err != nil {
		return mapaModelo{}, errors.New("não foi possível obter o cabeçalho do catálogo")
	}
	defer res.Body.Close()
	if res.StatusCode != 206 || res.Header.Get("Content-Range") != fmt.Sprintf("bytes 0-%d/%d", n-1, m.Tamanho) {
		return mapaModelo{}, errors.New("a origem não confirmou o tamanho e o intervalo do catálogo")
	}
	info, err := lerMapa(io.LimitReader(res.Body, n), m.Tamanho)
	if err != nil || !info.detalhado {
		return mapaModelo{}, errors.New("índice do catálogo incompleto")
	}
	return info, nil
}

func (m mapaModelo) kvPorBloco(op opcoes) float64 {
	// K e V com as mesmas dimensões. Arredondamento conservador por slot.
	tokens := float64((op.Contexto+255)/256*256) * float64(op.Paralelo)
	bytes := float64(m.kvLinha * 2)
	switch op.Cache {
	case "f16_q8":
		return (bytes + float64((m.kvLinha+31)/32*34)) * tokens / (1 << 20)
	case "q8_0":
		bytes = float64((m.kvLinha + 31) / 32 * 34)
	case "q4_0":
		bytes = float64((m.kvLinha + 31) / 32 * 18)
	}
	return bytes * 2 * tokens / (1 << 20)
}
func (p *plano) custos() {
	m := p.mapa
	p.Detalhado = m.detalhado
	p.KVConhecido = m.kvLinha > 0
	p.EntradaMiB = p.Op.copias() * float64(m.entrada) / (1 << 20)
	p.KVMiB = m.kvPorBloco(p.Op) * float64(p.Blocos)
	p.prefixo = make([]float64, p.Blocos+2)
	for i := 0; i <= p.Blocos; i++ {
		w := float64(p.Bytes) / float64(p.Blocos+1)
		if m.detalhado {
			etapa := i
			if p.Retorno {
				etapa = (i + p.Blocos) % (p.Blocos + 1)
			}
			w = float64(m.pesos[etapa])
		}
		p.prefixo[i+1] = p.prefixo[i] + p.Op.copias()*w/(1<<20)
	}
}
func (p plano) custo(i, j int) float64 {
	blocos := min(j, p.Blocos) - min(i, p.Blocos)
	if p.Retorno {
		blocos = max(0, j-1) - max(0, i-1)
	}
	kv := float64(blocos) * p.KVMiB / float64(p.Blocos)
	return (p.prefixo[j]-p.prefixo[i])*1.12 + kv
}
func (p *plano) orcamentos() {
	// Dividir o mesmo orçamento evita somar a RAM duas vezes em GPUs UMA.
	shared := map[string]int{}
	for _, d := range p.Nos {
		if d.UsaRAM {
			shared[d.ID]++
		}
	}
	p.FaltaLocalMiB = max(0, p.EntradaMiB*1.12+p.reservaExtra()+256*p.Op.copias()-float64(p.ramLocal)*.8)
	for i := range p.Nos {
		d := &p.Nos[i]
		budget := float64(d.Livre)*.8 - 256*p.Op.copias()
		if d.UsaRAM {
			ram := float64(d.ram) * .8
			if d.ID == "local" {
				ram -= p.EntradaMiB*1.12 + p.reservaExtra()
			}
			budget = min(budget, ram/float64(shared[d.ID])-256*p.Op.copias())
		}
		d.OrcamentoMiB = max(0, budget)
	}
}
func (p *plano) conferir() {
	p.Alerta = p.FaltaLocalMiB > 0
	pos := 0
	for i := range p.Nos {
		d := &p.Nos[i]
		d.CustoMiB = p.custo(pos, pos+d.Etapas)
		d.Alerta = d.CustoMiB > d.OrcamentoMiB
		p.Alerta = p.Alerta || d.Alerta
		pos += d.Etapas
	}
	p.ContextoTreino = p.mapa.contexto
	if p.KVConhecido && p.ContextoTreino > 0 && p.Op.Paralelo > 0 {
		p.Contextos = map[string]int{}
		for _, cache := range []string{"f16", "f16_q8", "q8_0", "q4_0"} {
			p.Contextos[cache] = p.limiteContexto(cache)
		}
	}
}

// Mantém fixos os cortes do plano para mostrar qual recurso restringe o
// contexto. Não extrapola o contexto anunciado pelo modelo.
func (p plano) limiteContexto(cache string) int {
	if p.FaltaLocalMiB > 0 {
		return 0
	}
	op := p.Op
	op.Cache = cache
	if p.pesosRascunho > 0 {
		p.Nos = append([]destino(nil), p.Nos...)
	}
	lo, hi := 0, min(p.mapa.contexto, 2147483647/op.Paralelo)
	for lo < hi {
		op.Contexto = (lo + hi + 1) / 2
		p.KVMiB = p.mapa.kvPorBloco(op) * float64(p.Blocos)
		cabe := true
		if p.pesosRascunho > 0 {
			p.RascunhoMiB = p.custoRascunho(op)
			p.orcamentos()
			cabe = p.FaltaLocalMiB == 0
		}
		pos := 0
		for _, d := range p.Nos {
			if p.custo(pos, pos+d.Etapas) > d.OrcamentoMiB {
				cabe = false
				break
			}
			pos += d.Etapas
		}
		if cabe {
			lo = op.Contexto
		} else {
			hi = op.Contexto - 1
		}
	}
	return lo
}

// Para um teto de ocupação, o último corte anterior alcançável deixa
// o menor trecho possível ao próximo dispositivo. Busca binária pelo
// menor teto viável, mesmo com blocos de tamanhos muito diferentes.
func (p *plano) distribuirCapacidade() {
	n := p.Blocos + 1
	cortes := make([][]int, len(p.Nos))
	for i := range cortes {
		cortes[i] = make([]int, n+1)
	}
	ok := func(teto float64) bool {
		for i, d := range p.Nos {
			ultimo := -1
			limite := teto * max(1, d.OrcamentoMiB)
			for j := i + 1; j <= n-(len(p.Nos)-1-i); j++ {
				if i == 0 && j == 1 || i > 0 && cortes[i-1][j-1] >= 0 {
					ultimo = j - 1
				}
				cortes[i][j] = -1
				if ultimo >= 0 && p.custo(ultimo, j) <= limite {
					cortes[i][j] = ultimo
				}
			}
		}
		return cortes[len(p.Nos)-1][n] >= 0
	}
	lo, hi := 0.0, p.custo(0, n)+1
	for range 56 {
		meio := (lo + hi) / 2
		if ok(meio) {
			hi = meio
		} else {
			lo = meio
		}
	}
	ok(hi)
	for i := len(p.Nos) - 1; i >= 0; i-- {
		k := cortes[i][n]
		p.Nos[i].Etapas = n - k
		n = k
	}
}
