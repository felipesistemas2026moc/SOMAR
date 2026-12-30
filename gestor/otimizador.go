package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

func (c *controle) simular(p pedido) error {
	if c.s != nil || p.Modelo < 0 || p.Modelo >= len(catalogo) {
		return errors.New("descarregue o modelo e escolha uma opção do catálogo")
	}
	op := p.Config
	op.Divisao = "capacidade"
	op.Arquivo = ""
	pares, hw, livre := c.pares(), localHW, memoria()
	if len(p.Memorias) > 0 {
		if len(p.Memorias) > maxDispositivos+1 {
			return errors.New("quantidade de CPUs acima da capacidade do motor")
		}
		pares = nil
		op.Nos = nil
		for i, ram := range p.Memorias {
			if ram <= 0 || ram > math.MaxInt32 {
				return errors.New("informe a RAM livre de cada PC em GiB")
			}
			h := equipamento{Nome: fmt.Sprintf("PC %d · simulado", i+1), Expansoes: true, Limite: 2, Cores: [][]int{{0}, {1}}}
			id := "local"
			if i == 0 {
				hw = h
				livre = ram
			} else {
				id = fmt.Sprint(i)
				par := &parceiro{id: id, hw: h, ctx: c.ctx}
				par.ram.Store(int64(ram))
				pares = append(pares, par)
			}
			op.Nos = append(op.Nos, escolha{ID: id, Papel: "CPU"})
		}
	}
	m := catalogo[p.Modelo]
	c.view.Simulacao = nil
	c.view.Status = "Lendo somente o índice do catálogo…"
	c.tarefa("simulacao", func(ctx context.Context) (string, error) {
		mapa, e := m.cabecalho(ctx)
		if e != nil {
			return "", e
		}
		s, e := calcularMapa(op, hw, pares, mapa, m.Tamanho, 1, livre)
		if e != nil {
			return "", e
		}
		s.Op.Arquivo, _ = m.origem()
		c.mu.Lock()
		c.view.Simulacao = &s
		c.mu.Unlock()
		return "Simulação concluída com o cabeçalho do catálogo. Nenhum modelo carregado.", nil
	})
	return nil
}

// Taxa de cópia de uma thread do gerenciador. É um indicador local,
// independente da taxa de leitura e dos kernels vetoriais do motor.
func medirCopia(ctx context.Context) int {
	if memoria() < 256 || ctx.Err() != nil {
		return 0
	}
	const n = 32 << 20
	a, b := make([]byte, n), make([]byte, n)
	for i := 0; i < n; i += 4096 {
		a[i] = 1
	}
	copy(b, a)
	var amostras []int
	for range 5 {
		if ctx.Err() != nil {
			return 0
		}
		start := relogioNS()
		copy(a, b)
		dt := float64(relogioNS()-start) / 1e9
		a, b = b, a
		if dt > 0 {
			amostras = append(amostras, int(32/dt))
		}
	}
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	slices.Sort(amostras)
	if len(amostras) == 0 {
		return 0
	}
	return amostras[len(amostras)/2]
}
func (p *parceiro) sondar(ctx context.Context, verbo string) int {
	if !p.hw.Sonda || ctx.Err() != nil {
		return 0
	}
	id := segredo()
	ch := make(chan string, 1)
	p.respostas.Store(id, ch)
	defer p.respostas.Delete(id)
	if enviar(p.canal, verbo+" "+id) != nil {
		return 0
	}
	select {
	case s := <-ch:
		v, _ := strconv.Atoi(s)
		return max(0, v)
	case <-ctx.Done():
	case <-p.ctx.Done():
	case <-time.After(6 * time.Second):
	}
	return 0
}

type preferencias struct {
	Historico                                                     bool
	EntradaAlvo, SaidaAlvo                                        int
	Confirmar, Vizinhos, CompararCarga, CompararMicro             bool
	Neural                                                        bool
	Objetivo                                                      string
	CompararFases, CompararAfinidade, CompararLeitura             bool
	Busca                                                         int
	CompararLotes                                                 bool
	CompararRede, CompararRepack, CompararDuplo, CompararRascunho bool
	CompararFila                                                  bool
	consultas                                                     int
	MaxTestes                                                     int
	Repeticoes, Tokens                                            int
	Multiplicadores                                               []int
	Alternativas, CompararCache, Especular, Aplicar               bool
}
type sonda struct {
	Acessos                         []acesso
	Leitura, Escrita, Trabalhadores int
	Nome, Modulo                    string
	Copia                           int
	RTT                             int64
}
type prova struct {
	fases                                     []map[string]float64
	Telemetria                                json.RawMessage `json:",omitempty"`
	EntradaReal, PrevisaoMS, PausaLocal       float64
	OutraPrecisao                             bool
	EntradaTPS, GeracaoTPS, P95MS, Nota       float64
	TotalThreads                              int
	RedeEstimada                              map[string]int64
	Originais, Propostos, Aceitos             int64
	Transferencia                             int64
	Nome, Erro                                string
	Config                                    opcoes
	Recursos                                  []string
	Amostras                                  []float64
	Velocidade, PrimeiroMS, Carga, DemandaMiB float64
	Trafego                                   int64
	Micros                                    map[string]int64
}
type estudo struct {
	EntradaAlvo, SaidaAlvo       int
	Confirmacao                  string
	Objetivo                     string
	Resultados                   []prova
	Sondas                       []sonda
	Melhor                       int
	Tokens, Repeticoes, Paralelo int
}

// Não testar com perguntas privadas. A mesma entrada e o mesmo número de
// tokens são enviados inclusive no aquecimento, sem cache de prefixos.
func (s *sessao) amostra(ctx context.Context, tokens, idx int) (float64, error) {
	prompt := fmt.Sprintf("Exemplo %d. Explique em português como uma biblioteca organiza livros, leitores e empréstimos. Escreva um parágrafo.", idx+1)
	dados, _ := json.Marshal(map[string]any{"prompt": prompt, "temperature": 0, "seed": 42, "n_predict": tokens, "ignore_eos": true, "cache_prompt": false, "stream": true})
	inicio := time.Now()
	r, err := s.requisicao(ctx, "/completion", dados)
	if err != nil {
		return 0, errors.New("falha durante a geração de teste")
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		return 0, fmt.Errorf("teste HTTP %d. Confira contexto e parâmetros", r.StatusCode)
	}
	scan := bufio.NewScanner(r.Body)
	primeiro := 0.0
	for scan.Scan() {
		line := scan.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var v struct {
			Content string
			Stop    bool
			Timings struct {
				Tamanho   int     `json:"prompt_n"`
				Entrada   float64 `json:"prompt_per_second"`
				Geracao   float64 `json:"predicted_per_second"`
				N         int     `json:"predicted_n"`
				Propostos int     `json:"draft_n"`
				Aceitos   int     `json:"draft_n_accepted"`
			}
		}
		if json.Unmarshal([]byte(line[6:]), &v) != nil {
			break
		}
		if primeiro == 0 && v.Content != "" {
			primeiro = max(time.Since(inicio), time.Nanosecond).Seconds() * 1000
		}
		if v.Stop && v.Timings.N == tokens && primeiro > 0 {
			s.fases.incluir(v.Timings.Entrada, v.Timings.Geracao, primeiro, v.Timings.Tamanho)
			s.propostos.Add(int64(v.Timings.Propostos))
			s.aceitos.Add(int64(v.Timings.Aceitos))
			return primeiro, nil
		}
	}
	return 0, errors.New("amostra incompleta ou sem confirmação do total de tokens")
}

func mediana(v []float64) float64 {
	a := slices.Clone(v)
	slices.Sort(a)
	if len(a) == 0 {
		return 0
	}
	return (a[len(a)/2] + a[(len(a)-1)/2]) / 2
}
func (s *sessao) rodada(ctx context.Context, n, consultas int) (float64, float64, error) {
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	type dado struct {
		ms  float64
		err error
	}
	slots := min(consultas, s.plano.Op.Paralelo)
	ch := make(chan dado, slots)
	inicio := time.Now()
	for i := range slots {
		go func() {
			for j := i; j < consultas; j += slots {
				ms, e := s.instancia(i).amostra(ctx, n, j)
				ch <- dado{ms, e}
			}
		}()
	}
	var ms []float64
	var falha error
	for range consultas {
		r := <-ch
		if r.err != nil && falha == nil {
			falha = r.err
			stop()
		}
		ms = append(ms, r.ms)
	}
	return float64(n*consultas) / max(time.Since(inicio), time.Nanosecond).Seconds(), mediana(ms), falha
}

// STOP e FREE usam o mesmo canal ordenado. Espere a liberação antes
// de avaliar outra configuração com o último valor de RAM do auxiliar.
func liberarProva(ctx context.Context, s *sessao) {
	s.fechar()
	concluiu := make(chan struct{}, len(s.plano.Nos))
	vistos := map[*parceiro]bool{}
	for _, d := range s.plano.Nos {
		par := d.par
		if par == nil || vistos[par] || !par.hw.Sonda || par.ctx.Err() != nil {
			continue
		}
		vistos[par] = true
		go func() {
			if v := par.sondar(ctx, "FREE"); v > 0 {
				par.ram.Store(int64(v))
			}
			concluiu <- struct{}{}
		}()
	}
	for range vistos {
		<-concluiu
	}
}
func executarProva(ctx context.Context, p plano, pref preferencias, res *prova) error {
	p.Op.ensaio = true
	inicial := map[*parceiro]int64{}
	for _, d := range p.Nos {
		if d.par != nil {
			inicial[d.par] = d.par.trafego.Load()
		}
	}
	start := time.Now()
	s, e := carregar(ctx, p)
	if e != nil {
		return e
	}
	defer liberarProva(ctx, s)
	res.Carga = time.Since(start).Seconds()
	for par, v := range inicial {
		res.Transferencia += par.trafego.Load() - v
	}
	if _, _, e = s.rodada(ctx, min(4, pref.Tokens), pref.consultas); e != nil {
		return e
	}
	s.tempos()
	s.finalizarFases(&prova{})
	for _, v := range []*sessao{s, s.segunda} {
		if v != nil {
			v.propostos.Store(0)
			v.aceitos.Store(0)
		}
	}
	eco := map[*parceiro]int64{}
	base := map[*parceiro]int64{}
	for _, d := range p.Nos {
		if d.par != nil {
			base[d.par] = d.par.trafego.Load()
			eco[d.par] = d.par.economia.Load()
		}
	}
	var ttft []float64
	for range pref.Repeticoes {
		taxa, ms, e := s.rodada(ctx, pref.Tokens, pref.consultas)
		if e != nil {
			return e
		}
		res.Amostras = append(res.Amostras, taxa)
		ttft = append(ttft, ms)
	}
	for par, v := range base {
		res.Trafego += par.trafego.Load() - v
		res.Originais += par.economia.Load() - eco[par]
	}
	res.Originais += res.Trafego
	for _, v := range []*sessao{s, s.segunda} {
		if v != nil {
			res.Propostos += v.propostos.Load()
			res.Aceitos += v.aceitos.Load()
		}
	}
	s.finalizarFases(res)
	res.Micros, res.RedeEstimada = s.tempos()
	res.PrimeiroMS = mediana(ttft)
	res.Velocidade = mediana(res.Amostras)
	return nil
}

func (p plano) comCortes() opcoes {
	op := p.Op
	op.distribuicao = map[string]int{}
	for _, d := range p.Nos {
		op.distribuicao[d.Chave] = d.Etapas
	}
	return op
}

func fixar(p plano) opcoes {
	op := p.Op
	op.Nos = slices.Clone(op.Nos)
	op.Divisao = "manual"
	op.distribuicao = nil
	for i, x := range op.Nos {
		pesos := map[string]int{}
		for _, d := range p.Nos {
			if d.ID == x.ID {
				pesos[d.Dispositivo] = d.Etapas
			}
		}
		op.Nos[i].Etapas = pesos
	}
	return op
}
func variarCPU(base opcoes, i, total int) opcoes {
	op := base
	op.Nos = slices.Clone(op.Nos)
	op.Nos[i].Threads = total
	op.Nos[i].PorNucleo = 0
	return op
}
func subconjunto(base opcoes, id, dev string) opcoes {
	op := base
	op.Nos = slices.Clone(op.Nos)
	op.Divisao = "capacidade"
	for i, x := range op.Nos {
		if x.Papel == "off" {
			continue
		}
		op.Nos[i].Papel = "off"
		if (id == "" || id == x.ID) && slices.Contains(strings.Split(x.Papel, ","), dev) {
			op.Nos[i].Papel = dev
		}
	}
	return op
}
func (c *controle) otimizar(p pedido) error {
	if c.s != nil {
		return errors.New("descarregue o modelo antes de testar")
	}
	pref := p.Teste
	if pref.Busca < 0 || !slices.Contains([]string{"", "vazao", "duracao", "primeiro", "geracao", "p95", "memoria", "threads"}, pref.Objetivo) {
		return errors.New("objetivo ou número de propostas inválido")
	}
	if pref.Objetivo == "duracao" && (pref.EntradaAlvo < 1 || pref.SaidaAlvo < 1 || pref.EntradaAlvo > p.Config.Contexto-pref.SaidaAlvo || p.Config.Paralelo != 1 || (pref.SaidaAlvo > 1 && pref.Tokens < 2)) {
		return errors.New("para estimar a duração, escolha uma consulta simultânea, ao menos dois tokens de amostra e comprimentos positivos dentro do contexto")
	}
	if pref.Confirmar && pref.MaxTestes > 0 && pref.MaxTestes < 4 {
		return errors.New("reserve ao menos quatro configurações para a confirmação em ordem inversa")
	}
	pref.consultas = p.Config.Paralelo
	if pref.MaxTestes < 0 {
		return errors.New("o limite de ensaios não pode ser negativo")
	}
	if pref.Tokens < 1 || pref.Repeticoes < 1 || pref.Tokens > p.Config.Contexto-64 {
		return errors.New("reserve pelo menos 64 tokens de entrada e informe uma quantidade positiva de repetições e tokens")
	}
	for _, m := range pref.Multiplicadores {
		if m < 1 || m > maxThreads {
			return errors.New("multiplicadores de threads devem ficar entre 1 e 512")
		}
	}
	p.Config.Arquivo = strings.TrimSpace(p.Config.Arquivo)
	pares := c.pares()
	base, err := calcular(p.Config, localHW, pares)
	if err != nil {
		return err
	}
	c.limparModelo()
	for _, par := range pares {
		c.inicio[par.id] = par.trafego.Load()
	}
	c.view.Estudo = &estudo{EntradaAlvo: pref.EntradaAlvo, SaidaAlvo: pref.SaidaAlvo, Objetivo: pref.Objetivo, Melhor: -1, Tokens: pref.Tokens, Repeticoes: pref.Repeticoes, Paralelo: base.Op.Paralelo}
	c.view.Arquivo = base.Op.Arquivo
	c.view.Status = "Medindo a cópia de memória e a rede…"
	c.tarefa("otimizacao", func(ctx context.Context) (string, error) {
		return c.pesquisar(ctx, base, pares, pref, p.Continuar)
	})
	return nil
}
func (c *controle) pesquisar(ctx context.Context, base plano, pares []*parceiro, pref preferencias, risco bool) (string, error) {
	probes := []sonda{sondagem(ctx, localHW, nil, pref.CompararLeitura)}
	for _, par := range pares {
		if !slices.ContainsFunc(base.Nos, func(d destino) bool { return d.par == par }) {
			continue
		}
		probes = append(probes, sondagem(ctx, par.hw, par, pref.CompararLeitura))
	}
	c.mu.Lock()
	state := c.view.Estudo
	if state == nil || ctx.Err() != nil {
		c.mu.Unlock()
		return "", context.Canceled
	}
	state.Sondas = probes
	c.mu.Unlock()
	rodada := time.Now().UnixMilli()
	vistos := map[string]bool{}
	var melhor plano
	recorde := 0.0
	executados := 0
	limite := pref.MaxTestes
	if pref.Confirmar && limite > 0 {
		limite -= 2
	}
	confirmando := false
	var referencia float64
	var grupo string
	if pref.Historico {
		if fi, err := os.Stat(base.Op.Arquivo); err == nil {
			machines := []string{localHW.CPU, localHW.Modulo}
			for _, par := range pares {
				machines = append(machines, par.hw.CPU, par.hw.Modulo)
			}
			grupo = chavePerfil("studio", base.Op, base.Bytes, fi.ModTime().UnixNano(), machines, pref.Objetivo, pref.Tokens, pref.EntradaAlvo, pref.SaidaAlvo, pref.Repeticoes)
		}
	}
	// A busca por coordenadas preserva o melhor resultado ao ajustar outro PC.
	testar := func(nome string, op opcoes) (plano, prova) {
		r := prova{Nome: nome}
		var chave string
		var perfil perfilLocal
		if ctx.Err() != nil || limite > 0 && executados >= limite {
			return plano{}, r
		}
		p, e := calcularMapa(op, localHW, pares, base.mapa, base.Bytes, base.Partes, memoria())
		if e != nil {
			r.Erro = e.Error()
		} else {
			var ids []string
			r.DemandaMiB = p.EntradaMiB*1.12 + p.reservaExtra()
			for _, d := range p.Nos {
				r.Recursos = append(r.Recursos, fmt.Sprintf("%s · %s · %s · %d etapas · %d threads", d.Motor, d.Nome, d.Dispositivo, d.Etapas, d.Threads))
				ids = append(ids, fmt.Sprintf("%s:%d:%d:%v", d.Chave, d.Etapas, d.Threads, d.IDs))
				if d.Dispositivo == "CPU" {
					threads := d.Threads
					if d.par == nil {
						threads = max(threads, p.Op.ThreadsEntrada)
					}
					r.TotalThreads += threads
				}
				r.DemandaMiB += d.CustoMiB
			}
			k := fmt.Sprintln(ids, p.Local.IDs, p.Local.N, op.threadsLote(p.Local.N, 0), op.FixarCPU, op.SemEspera, op.Paralelo, op.Cache, op.Lote, op.Micro, op.Residente, op.Economico, op.Antecipar, op.Duplo, op.Comprimir && p.quantidade() > 1, op.Reempacotar && op.Economico, op.Rascunho, op.Propostas, p.Retorno, op.Divisao == "adaptativa" && len(p.Nos) > 1)
			if vistos[k] && !confirmando {
				return p, r
			}
			vistos[k] = true
			r.Config = fixar(p)
			if p.Op.Divisao == "adaptativa" && len(p.Nos) > 1 {
				r.Nome += " · medição sincronizada"
			}
			if grupo != "" && referencia > 0 && !confirmando && nome != "Configuração inicial" && precisao(op.Cache) == precisao(base.Op.Cache) {
				chave = chavePerfil(grupo, k)
				perfil = lerPerfil(chave)
			}
			if perfil.Perdas >= 2 {
				r.Erro = "Histórico · pelo menos 20% abaixo do controle em duas buscas. Desative o histórico para repetir."
			} else if p.Alerta && !risco {
				r.Erro = "Ignorada por pouca memória estimada."
			} else {
				c.mu.Lock()
				c.view.Status = fmt.Sprintf("Teste %d · %s · aquecimento e %d repetições…", len(state.Resultados)+1, nome, pref.Repeticoes)
				c.mu.Unlock()
				executados++
				antes := temperatura().Segundos
				if err := executarProva(ctx, p, pref, &r); err != nil {
					r.Erro = err.Error()
				}
				r.PausaLocal = temperatura().Segundos - antes
				if bancadaLocal(p, base.Op, pref) {
					r.Telemetria = exportarMedidas(p, &r, rodada, executados, pref.Tokens)
				}
				r.fases = nil
				if pref.Objetivo == "duracao" {
					r.PrevisaoMS = r.estimar(pref.EntradaAlvo, pref.SaidaAlvo)
				}
			}
		}
		if ctx.Err() != nil {
			return p, r
		}
		r.Nota = r.nota(pref.Objetivo)
		if chave != "" && r.Erro == "" && r.Nota > 0 {
			perfil.comparar(r.Nota, referencia)
			perfil.salvar(chave)
		}
		c.mu.Lock()
		r.OutraPrecisao = precisao(op.Cache) != precisao(base.Op.Cache)
		if !confirmando && !r.OutraPrecisao && r.Nota > recorde {
			recorde = r.Nota
			melhor = p
			state.Melhor = len(state.Resultados)
		}
		state.Resultados = append(state.Resultados, r)
		c.mu.Unlock()
		return p, r
	}
	original := base.Op
	primeiroBase, resBase := testar("Configuração inicial", original)
	referencia = resBase.Nota
	primeiro, res := primeiroBase, resBase
	// Mantenha os mesmos cortes durante comparações isoladas. Uma nova
	// leitura da carga ou da memória poderia mudar duas variáveis de uma vez.
	controle := original
	if res.Velocidade > 0 {
		controle = primeiro.comCortes()
	}
	if pref.Alternativas && len(base.Nos) > 1 {
		if slices.ContainsFunc(base.Nos, func(d destino) bool { return d.Dispositivo == "CPU" }) {
			testar("Somente CPUs", subconjunto(original, "", "CPU"))
		}
		for _, d := range base.Nos {
			testar(d.Nome+" · "+d.Dispositivo, subconjunto(original, d.ID, d.Dispositivo))
		}
	}
	if pref.CompararCarga {
		op := controle
		op.Residente = !op.Residente
		testar("Comparar leitura dos pesos · "+op.modoCarga(), op)
	}
	if pref.CompararMicro {
		for _, n := range []int{64, 32, 16, 8, 7, 4} {
			if n <= controle.Lote && n >= controle.Paralelo {
				op := controle
				op.Micro = n
				testar(fmt.Sprintf("Microlote de entrada · %d", n), op)
			}
		}
	}
	if pref.CompararFases || pref.CompararAfinidade {
		testarFases(controle, localHW, pares, pref, testar)
	}
	if pref.Busca > 0 {
		explorar(ctx, controle, localHW, pares, pref, state, testar)
	}
	if (pref.CompararFila || pref.CompararLotes) && original.Paralelo > 1 {
		serial := controle
		serial.Duplo = false
		serial.Paralelo = 1
		testar("Mesmo lote · uma consulta por vez", serial)
		if pref.CompararLotes {
			testarLotes(controle, testar)
		}
	}
	if pref.CompararRede && slices.ContainsFunc(base.Nos, func(d destino) bool { return d.par != nil }) {
		op := controle
		op.Comprimir = !op.Comprimir
		testar("Comparar compressão RPC", op)
	}
	if pref.CompararRepack && original.Economico {
		op := controle
		op.Reempacotar = !op.Reempacotar
		testar("Comparar reorganização de pesos", op)
	}
	if pref.CompararDuplo && original.Paralelo > 1 {
		op := controle
		op.Duplo = !op.Duplo
		testar("Comparar uma e duas instâncias", op)
	}
	if pref.CompararRascunho && original.Rascunho != "" {
		op := controle
		op.Rascunho = ""
		op.Propostas = 0
		testar("Sem rascunho", op)
		for _, n := range []int{1, 3, 5} {
			op = controle
			if n < min(op.Contexto, op.Lote) {
				op.Propostas = n
				testar(fmt.Sprintf("Rascunho · até %d propostas", n), op)
			}
		}
	}
	if len(base.Nos) > 1 {
		if original.Divisao != "manual" {
			if original.Divisao != "adaptativa" {
				op := original
				op.Divisao = "adaptativa"
				primeiro, res = testar("Tempo por dispositivo", op)
			}
			if res.Velocidade > 0 {
				testar("Mesmo corte sem sincronização de medição", fixar(primeiro))
				primeiro.Op.Limiar = 0
				if a := ajustarRede(primeiro, res.Micros, res.RedeEstimada); a != nil && a.Aplicavel {
					op := primeiro.Op
					op.Divisao = "capacidade"
					op.distribuicao = a.Etapas
					testar("Redistribuição por tempo e latência", op)
				}
				if seq := sequencia(primeiro, temposVariaveis(primeiro, res.Micros, res.RedeEstimada)); seq != nil {
					op := primeiro.Op
					op.Divisao = "capacidade"
					op.distribuicao = seq
					testar("Menor soma de tempos por etapa", op)
				}
			}
			if base.Nos[0].Motor == "CPU" && base.Nos[len(base.Nos)-1].par != nil {
				alternativa := controle
				alternativa.SaidaLocal = !base.Retorno
				titulo := "Saída na CPU do coordenador"
				if base.Retorno {
					titulo = "Saída no último auxiliar"
				}
				testar(titulo, alternativa)
			}
			op := original
			op.Divisao = "capacidade"
			testar("Capacidade por camada", op)
			op.Divisao = "igual"
			testar("Partes iguais", op)
		}

	}
	corrente := func() opcoes {
		if recorde > 0 {
			return fixar(melhor)
		}
		return original
	}
	// Verifique se o melhor corte também se beneficia das outras
	// opções autorizadas. O conjunto de ensaios já feitos elimina duplicatas.
	if recorde > 0 && pref.CompararRede && slices.ContainsFunc(melhor.Nos, func(d destino) bool { return d.par != nil }) {
		op := corrente()
		op.Comprimir = !op.Comprimir
		testar("Compressão no melhor plano", op)
	}
	if recorde > 0 && pref.CompararRepack && melhor.Op.Economico {
		op := corrente()
		op.Reempacotar = !op.Reempacotar
		testar("Reorganização de pesos no melhor plano", op)
	}
	if pref.CompararCache {
		op := corrente()
		op.Economico = true
		for _, kv := range []string{"f16", "f16_q8", "q8_0", "q4_0"} {
			op.Cache = kv
			testar("Econômico · "+kv, op)
		}
	}
	if recorde > 0 {
		for i, x := range corrente().Nos {
			if ctx.Err() != nil {
				break
			}
			if !slices.Contains(strings.Split(x.Papel, ","), "CPU") {
				continue
			}
			hw := localHW
			for _, par := range pares {
				if par.id == x.ID {
					hw = par.hw
				}
			}
			n := len(x.Cores)
			if n == 0 {
				n = len(hw.Cores)
			}
			totais := []int{max(1, n/2), n}
			if pref.Vizinhos {
				totais = []int{n, max(1, n-1), n + 1, max(1, n/2), 2 * n}
			}
			for _, m := range pref.Multiplicadores {
				totais = append(totais, m*n)
			}
			for _, total := range totais {
				if ctx.Err() != nil {
					break
				}
				if total > hw.Limite {
					continue
				}
				testar(fmt.Sprintf("%s · %d threads", hw.Nome, total), variarCPU(corrente(), i, total))
			}
		}
		if pref.Especular {
			op := corrente()
			op.Rascunho = ""
			op.Propostas = 0
			op.Antecipar = !op.Antecipar
			testar("Comparar antecipação por n-gramas", op)
		}
	}
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	if recorde == 0 {
		return "", errors.New("nenhum ensaio válido. Confira a memória e os resultados abaixo")
	}
	if pref.Confirmar && state.Melhor > 0 {
		if resBase.Nota <= 0 {
			return "", errors.New("a referência não pontuou. Revise as medições antes de aplicar")
		}
		confirmando = true
		limite = pref.MaxTestes
		_, b := testar("Confirmação · candidato", corrente())
		_, a := testar("Confirmação · referência", fixar(primeiroBase))
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if a.Nota <= 0 || b.Nota <= 0 {
			return "", errors.New("confirmação incompleta. Nenhum plano foi aplicado")
		}
		c.mu.Lock()
		if b.Nota > a.Nota {
			state.Confirmacao = "O candidato venceu nas duas ordens."
		} else {
			melhor = primeiroBase
			state.Melhor = 0
			state.Confirmacao = "A vantagem não se repetiu. Referência mantida."
		}
		c.mu.Unlock()
	}
	msg := fmt.Sprintf("Plano escolhido pelo objetivo · %.2f tokens/s com entrada.", state.Resultados[state.Melhor].Velocidade)
	if pref.MaxTestes > 0 && executados >= pref.MaxTestes {
		msg += " Limite de ensaios atingido."
	}
	msg += " " + state.Confirmacao
	if pref.Aplicar {
		if e := c.usarResultado(ctx, corrente(), risco); e != nil {
			return "", e
		}
		msg += " Modelo carregado com a divisão medida."
	}
	return msg, nil
}
func (c *controle) usarResultado(ctx context.Context, op opcoes, risco bool) error {
	c.mu.Lock()
	pares := c.pares()
	c.view.Status = "Validando e carregando o resultado…"
	c.mu.Unlock()
	p, e := calcular(op, localHW, pares)
	if e != nil {
		return e
	}
	if p.Alerta && !risco {
		return errors.New("a memória disponível mudou. Confira a margem antes de recarregar")
	}
	_, e = c.ativar(ctx, p)
	return e
}
