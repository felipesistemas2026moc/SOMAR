package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// Fila de réplicas completas. Cada participante é um processo local ou uma
// sessão SSH autenticada. Nada escuta fora de localhost. Os pesos não trafegam.
type pcFila struct {
	SSH, Programa, Arquivo                   string
	Slots, Threads, ThreadsEntrada, Contexto int
	SemEspera, Residente                     bool
	PrefixoMiB                               int
	SMT, FixarCPU                            bool
	Cores                                    []int
}
type planoFila struct {
	Politica  string
	Limites   []int
	PCs       []pcFila
	Perguntas []string
	Geracao   geracao
	Teste     *testeFila
}
type testeFila struct{ Consultas, Tokens, Repeticoes int }
type inicioFila struct {
	PC    pcFila
	Teste bool
}
type trabalho struct {
	Calibrar bool
	ID       int
	Pergunta string
	Geracao  geracao
	Tokens   int
}
type retorno struct {
	Termico     leituraTermica
	ConclusaoMS float64
	ID, PC      int
	Texto, Erro string `json:",omitempty"`
	Dados       metricas
}
type prontoFila struct {
	Hash, Erro, Perfil string
	Calibravel         bool
}
type agenteFila struct {
	chave         string
	perfil        perfilLocal
	pausas, frias int
	calibravel    bool
	latenciaMS    float64
	id, vagas     int
	cmd           *exec.Cmd
	pipe          io.WriteCloser
	dec           *json.Decoder
	enc           *json.Encoder
}

var nomeSSH = regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$`)
var binSSH = regexp.MustCompile(`^(/[A-Za-z0-9_./-]+|[A-Za-z]:[\\/][A-Za-z0-9_./\\-]+)$`)

func (p pcFila) validar() error {
	if p.PrefixoMiB < 0 || p.ThreadsEntrada < 0 || p.ThreadsEntrada > maxThreads || p.Slots < 1 || p.Contexto < 128 || p.Threads < 0 || p.Threads > maxThreads || p.Slots > 2147483647/p.Contexto || p.Arquivo == "" {
		return errors.New("confira o modelo, slots, contexto e threads da fila")
	}
	if p.SSH != "" && (!nomeSSH.MatchString(p.SSH) || !binSSH.MatchString(p.Programa)) {
		return errors.New("use um alias SSH e caminho absoluto do executável sem espaços no auxiliar")
	}
	return nil
}

func iniciarFila(ctx context.Context, p pcFila, bench bool) (*sessao, string, error) {
	if err := p.validar(); err != nil {
		return nil, "", err
	}
	opts := opcoes{Arquivo: p.Arquivo, Divisao: "capacidade", Cache: "f16", Economico: true, Contexto: p.Contexto, Lote: 128, Micro: 128, Paralelo: p.Slots, ensaio: bench,
		SemEspera: p.SemEspera, Residente: p.Residente, PrefixoMiB: p.PrefixoMiB, ThreadsEntrada: p.ThreadsEntrada, FixarCPU: p.FixarCPU, Nos: []escolha{{ID: "local", Papel: "CPU", Threads: p.Threads, SMT: p.SMT, Cores: p.Cores}}}
	pl, err := calcular(opts, localHW, nil)
	if err != nil {
		return nil, "", err
	}
	if pl.Alerta || pl.Partes != 1 {
		return nil, "", errors.New("a fila de réplicas precisa de um único GGUF que caiba na margem de cada PC")
	}
	file, err := os.Open(p.Arquivo)
	if err != nil {
		return nil, "", err
	}
	hash := sha256.New()
	_, err = io.Copy(hash, file)
	file.Close()
	if err != nil {
		return nil, "", err
	}
	s, err := carregar(ctx, pl)
	return s, fmt.Sprintf("%x", hash.Sum(nil)), err
}

func servirFila(ctx context.Context) error {
	d := json.NewDecoder(os.Stdin)
	e := json.NewEncoder(os.Stdout)
	var inicio inicioFila
	if err := d.Decode(&inicio); err != nil {
		return err
	}
	vida, cancel := context.WithCancel(ctx)
	defer cancel()
	s, hash, err := iniciarFila(vida, inicio.PC, inicio.Teste)
	if err != nil {
		return e.Encode(prontoFila{Erro: err.Error()})
	}
	defer s.fechar()
	if err = e.Encode(prontoFila{Hash: hash, Calibravel: true, Perfil: chavePerfil("worker", localHW.CPU, localHW.Modulo, localHW.Cores, hash, inicio, os.Getenv("SOMAR_TERMICO"), os.Getenv("TRIO_TERMICO"))}); err != nil {
		return err
	}
	var tx sync.Mutex
	var wg sync.WaitGroup
	vagas := make(chan struct{}, inicio.PC.Slots)
	for {
		var t trabalho
		if err = d.Decode(&t); err != nil {
			cancel()
			wg.Wait()
			if err == io.EOF {
				return nil
			}
			return err
		}
		vagas <- struct{}{}
		wg.Add(1)
		go func(t trabalho) {
			defer wg.Done()
			defer func() { <-vagas }()
			a := retorno{ID: t.ID}
			var erro error
			if inicio.Teste || t.Calibrar {
				a.Dados.PrimeiroMS, erro = s.amostra(vida, t.Tokens, t.ID)
				if erro == nil {
					a.Dados.Tokens = t.Tokens
				}
			} else {
				var b strings.Builder
				a.Dados, erro = s.perguntar(vida, t.Pergunta, t.Geracao, func(txt string) { b.WriteString(txt) })
				a.Texto = b.String()
			}
			if erro != nil {
				a.Erro = erro.Error()
			}
			tx.Lock()
			a.Termico = temperatura()
			if e.Encode(a) != nil {
				cancel()
			}
			tx.Unlock()
		}(t)
	}
}

func abrirAgente(ctx context.Context, id int, p pcFila, bench bool) (*agenteFila, string, error) {
	if err := p.validar(); err != nil {
		return nil, "", err
	}
	var cmd *exec.Cmd
	if p.SSH == "" {
		exe, err := os.Executable()
		if err != nil {
			return nil, "", err
		}
		cmd = exec.CommandContext(ctx, exe, "--fila-interna")
	} else {
		cmd = exec.CommandContext(ctx, "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", p.SSH, p.Programa, "--fila-interna")
	}
	cmd.Stderr = os.Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, "", err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		in.Close()
		return nil, "", err
	}
	if err = cmd.Start(); err != nil {
		in.Close()
		return nil, "", err
	}
	a := &agenteFila{id: id, vagas: p.Slots, cmd: cmd, pipe: in, dec: json.NewDecoder(out), enc: json.NewEncoder(in)}
	var r prontoFila
	if err = a.enc.Encode(inicioFila{p, bench}); err == nil {
		err = a.dec.Decode(&r)
	}
	if r.Erro != "" {
		err = errors.New(r.Erro)
	}
	if err != nil {
		a.fechar()
		return nil, "", err
	}
	a.calibravel = r.Calibravel
	if len(r.Perfil) == 64 {
		a.chave = chavePerfil("queue", r.Perfil, p)
	}
	return a, r.Hash, nil
}
func (a *agenteFila) fechar() {
	a.pipe.Close()
	timer := time.AfterFunc(10*time.Second, func() { _ = a.cmd.Process.Kill() })
	defer timer.Stop()
	a.cmd.Wait()
}

type eventoFila struct {
	item   retorno
	origem *agenteFila
	err    error
}

func distribuir(ctx context.Context, agentes []*agenteFila, tarefas []trabalho) ([]retorno, error) {
	return agendar(ctx, agentes, tarefas, "")
}

// A fila mantém o índice de entrada até a resposta, independentemente
// da ordem de despacho ou da velocidade de cada réplica.
func ordemFila(tarefas []trabalho, politica string) []int {
	ids := make([]int, len(tarefas))
	for i := range ids {
		ids[i] = i
	}
	if politica == "longas" || politica == "adaptativa" || politica == "sustentavel" {
		sort.SliceStable(ids, func(i, j int) bool {
			a, b := tarefas[ids[i]], tarefas[ids[j]]
			na, nb := max(a.Tokens, a.Geracao.Tokens), max(b.Tokens, b.Geracao.Tokens)
			if na == nb {
				return len(a.Pergunta) > len(b.Pergunta)
			}
			return na > nb
		})
	}
	return ids
}

// Um pedido sintético de oito tokens por vaga. A primeira onda termina
// antes do lote do usuário. A latência inclui rede e concorrência interna.
func calibrarFila(ctx context.Context, agentes []*agenteFila) error {
	vagas := 0
	for _, a := range agentes {
		if !a.calibravel {
			return fmt.Errorf("atualize o PC %d para 0.7 antes de calibrar", a.id)
		}
		vagas += a.vagas
	}
	testes := make([]trabalho, vagas)
	for i := range testes {
		testes[i] = trabalho{Calibrar: true, Tokens: 8}
	}
	respostas, err := distribuir(ctx, agentes, testes)
	if err != nil {
		return err
	}
	tempos := make(map[int][]float64)
	for _, r := range respostas {
		tempos[r.PC] = append(tempos[r.PC], r.ConclusaoMS)
	}
	for _, a := range agentes {
		a.latenciaMS = mediana(tempos[a.id])
	}
	return nil
}

func escolherIndice(ids []int, tarefas []trabalho, curta bool) (int, []int) {
	primeiro, ultimo := ids[0], ids[len(ids)-1]
	if curta && (tarefas[primeiro].Tokens != tarefas[ultimo].Tokens ||
		tarefas[primeiro].Geracao.Tokens != tarefas[ultimo].Geracao.Tokens ||
		len(tarefas[primeiro].Pergunta) != len(tarefas[ultimo].Pergunta)) {
		return ultimo, ids[:len(ids)-1]
	}
	return primeiro, ids[1:]
}

func agendar(ctx context.Context, agentes []*agenteFila, tarefas []trabalho, politica string) ([]retorno, error) {
	inicio := time.Now()
	ordem := ordemFila(tarefas, politica)
	sust := politica == "sustentavel"
	if sust {
		agentes = append([]*agenteFila(nil), agentes...)
		sort.SliceStable(agentes, func(i, j int) bool { return agentes[i].latenciaMS < agentes[j].latenciaMS })
	}
	tempos := make([]time.Time, len(tarefas))
	menor := 0.
	maisRapido := func() {
		menor = 0
		if politica == "adaptativa" || sust {
			for _, a := range agentes {
				if a.latenciaMS > 0 && (menor == 0 || a.latenciaMS < menor) {
					menor = a.latenciaMS
				}
			}
		}
	}
	maisRapido()
	// Uma conexão multiplexada por PC. Somente o coordenador decide o próximo
	// índice. Uma vaga liberada recebe logo a próxima pergunta da fila.
	vida, cancel := context.WithCancel(ctx)
	defer cancel()
	fim := make(chan eventoFila)
	pendentes := map[*agenteFila]map[int]bool{}
	resultados := make([]retorno, len(tarefas))
	proxima := 0
	mandar := func(a *agenteFila) error {
		var indice int
		indice, ordem = escolherIndice(ordem, tarefas, menor > 0 && a.latenciaMS > menor*1.15)
		t := tarefas[indice]
		t.ID = indice
		tempos[indice] = time.Now()
		if err := a.enc.Encode(t); err != nil {
			return err
		}
		pendentes[a][t.ID] = true
		proxima++
		return nil
	}
	for _, a := range agentes {
		pendentes[a] = map[int]bool{}
	}
	if len(agentes) == 0 {
		return nil, errors.New("nenhuma réplica")
	}
	for v := 0; proxima < len(tarefas); v++ {
		antes := proxima
		for _, a := range agentes {
			if a.capacidade() > v && proxima < len(tarefas) {
				if err := mandar(a); err != nil {
					return nil, err
				}
			}
		}
		if antes == proxima {
			break
		}
	}
	// Cada leitura termina após uma resposta. O coordenador inicia a próxima
	// somente se ainda houver uma consulta pendente no mesmo canal.
	ler := func(a *agenteFila) {
		go func() {
			var r retorno
			err := a.dec.Decode(&r)
			select {
			case fim <- eventoFila{r, a, err}:
			case <-vida.Done():
			}
		}()
	}
	for _, a := range agentes {
		if len(pendentes[a]) > 0 {
			ler(a)
		}
	}
	for range tarefas {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case ev := <-fim:
			r, a := ev.item, ev.origem
			if ev.err != nil {
				return nil, fmt.Errorf("PC %d interrompido: %w", a.id, ev.err)
			}
			if !pendentes[a][r.ID] {
				return nil, errors.New("resposta inesperada na fila")
			}
			if r.Erro != "" {
				return nil, fmt.Errorf("PC %d, consulta %d: %s", a.id, r.ID+1, r.Erro)
			}
			delete(pendentes[a], r.ID)
			if sust {
				a.aprender(time.Since(tempos[r.ID]).Seconds()*1000, r)
				maisRapido()
			}
			r.PC = a.id
			r.ConclusaoMS = time.Since(inicio).Seconds() * 1000
			resultados[r.ID] = r
			// Drenar a saída antes de enviar requisições longas pelo mesmo canal.
			if len(pendentes[a]) > 0 || proxima < len(tarefas) {
				ler(a)
			}
			for proxima < len(tarefas) && len(pendentes[a]) < a.capacidade() {
				if err := mandar(a); err != nil {
					return nil, err
				}
			}
		}
	}
	return resultados, nil
}
func (p planoFila) validar() error {
	if len(p.PCs) == 0 {
		return errors.New("informe pelo menos um PC")
	}
	if p.Politica != "" && p.Politica != "dinamica" && p.Politica != "longas" && p.Politica != "adaptativa" && p.Politica != "sustentavel" {
		return errors.New("política desconhecida. Use dinamica, longas, adaptativa ou sustentavel")
	}
	n, teto := len(p.Perguntas), p.Geracao.Tokens
	if p.Teste != nil {
		n, teto = p.Teste.Consultas, p.Teste.Tokens
	}
	if len(p.Limites) > 0 && len(p.Limites) != n {
		return errors.New("informe um limite por consulta")
	}
	for _, v := range p.Limites {
		if v < 1 || v > teto {
			return errors.New("limite por consulta fora do teto de tokens")
		}
	}
	vistos := map[string]bool{}
	for _, pc := range p.PCs {
		if err := pc.validar(); err != nil {
			return err
		}
		chave := strings.ToLower(pc.SSH)
		if vistos[chave] {
			return errors.New("PC duplicado na fila")
		}
		vistos[chave] = true
		if p.Teste != nil && p.Teste.Tokens > pc.Contexto-64 {
			return errors.New("reserve 64 tokens de entrada no teste")
		}
	}
	if t := p.Teste; t != nil {
		if t.Consultas < 1 || t.Tokens < 1 || t.Repeticoes < 1 || len(p.Perguntas) != 0 {
			return errors.New("teste exige quantidades positivas e nenhuma pergunta pessoal")
		}
	} else {
		g := p.Geracao
		if len(p.Perguntas) == 0 || g.TopP <= 0 || g.TopP > 1 || g.Temperatura < 0 || g.Tokens < 1 || g.Seed < -1 || g.Seed > 4294967295 {
			return errors.New("confira perguntas e parâmetros de geração")
		}
		for _, q := range p.Perguntas {
			if strings.TrimSpace(q) == "" {
				return errors.New("pergunta vazia")
			}
		}
	}
	return nil
}
func executarFila(ctx context.Context, args []string) error {
	if len(args) != 1 {
		return errors.New("use TrioIA fila CAMINHO.json")
	}
	path, err := filepath.Abs(args[0])
	if err != nil {
		return err
	}
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	var p planoFila
	d := json.NewDecoder(file)
	d.DisallowUnknownFields()
	if err = d.Decode(&p); err != nil {
		return err
	}
	if d.Decode(new(any)) != io.EOF {
		return errors.New("arquivo de fila contém dados extras")
	}
	if err = p.validar(); err != nil {
		return err
	}
	agentes := make([]*agenteFila, len(p.PCs))
	defer func() {
		for _, a := range agentes {
			if a != nil {
				a.fechar()
			}
		}
	}()
	hash := ""
	inicio := time.Now()
	hashes := make([]string, len(agentes))
	falhas := make([]error, len(agentes))
	var wg sync.WaitGroup
	for i, pc := range p.PCs {
		wg.Add(1)
		go func(i int, pc pcFila) {
			defer wg.Done()
			agentes[i], hashes[i], falhas[i] = abrirAgente(ctx, i+1, pc, p.Teste != nil)
		}(i, pc)
	}
	wg.Wait()
	for i, h := range hashes {
		if falhas[i] != nil {
			return fmt.Errorf("PC %d: %w", i+1, falhas[i])
		}
		if len(h) != 64 || hash != "" && hash != h {
			return errors.New("as réplicas precisam do mesmo GGUF com SHA-256 idêntico")
		}
		hash = h
	}
	fmt.Printf("Réplicas prontas em %d PC(s) · verificação e carga %.2f s\n", len(agentes), time.Since(inicio).Seconds())
	var tarefas []trabalho
	repeticoes := 1
	if t := p.Teste; t != nil {
		repeticoes = t.Repeticoes
		inicioTeste := make([]trabalho, max(len(agentes), t.Consultas))
		for i := range inicioTeste {
			inicioTeste[i].Tokens = min(t.Tokens, 4)
		}
		if _, err = distribuir(ctx, agentes, inicioTeste); err != nil {
			return err
		}
		tarefas = make([]trabalho, t.Consultas)
		for i := range tarefas {
			tarefas[i].Tokens = t.Tokens
		}
	} else {
		for _, q := range p.Perguntas {
			tarefas = append(tarefas, trabalho{Pergunta: q, Geracao: p.Geracao})
		}
	}
	for i, n := range p.Limites {
		if p.Teste != nil {
			tarefas[i].Tokens = n
		} else {
			tarefas[i].Geracao.Tokens = n
		}
	}
	if p.Politica == "adaptativa" && len(agentes) > 1 {
		start := time.Now()
		if err = calibrarFila(ctx, agentes); err != nil {
			return err
		}
		fmt.Printf("Calibração adicional %.3f s", time.Since(start).Seconds())
		for _, a := range agentes {
			fmt.Printf(" · PC %d %.0f ms", a.id, a.latenciaMS)
		}
		fmt.Println()
	}
	if p.Politica == "sustentavel" {
		for _, a := range agentes {
			if a.chave != "" {
				a.chave = chavePerfil(a.chave, p.Teste != nil, p.Geracao.Tokens)
			}
			a.perfil = lerPerfil(a.chave)
			a.latenciaMS = a.perfil.MSPorToken
			fmt.Printf("PC %d · histórico %.2f ms/token · %d de %d vagas\n", a.id, a.latenciaMS, a.capacidade(), a.vagas)
		}
	}
	var taxas []float64
	for range repeticoes {
		inicio = time.Now()
		respostas, e := agendar(ctx, agentes, tarefas, p.Politica)
		if e != nil {
			return e
		}
		elapsed := max(time.Since(inicio).Seconds(), 1e-9)
		soma := 0
		contagem := make([]int, len(agentes))
		concluidas := make([]float64, len(respostas))
		sensores := make([]leituraTermica, len(agentes))
		for i, r := range respostas {
			if p.Teste == nil {
				fmt.Printf("\nPergunta %d · PC %d\n%s\n", i+1, r.PC, r.Texto)
			}
			concluidas[i] = r.ConclusaoMS
			if r.Termico.Segundos >= sensores[r.PC-1].Segundos {
				sensores[r.PC-1] = r.Termico
			}
			soma += r.Dados.Tokens
			contagem[r.PC-1]++
		}
		velocidade := float64(soma) / elapsed
		taxas = append(taxas, velocidade)
		fmt.Printf("Consultas por PC %v · %d tokens · %.3f s · %.2f tokens/s\n", contagem, soma, elapsed, velocidade)
		if p.Politica == "sustentavel" {
			for i, a := range agentes {
				if contagem[i] > 0 {
					a.perfil.salvar(a.chave)
					fmt.Printf("PC %d · média móvel %.2f ms/token · %d de %d vagas\n", a.id, a.latenciaMS, a.capacidade(), a.vagas)
				}
			}
		}
		sort.Float64s(concluidas)
		fmt.Printf("Conclusão desde a entrada no lote · mediana %.0f ms · p95 %.0f ms\n", mediana(concluidas), concluidas[len(concluidas)-1-len(concluidas)/20])
		for i, v := range sensores {
			if v.Sensor != "" {
				fmt.Printf("PC %d · %s · pico %.1f °C · %d pausa(s) · %.2f s acumulados · %d falha(s) de leitura\n", i+1, v.Sensor, v.Pico, v.Pausas, v.Segundos, v.Falhas)
			}
		}
	}
	if p.Teste != nil {
		fmt.Printf("Mediana do lote com entrada · %.2f tokens/s\n", mediana(taxas))
	}
	return nil
}
