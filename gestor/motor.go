package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

func portaLocal() (string, error) {
	l, e := net.Listen("tcp4", local+":0")
	if e != nil {
		return "", e
	}
	defer l.Close()
	return l.Addr().String(), nil
}

type processo struct {
	parar context.CancelFunc
	fim   chan struct{}
	erro  error
}

func (p *processo) fechar() { p.parar(); <-p.fim }
func (p *processo) falha() error {
	<-p.fim
	if p.erro == nil {
		return errors.New("o motor encerrou a execução")
	}
	return p.erro
}
func iniciar(parent context.Context, nome string, args []string, rec recursos, senha string, log func(string)) (*processo, error) {
	ctx, cancel := context.WithCancel(parent)
	proc := &processo{parar: cancel, fim: make(chan struct{})}
	cmd := comando(ctx, nome, args, rec.IDs)
	cmd.Dir = pasta
	cmd.Env = ambiente(rec)
	if senha != "" {
		cmd.Env = append(cmd.Env, "LLAMA_API_KEY="+senha)
	}
	pipe, e := cmd.StdoutPipe()
	if e != nil {
		cancel()
		return nil, e
	}
	cmd.Stderr = cmd.Stdout
	if e = cmd.Start(); e != nil {
		cancel()
		return nil, fmt.Errorf("não foi possível iniciar %s. Verifique as permissões e a pasta motor. %w", nome, e)
	}
	if e = vincular(cmd, rec.IDs); e != nil {
		cancel()
		cmd.Wait()
		return nil, fmt.Errorf("não foi possível aplicar a afinidade. %w", e)
	}
	vigiar(cmd, proc.fim)
	go func() {
		defer close(proc.fim)
		br := bufio.NewReaderSize(pipe, 65536)
		motivo := ""
		for {
			linha, err := br.ReadSlice('\n')
			if err == bufio.ErrBufferFull {
				continue
			}
			s := string(linha)
			if len(s) < 360 && (strings.Contains(s, "error while loading") || strings.Contains(s, "not found") || strings.Contains(s, "failed to load model") || strings.Contains(s, "out of memory")) {
				motivo = strings.TrimSpace(s)
			}
			if len(s) > 0 {
				log(s)
			}
			if err != nil {
				break
			}
		}
		if err := cmd.Wait(); err != nil {
			proc.erro = fmt.Errorf("motor encerrado (%s). Verifique memória, bibliotecas e conexão. %s", err, motivo)
		}
	}()
	return proc, nil
}

type gguf struct{ *bufio.Reader }

func (g gguf) numero(n int) (uint64, error) {
	var b [8]byte
	_, e := io.ReadFull(g, b[:n])
	return binary.LittleEndian.Uint64(b[:]), e
}
func (g gguf) ignorar(tipo, q uint64) error {
	larguras := []uint64{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}
	if tipo >= uint64(len(larguras)) || q > 4194304 {
		return errors.New("metadados GGUF inválidos")
	}
	if tipo == 9 {
		sub, e := g.numero(4)
		if e != nil || sub == 9 {
			return errors.New("array inválido")
		}
		n, e := g.numero(8)
		if e != nil {
			return e
		}
		return g.ignorar(sub, n)
	}
	if tipo == 8 {
		for ; q > 0; q-- {
			n, e := g.numero(8)
			if e != nil || n > 268435456 {
				return errors.New("string GGUF inválida")
			}
			if _, e = g.Discard(int(n)); e != nil {
				return e
			}
		}
		return nil
	}
	_, e := g.Discard(int(larguras[tipo] * q))
	return e
}

var particionado = regexp.MustCompile("(?i)-([0-9]{5})-of-([0-9]{5})[.]gguf$")

// O motor carrega as demais partes a partir da primeira. Considere todos os pesos na estimativa.
func tamanhoModelo(path string) (int64, int, error) {
	n := 1
	sufixo := particionado.FindStringSubmatch(path)
	if sufixo != nil {
		n, _ = strconv.Atoi(sufixo[2])
		if n == 0 || sufixo[1] != "00001" {
			return 0, 0, errors.New("abra a primeira parte do modelo, terminada em -00001-of-XXXXX.gguf")
		}
	}
	var total int64
	for i := 1; i <= n; i++ {
		parte := path
		if i > 1 {
			parte = strings.TrimSuffix(path, sufixo[0]) + fmt.Sprintf("-%05d-of-%05d.gguf", i, n)
		}
		st, err := os.Stat(parte)
		if err != nil || !st.Mode().IsRegular() || st.Size() == 0 || st.Size() > math.MaxInt64-total {
			return 0, 0, fmt.Errorf("parte %d de %d ausente ou inválida. Confira %s", i, n, parte)
		}
		total += st.Size()
	}
	return total, n, nil
}

type opcoes struct {
	Residente                                     bool
	LinkMbps                                      int
	ThreadsEntrada, PrefixoMiB                    int
	FixarCPU, SemEspera, PriorizarSoma, Memorizar bool
	Arquivo, Divisao, Cache                       string
	Economico, Antecipar, SaidaLocal              bool
	Comprimir, Reempacotar, Duplo                 bool
	Rascunho                                      string
	Propostas                                     int
	ensaio                                        bool
	Nos                                           []escolha
	Contexto, Lote, Micro, Paralelo               int
	Recuperar, Reequilibrar, AceitarRisco         bool
	Limiar                                        int
	distribuicao                                  map[string]int
}
type destino struct {
	ID, Nome, Dispositivo, Chave, Motor string
	Etapas, Threads, Livre              int
	IDs                                 []int
	Alerta                              bool
	par                                 *parceiro
	item                                escolha
	ram                                 int
	UsaRAM                              bool
	CustoMiB, OrcamentoMiB              float64
}
type plano struct {
	Contextos                        map[string]int
	ContextoTreino                   int
	Nos                              []destino
	Blocos, Partes                   int
	Bytes                            int64
	Alerta, Retorno                  bool
	Local                            recursos
	Op                               opcoes
	Detalhado, KVConhecido           bool
	EntradaMiB, KVMiB, FaltaLocalMiB float64
	mapa, rascunho                   mapaModelo
	RascunhoMiB, pesosRascunho       float64
	ramLocal                         int
	prefixo                          []float64
}

func calcular(op opcoes, hw equipamento, pares []*parceiro) (plano, error) {
	var p plano
	if !filepath.IsAbs(op.Arquivo) {
		return p, errors.New("informe o caminho completo do GGUF")
	}
	mapa, n, partes, err := mapaLocal(op.Arquivo)
	if err != nil {
		return p, err
	}
	return calcularMapa(op, hw, pares, mapa, n, partes, memoria())
}
func calcularMapa(op opcoes, hw equipamento, pares []*parceiro, mapa mapaModelo, tamanho int64, partes, ramLocal int) (plano, error) {
	blocos := mapa.blocos
	p := plano{Bytes: tamanho, Partes: partes, mapa: mapa, ramLocal: ramLocal}
	if op.Cache != "" && op.Cache != "f16" && op.Cache != "f16_q8" && op.Cache != "q8_0" && op.Cache != "q4_0" {
		return p, errors.New("precisão do cache inválida")
	}
	if op.Contexto < 1 || op.Paralelo < 1 || op.Contexto > math.MaxInt32/op.Paralelo || op.Lote < 1 || op.Lote > math.MaxInt32 || op.Micro < 1 || op.Micro > op.Lote {
		return p, errors.New("contexto, consultas e lotes devem ser positivos. O microlote deve caber no lote e o contexto total precisa caber no motor")
	}
	if err := validarFases(op, hw.Limite); err != nil {
		return p, err
	}
	p.Op = op
	p.Blocos = blocos
	leader := false
	seen := map[string]bool{}
	var localGPU []destino
	for _, e := range op.Nos {
		if seen[e.ID] {
			return p, errors.New("PC duplicado")
		}
		seen[e.ID] = true
		if e.Papel == "off" && e.ID != "local" && e.Reserva == "" {
			continue
		}
		m := hw
		ram := ramLocal
		var par *parceiro
		if e.ID == "local" {
			leader = true
		} else {
			for _, v := range pares {
				if v.id == e.ID {
					par = v
					break
				}
			}
			if par == nil || par.ctx.Err() != nil {
				return p, errors.New("um PC selecionado saiu. Revise os participantes")
			}
			m = par.hw
			ram = int(par.ram.Load())
		}
		r, err := m.resolver(e)
		if err != nil {
			return p, fmt.Errorf("%s · %w", m.Nome, err)
		}
		if par == nil {
			p.Local = r
			p.Local.Dev = ""
		}
		if e.Papel == "off" {
			if e.Reserva != "" {
				e.Papel = e.Reserva
				if _, err := m.resolver(e); err != nil {
					return p, err
				}
			}
			continue
		}
		if e.Reserva != "" {
			return p, errors.New("um participante ativo não pode ser reserva")
		}
		for _, dev := range strings.Split(e.Papel, ",") {
			d := destino{ID: e.ID, Nome: m.Nome, Dispositivo: dev, Chave: e.ID + "/" + dev, Threads: r.N, IDs: r.IDs, Livre: m.livre(dev, ram), ram: ram, UsaRAM: dev == "CPU" || m.UMA[dev], item: e, par: par}
			if par != nil {
				p.Nos = append(p.Nos, d)
			} else if dev == "CPU" {
				p.Nos = append([]destino{d}, p.Nos...)
			} else {
				localGPU = append(localGPU, d)
			}
		}
	}
	if !leader {
		return p, errors.New("escolha a função do coordenador")
	}
	p.Nos = append(p.Nos, localGPU...)
	n := len(p.Nos)
	total := blocos + 1
	if n == 0 {
		return p, errors.New("ative pelo menos um PC")
	}
	if n > total {
		return p, fmt.Errorf("este modelo oferece %d etapas. Selecione no máximo esse número de dispositivos", total)
	}
	acc := n
	if p.Nos[0].Dispositivo == "CPU" && p.Nos[0].par == nil {
		acc--
	}
	// Reserva uma posição RPC apenas para a projeção de saída no coordenador.
	p.Retorno = op.SaidaLocal && p.Nos[0].ID == "local" && p.Nos[0].Dispositivo == "CPU" && p.Nos[n-1].par != nil
	if p.Retorno {
		acc++
	}
	if acc > maxDispositivos {
		return p, fmt.Errorf("o motor ampliado aceita %d dispositivos além da CPU do coordenador. Desmarque %d", maxDispositivos, acc-maxDispositivos)
	}
	if op.Limiar < 0 || op.Limiar > 100 {
		return p, errors.New("o limiar de redistribuição deve ficar entre 0 e 100%")
	}
	idx := 0
	for i := range p.Nos {
		d := &p.Nos[i]
		if d.par == nil && (d.Dispositivo == "CPU" || n == 1) {
			d.Motor = d.Dispositivo
		} else {
			d.Motor = fmt.Sprintf("RPC%d", idx)
			idx++
		}
	}
	pesos := make([]float64, n)
	soma := 0.0
	for i, d := range p.Nos {
		switch op.Divisao {
		case "adaptativa", "memoria", "capacidade":
			pesos[i] = float64(max(1, d.Livre-max(512, d.Livre/5)))
			if op.Divisao == "adaptativa" {
				carga := uso.Load()
				if d.par != nil {
					carga = d.par.uso.Load()
				}
				if d.Dispositivo == "CPU" {
					pesos[i] *= math.Sqrt(float64(min(d.Threads, len(d.IDs)))) * (1 - float64(carga)*.0075)
				} else {
					pesos[i] *= 2
				}
			}
		case "igual":
			pesos[i] = 1
		case "manual":
			if d.item.Etapas != nil {
				d.item.Peso = d.item.Etapas[d.Dispositivo]
			}
			if d.item.Peso < 1 || d.item.Peso > total {
				return p, fmt.Errorf("%s precisa de 1 a %d etapas", d.Nome, total)
			}
			pesos[i] = float64(d.item.Peso)
		default:
			return p, errors.New("divisão inválida")
		}
		if op.distribuicao != nil {
			pesos[i] = float64(op.distribuicao[d.Chave])
			if pesos[i] <= 0 {
				return p, errors.New("falta um dispositivo no ajuste")
			}
		}
		soma += pesos[i]
	}
	if (op.Divisao == "manual" || op.distribuicao != nil) && int(soma) != total {
		return p, fmt.Errorf("a soma das etapas deve ser %d. Soma atual %d", total, int(soma))
	}
	usados := 0
	parcial := 0.0
	for i, w := range pesos {
		parcial += w
		fronteira := min(total-(n-1-i), max(usados+1, int(math.Round(float64(total)*parcial/soma))))
		d := &p.Nos[i]
		d.Etapas = fronteira - usados
		usados = fronteira
	}
	if e := p.prepararExtras(); e != nil {
		return p, e
	}
	p.custos()
	p.orcamentos()
	if op.Divisao == "capacidade" && op.distribuicao == nil {
		p.distribuirCapacidade()
	}
	p.conferir()
	return p, nil
}

type sessao struct {
	fases              perfilFases
	cache              respostasRecentes
	propostos, aceitos atomic.Int64
	via                int
	segunda            *sessao
	uma                sync.Once
	amostras           temposCalculo
	ctx                context.Context
	cancelar           context.CancelFunc
	chave, base        string
	plano              plano
	processo, gpu      *processo
	http               *http.Client
}

func (s *sessao) fechar() {
	s.uma.Do(func() {
		s.cancelar()
		if s.segunda != nil {
			s.segunda.fechar()
		}
		if s.processo != nil {
			s.processo.fechar()
		}
		if s.gpu != nil {
			s.gpu.fechar()
		}
		for _, d := range s.plano.Nos {
			if s.via == 0 && d.par != nil && d.Dispositivo == strings.Split(d.item.Papel, ",")[0] {
				enviar(d.par.canal, "STOP")
			}
		}
		s.http.CloseIdleConnections()
	})
}
func (s *sessao) requisicao(ctx context.Context, rota string, dados []byte) (*http.Response, error) {
	metodo := "GET"
	if dados != nil {
		metodo = "POST"
	}
	req, e := http.NewRequestWithContext(ctx, metodo, s.base+rota, bytes.NewReader(dados))
	if e != nil {
		return nil, e
	}
	req.Header.Set("Authorization", "Bearer "+s.chave)
	req.Header.Set("Content-Type", "application/json")
	return s.http.Do(req)
}

var atribuicao = regexp.MustCompile("layer +([0-9]+) assigned to device (CPU|RPC[0-9]+|Vulkan[0-9]+)\\b")

func carregarVia(parent context.Context, p plano, via int) (*sessao, error) {
	addr, e := portaLocal()
	if e != nil {
		return nil, e
	}
	ctx, cancel := context.WithCancel(parent)
	s := &sessao{via: via, ctx: ctx, cancelar: cancel, plano: p, chave: segredo() + segredo(), base: "http://" + addr,
		http: &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	ok := false
	defer func() {
		if !ok {
			s.fechar()
		}
	}()
	type resposta struct {
		nome string
		err  error
	}
	resultado := make(chan resposta, len(p.Nos))
	var endpoints []string
	var divisao []int
	esperados := map[string]int{}
	remoto := 0
	minimos := map[*parceiro]int64{}
	r := p.Local.via(p.Op.Duplo, via)
	for _, d := range p.Nos {
		if d.par == nil {
			continue
		}
		par := d.par
		if _, ok := minimos[par]; ok {
			continue
		}
		minimos[par] = par.trafego.Load()
		go func() {
			select {
			case <-par.ctx.Done():
				cancel()
			case <-ctx.Done():
			}
		}()
		if via == 1 {
			continue
		}
		x := d.item
		x.Comprimir = p.Op.Comprimir
		x.LinkMbps = p.Op.LinkMbps
		x.Duplo = p.Op.Duplo
		x.CacheMiB = 0
		for _, dest := range p.Nos {
			if dest.par == par {
				x.CacheMiB += int(math.Ceil(dest.CustoMiB))
			}
		}
		go func() { resultado <- resposta{d.Nome, par.iniciar(ctx, x)} }()
	}
	// Aguarde o envio de todos os RUN antes de enviar STOP após um erro.
	var falha error
	for range minimos {
		if via == 1 {
			break
		}
		resposta := <-resultado
		if resposta.err != nil && falha == nil {
			falha = fmt.Errorf("%s · %w", resposta.nome, resposta.err)
			cancel()
		}
	}
	if falha != nil {
		return nil, falha
	}
	var extras []string
	var localGPUs []string
	for _, d := range p.Nos {
		if d.par == nil && d.Dispositivo != "CPU" {
			localGPUs = append(localGPUs, d.Dispositivo)
		}
	}
	registrados := map[*parceiro]bool{}
	for _, d := range p.Nos {
		esperados[d.Motor] = d.Etapas
		if d.Motor == "CPU" {
			continue
		}
		remoto += d.Etapas
		if d.par != nil {
			if !registrados[d.par] {
				l := d.par.proxy
				if via == 1 {
					l = d.par.segunda
				}
				endpoints = append(endpoints, l.Addr().String())
				registrados[d.par] = true
			}
		} else if len(p.Nos) == 1 {
			r.Dev = d.Dispositivo
			extras = append(extras, "--device", d.Dispositivo)
			continue
		} else if s.gpu == nil {
			gpuRec := r
			gpuRec.Dev = strings.Join(localGPUs, ",")
			var endpoint string
			s.gpu, endpoint, e = rpc(ctx, gpuRec)
			if e != nil {
				return nil, e
			}
			go func() {
				select {
				case <-s.gpu.fim:
					cancel()
				case <-ctx.Done():
				}
			}()
			endpoints = append(endpoints, endpoint)
		}
		divisao = append(divisao, d.Etapas*2)
	}
	saida := ""
	if p.Retorno {
		// A CPU nativa recebe o prefixo. A última etapa volta via loopback
		// para que o vetor do vocabulário não atravesse a rede física.
		var endpoint string
		s.gpu, endpoint, e = rpc(ctx, r)
		if e != nil {
			return nil, e
		}
		go func() {
			select {
			case <-s.gpu.fim:
				cancel()
			case <-ctx.Done():
			}
		}()
		saida = fmt.Sprintf("RPC%d", len(divisao))
		esperados[saida] = 1
		esperados["CPU"]--
		remoto++
		endpoints = append(endpoints, endpoint)
		divisao = append(divisao, 2)
	}
	if len(endpoints) > 0 {
		extras = append(extras, "--rpc", strings.Join(endpoints, ","))
		if len(divisao) > 1 {
			// Cada fronteira fica no meio de duas etapas, evitando arredondar para a etapa vizinha.
			divisao[0]--
			divisao[len(divisao)-1]++
			var ts []string
			for _, x := range divisao {
				ts = append(ts, strconv.Itoa(x))
			}
			extras = append(extras, "-ts", strings.Join(ts, ","))
		}
	}
	op := p.Op
	op.Paralelo = dividir(op.Paralelo, op.Duplo, via)
	r.Medir = op.Divisao == "adaptativa" && len(p.Nos) > 1
	args := []string{"--host", local, "--port", strings.Split(addr, ":")[1], "-ngl", strconv.Itoa(remoto), "-sm", "layer", "-t", strconv.Itoa(r.N), "-tb", strconv.Itoa(op.threadsLote(r.N, via)),
		"-c", strconv.Itoa(op.Contexto * op.Paralelo), "-np", strconv.Itoa(op.Paralelo), "-cb", "-b", strconv.Itoa(op.Lote), "-ub", strconv.Itoa(op.Micro), "--fit", "off", "--offline", "--no-mmproj", "--no-ui", "--no-warmup", "--load-mode", op.modoCarga(), "-lv", "5", "--log-colors", "off", "-m", op.Arquivo}
	if op.Cache == "f16_q8" {
		args = append(args, "-ctk", "f16", "-ctv", "q8_0", "-fa", "on")
	} else if op.Cache == "q8_0" || op.Cache == "q4_0" {
		args = append(args, "-ctk", op.Cache, "-ctv", op.Cache, "-fa", "on")
	}
	args = append(args, op.argumentosExtras(r.N)...)
	args = append(args, op.afinidade(r)...)
	if op.ensaio {
		args = append(args, "--no-cache-prompt")
	}
	args = append(args, extras...)
	vistos := map[string]bool{}
	contagem := map[string]int{}
	pronto := make(chan error, 1)
	s.processo, e = iniciar(ctx, "llama-server", args, r, s.chave, func(line string) {
		if strings.HasPrefix(line, "TRIO_US ") {
			if saida != "" && strings.HasPrefix(line, "TRIO_US "+saida+" ") {
				line = strings.Replace(line, saida, "CPU", 1)
			}
			s.amostras.adicionar(line)
			return
		}
		if strings.Contains(line, "assigned to device") {
			m := atribuicao.FindStringSubmatch(line)
			if m != nil && !vistos[m[1]] {
				vistos[m[1]] = true
				contagem[m[2]]++
			}
		}
		if strings.Contains(line, "server_run_i: model loaded") {
			var problema error
			for dev, n := range esperados {
				if contagem[dev] != n {
					problema = fmt.Errorf("divisão não confirmada em %s. Previstas %d etapas, observadas %d", dev, n, contagem[dev])
					break
				}
			}
			select {
			case pronto <- problema:
			default:
			}
		}
	})
	if e != nil {
		return nil, e
	}
	select {
	case <-s.processo.fim:
		return nil, s.processo.falha()
	case <-ctx.Done():
		return nil, errors.New("carga interrompida ou auxiliar desconectado")
	case err := <-pronto:
		if err != nil {
			return nil, err
		}
	}
	for par, b := range minimos {
		if par.trafego.Load()-b < 1024 {
			return nil, fmt.Errorf("sem tráfego do modelo em %s", par.ip)
		}
	}
	timeout, stop := context.WithTimeout(ctx, 20*time.Second)
	defer stop()
	for timeout.Err() == nil {
		resp, err := s.requisicao(timeout, "/health", nil)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				ok = true
				return s, nil
			}
		}
		time.Sleep(200 * time.Millisecond)
	}
	return nil, errors.New("motor não ficou pronto")
}

type geracao struct {
	Tokens            int
	Temperatura, TopP float64
	Seed              int
	Sistema           string
}
type metricas struct {
	Reutilizada                           bool
	Tokens, Propostos, Aceitos, Instancia int
	Velocidade, Segundos, PrimeiroMS      float64
	Motivo                                string
}

func (s *sessao) perguntar(ctx context.Context, q string, g geracao, delta func(string)) (metricas, error) {
	if !s.plano.Op.Memorizar || g.Temperatura != 0 || g.Seed < 0 || s.plano.Op.ensaio {
		return s.gerar(ctx, q, g, delta)
	}
	return s.cache.responder(ctx, q, g, delta, s.gerar)
}
func (s *sessao) gerar(ctx context.Context, q string, g geracao, delta func(string)) (metricas, error) {
	inicio := time.Now()
	var stats metricas
	stats.Instancia = s.via + 1
	msgs := []map[string]string{}
	if g.Sistema != "" {
		msgs = append(msgs, map[string]string{"role": "system", "content": g.Sistema})
	}
	msgs = append(msgs, map[string]string{"role": "user", "content": q})
	payload, _ := json.Marshal(map[string]any{"messages": msgs, "max_tokens": g.Tokens, "temperature": g.Temperatura, "top_p": g.TopP, "seed": g.Seed, "stream": true, "stream_options": map[string]bool{"include_usage": true}})
	r, e := s.requisicao(ctx, "/v1/chat/completions", payload)
	if e != nil {
		return stats, e
	}
	defer r.Body.Close()
	if r.StatusCode != 200 {
		return stats, fmt.Errorf("HTTP %d. Confira contexto, modelo e parâmetros de geração", r.StatusCode)
	}
	scan := bufio.NewScanner(r.Body)
	for scan.Scan() {
		line := scan.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		if line == "data: [DONE]" {
			stats.Segundos = time.Since(inicio).Seconds()
			return stats, nil
		}
		var v struct {
			Choices []struct {
				Delta struct{ Content string }
				Stop  string `json:"finish_reason"`
			}
			Timings struct {
				N         int     `json:"predicted_n"`
				Vel       float64 `json:"predicted_per_second"`
				Propostos int     `json:"draft_n"`
				Aceitos   int     `json:"draft_n_accepted"`
			}
		}
		if e = json.Unmarshal([]byte(line[6:]), &v); e != nil {
			return stats, e
		}
		for _, item := range v.Choices {
			if item.Delta.Content != "" {
				if stats.PrimeiroMS == 0 {
					stats.PrimeiroMS = float64(time.Since(inicio).Microseconds()) / 1000
				}
				delta(item.Delta.Content)
			}
			if item.Stop != "" {
				stats.Motivo = item.Stop
			}
		}
		if v.Timings.N > 0 {
			stats.Propostos, stats.Aceitos = v.Timings.Propostos, v.Timings.Aceitos
			stats.Tokens = v.Timings.N
			stats.Velocidade = v.Timings.Vel
		}
	}
	return stats, errors.New("resposta interrompida")
}
