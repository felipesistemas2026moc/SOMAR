package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func ler(ctx context.Context, r *bufio.Reader, rotulo string) (string, error) {
	fmt.Print(rotulo)
	result := make(chan string, 1)
	go func() {
		s, err := r.ReadString('\n')
		if err == nil || s != "" {
			result <- strings.TrimSpace(s)
		}
		close(result)
	}()
	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case s, ok := <-result:
		if !ok {
			return "", errors.New("entrada encerrada")
		}
		return s, nil
	}
}
func linhaComando(ctx context.Context, args []string) error {
	if args[0] == "nuvem" {
		path := ""
		if len(args) > 1 {
			path = args[1]
		}
		return servidorNuvem(ctx, path)
	}
	r := bufio.NewReader(os.Stdin)
	n := min(maxThreads, max(1, runtime.NumCPU()/2))
	if len(args) > 1 {
		v, e := strconv.Atoi(args[1])
		if e != nil || v < 1 || v > maxThreads {
			return errors.New("quantidade de threads inválida")
		}
		n = v
	}
	switch args[0] {
	case "auxiliar":
		convite, e := ler(ctx, r, "Cole o convite do coordenador e pressione Enter\n")
		if e != nil {
			return e
		}
		a, e := novoAuxiliar(convite)
		if e != nil {
			return e
		}
		filho, stop := context.WithCancel(ctx)
		defer stop()
		go func() {
			for !a.pronto.Load() {
				select {
				case <-filho.Done():
					return
				case <-time.After(200 * time.Millisecond):
				}
			}
			fmt.Printf("Conectado por TLS a %s · %d threads · Ctrl+C para sair\n", a.ip, n)
			var anterior int64
			for {
				select {
				case <-filho.Done():
					return
				case <-time.After(3 * time.Second):
				}
				v := a.trafego.Load()
				if v != anterior {
					fmt.Printf("%.2f MiB transferidos · %d MiB livres\n", float64(v)/1048576, memoria())
					anterior = v
				}
			}
		}()
		hw, e := localHW.oferta(nil, nil, n)
		if e != nil {
			return e
		}
		return a.executar(filho, hw)
	case "coordenador":
		fmt.Println("Endereços deste PC", strings.Join(enderecos(), ", "))
		ip, e := ler(ctx, r, "IPv4 da rede de teste\n")
		if e != nil {
			return e
		}
		h, e := abrirCentral(ctx, ip)
		if e != nil {
			return e
		}
		defer h.parar()
		fmt.Println("Convite para os auxiliares")
		fmt.Println(h.convite)
		nr, e := ler(ctx, r, "Número de auxiliares CPU (0 para execução local)\n")
		if e != nil {
			return e
		}
		total, e := strconv.Atoi(nr)
		if e != nil || total < 0 || total > maxDispositivos {
			return errors.New("quantidade incompatível com o motor")
		}
		var pares []*parceiro
		for {
			pares = h.atuais()
			if len(pares) >= total {
				break
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(250 * time.Millisecond):
			}
		}
		pares = pares[:total]
		lista := []escolha{{ID: "local", Papel: "CPU", Threads: n, SMT: true}}
		for _, p := range pares {
			fmt.Println("PC", p.hw.Nome, p.ip)
			lista = append(lista, escolha{ID: p.id, Papel: "CPU", Threads: min(len(p.hw.Cores), p.hw.Limite), SMT: true})
		}
		path, e := ler(ctx, r, "Caminho do GGUF de texto\n")
		if e != nil {
			return e
		}
		path, e = filepath.Abs(path)
		if e != nil {
			return e
		}
		p, e := calcular(opcoes{Arquivo: path, Divisao: "memoria", Nos: lista, Contexto: 2048, Paralelo: 1, Lote: 128, Micro: 128}, localHW, pares)
		if e != nil {
			return e
		}
		if p.Alerta {
			res, _ := ler(ctx, r, "Pouca RAM livre. Continuar mesmo assim? [s/N]\n")
			if strings.ToLower(res) != "s" {
				return nil
			}
		}
		fmt.Println("Carregando o modelo…")
		s, e := carregar(ctx, p)
		if e != nil {
			return e
		}
		defer s.fechar()
		for _, d := range p.Nos {
			fmt.Println(d.Nome, d.Etapas, "etapas")
		}
		fmt.Println("Distribuição confirmada", "· use /sair para encerrar")
		go func() {
			select {
			case <-s.processo.fim:
				s.cancelar()
			case <-s.ctx.Done():
			}
		}()
		for {
			q, e := ler(s.ctx, r, "Pergunta\n")
			if s.ctx.Err() != nil {
				return errors.New("sessão interrompida. Verifique os auxiliares e o motor")
			}
			if e != nil {
				return e
			}
			if q == "/sair" {
				return nil
			}
			if q == "" {
				continue
			}
			stats, e := s.perguntar(s.ctx, q, geracao{Tokens: 256, Temperatura: .1, TopP: .95, Seed: -1}, func(t string) { fmt.Print(t) })
			fmt.Println()
			if e != nil {
				return e
			}
			fmt.Printf("%d tokens · %.2f tokens/s · %.2f s\n", stats.Tokens, stats.Velocidade, stats.Segundos)
		}
	default:
		fmt.Println("SOMAR 0.9 · Windows e Linux x86-64 · llama.cpp b13801")
		fmt.Println("./SOMAR studio | optimizer       painel local ou laboratório")
		fmt.Println("Aliases: engine=fluxo, core=fila, link=coordenador, node=auxiliar, cloud=nuvem")
		fmt.Println("./SOMAR auxiliar [threads]      auxiliar no terminal")
		fmt.Println("./SOMAR coordenador [threads]   coordenador no terminal")
		fmt.Println("./SOMAR fila plano.json         réplicas locais ou por SSH")
		fmt.Println("./SOMAR fluxo --help            inferência Qwen em N estágios com agrupamento local")
		fmt.Println("./SOMAR estagios --help         protótipo Qwen2.5 de 0,5B com Python")
		fmt.Println("./SOMAR ffn --help              laboratório de matrizes com Python")
		fmt.Println("./SOMAR telemetria --help        previsão offline com Python e NumPy")
		fmt.Println("./SOMAR mcp                     consulta local por stdio com Python e SDK mcp")
		fmt.Println("./SOMAR nuvem [agente.json]     auxiliar por VPN privada")
		return nil
	}
}

var ferramentas = map[string]string{
	"fluxo": "fluxo.py", "telemetria": "laboratorio_telemetria.py", "estagios": "pipeline_qwen.py", "ffn": "laboratorio_ffn.py", "mcp": "trio_mcp.py",
}

// Os nomes dos scripts vêm do próprio pacote. No Windows a extração normal
// mantém os arquivos e as DLLs na mesma pasta até o interpretador sair.
func ferramenta(ctx context.Context, nome string, args []string) error {
	script, ok := ferramentas[nome]
	if !ok {
		return errors.New("ferramenta desconhecida")
	}
	base, python := pasta, "python"
	if runtime.GOOS != "windows" {
		base = filepath.Dir(pasta)
		python = "python3"
	}
	path, err := exec.LookPath(python)
	if err != nil {
		return errors.New("instale Python 3.11 ou posterior para esta ferramenta opcional")
	}
	cmdArgs := []string{"-B", filepath.Join(base, script)}
	if nome != "mcp" && nome != "telemetria" {
		if localHW.Modulo == "" {
			return errors.New("não foi possível identificar um módulo de CPU compatível")
		}
		cmdArgs = append(cmdArgs, "--motor", pasta, "--modulo", localHW.Modulo)
	}
	cmd := exec.CommandContext(ctx, path, append(cmdArgs, args...)...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1")
	if nome == "fluxo" {
		bin, err := os.Executable()
		if err != nil {
			return err
		}
		cmd.Env = append(cmd.Env, "TRIO_BIN="+bin)
		if len(args) > 0 && args[0] == "--agente" {
			if err := cmd.Start(); err != nil {
				return err
			}
			fim := make(chan struct{})
			vigiar(cmd, fim)
			err = cmd.Wait()
			close(fim)
			if v := temperatura(); v.Sensor != "" {
				fmt.Fprintf(os.Stderr, "CPU · %s · pico %.1f °C · %d pausa(s) · %.2f s · %d falhas de leitura\n", v.Sensor, v.Pico, v.Pausas, v.Segundos, v.Falhas)
			}
			return err
		}
	}
	return cmd.Run()
}
func main() {
	if len(os.Args) > 1 {
		aliases := map[string]string{"core": "fila", "engine": "fluxo", "link": "coordenador", "node": "auxiliar", "cloud": "nuvem"}
		if cmd, ok := aliases[os.Args[1]]; ok {
			os.Args[1] = cmd
		}
		if len(os.Args) == 2 && (os.Args[1] == "studio" || os.Args[1] == "optimizer") {
			if os.Args[1] == "optimizer" {
				os.Setenv("SOMAR_VIEW", "lab")
			}
			os.Args = os.Args[:1]
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	var err error
	if len(os.Args) > 1 && os.Args[1] == "fila" {
		defer stop()
		if err = executarFila(ctx, os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, "SOMAR ·", err)
			stop()
			os.Exit(1)
		}
		return
	}
	limpar, err := preparar()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	ferramentaCLI := len(os.Args) > 1 && ferramentas[os.Args[1]] != ""
	if !ferramentaCLI || (os.Args[1] != "mcp" && os.Args[1] != "telemetria") {
		localHW = inventario()
	}
	if !ferramentaCLI {
		go amostrar(ctx)
	}
	if ferramentaCLI {
		err = ferramenta(ctx, os.Args[1], os.Args[2:])
	} else if len(os.Args) > 1 && os.Args[1] == "--fila-interna" {
		err = servirFila(ctx)
	} else {
		fmt.Printf("SOMAR 0.9 · %s · %d núcleos · %d GPU(s) Vulkan\n", localHW.CPU, len(localHW.Cores), len(localHW.GPUs))
		if len(os.Args) > 1 {
			err = linhaComando(ctx, os.Args[1:])
		} else {
			err = painel(ctx)
		}
	}
	limpar()
	interrompido := ctx.Err() != nil
	stop()
	if err != nil && !interrompido {
		fmt.Fprintln(os.Stderr, "SOMAR ·", err)
		os.Exit(1)
	}
}
