package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

var pasta string
var localHW equipamento

const maxThreads = 512      // GGML_MAX_N_THREADS na revisão b13801
const maxDispositivos = 128 // capacidade do vetor tensor_split de b13801 no motor ampliado
type gpu struct {
	ID, Nome     string
	Total, Livre int
}
type equipamento struct {
	cacheFixo                         bool
	Vetores                           string
	CacheDisco                        bool
	Latencia, Fluxo, Sonda, Expansoes bool
	Nome, SO, CPU, Modulo             string
	UMA                               map[string]bool
	Nuvem                             bool
	Cores                             [][]int
	GPUs                              []gpu
	Limite                            int
	Aviso                             string
}
type escolha struct {
	LinkMbps                 int
	ID, Papel                string
	CacheMiB                 int
	Duplo, Comprimir         bool
	Cores                    []int
	SMT                      bool
	PorNucleo, Threads, Peso int
	Etapas                   map[string]int
	Reserva                  string
}
type recursos struct {
	IDs       []int
	N         int
	Dev       string
	Medir     bool
	Diretorio string
}

func ambiente(r recursos) []string {
	env := []string{}
	for _, v := range os.Environ() {
		key := strings.ToUpper(strings.SplitN(v, "=", 2)[0])
		if key == "TRIO_MEDIR" || strings.HasPrefix(key, "LLAMA_") || strings.HasPrefix(key, "GGML_") || strings.HasPrefix(key, "OMP_") || key == "LD_LIBRARY_PATH" || key == "LD_PRELOAD" || key == "VK_ICD_FILENAMES" && r.Dev == "" {
			continue
		}
		env = append(env, v)
	}
	env = append(env, "OMP_NUM_THREADS="+strconv.Itoa(max(r.N, 1)), "LD_LIBRARY_PATH="+pasta)
	if r.Diretorio != "" {
		env = append(env, "LLAMA_CACHE="+r.Diretorio)
	}
	if r.Medir {
		env = append(env, "TRIO_MEDIR=1")
	}
	if r.Dev != "" {
		env = append(env, "GGML_BACKEND_PATH="+filepath.Join(pasta, plugin))
	}
	return env
}

var umaLinha = regexp.MustCompile(`ggml_vulkan:\s*([0-9]+) = .*?\| uma: 1`)
var moduloLinha = regexp.MustCompile(`ggml-cpu-([a-zA-Z0-9_-]+)[.](?:dll|so)`)

func detalharHardware(h *equipamento, log string) {
	h.UMA = map[string]bool{}
	for _, m := range umaLinha.FindAllStringSubmatch(log, -1) {
		h.UMA["Vulkan"+m[1]] = true
	}
	if m := moduloLinha.FindStringSubmatch(log); len(m) > 0 {
		h.Modulo = m[1]
	}
}

var gpuLinha = regexp.MustCompile("(?m)^\\s*(Vulkan[0-9]+): (.+) \\(([0-9]+) MiB, ([0-9]+) MiB free\\)")

func inventario() equipamento {
	h := equipamento{Vetores: vetores(), Latencia: true, Fluxo: true, Sonda: true, Expansoes: true, SO: runtime.GOOS, Limite: maxThreads, GPUs: []gpu{}}
	h.Nome, _ = os.Hostname()
	h.CPU, h.Cores = topologia()
	if len(h.Cores) == 0 {
		h.Aviso = "Não foi possível confirmar a topologia de CPU. Verifique as permissões."
	}
	ctx, stop := context.WithTimeout(context.Background(), 30*time.Second)
	defer stop()
	cmd := comando(ctx, "llama-server", []string{"-lv", "5", "--list-devices"}, nil)
	cmd.Dir = pasta
	cmd.Env = ambiente(recursos{Dev: "detectar"})
	out, err := cmd.CombinedOutput()
	detalharHardware(&h, string(out))
	if err != nil {
		h.Aviso = "Falha ao consultar Vulkan. Confira driver e bibliotecas. CPU continua selecionável."
		if strings.Contains(string(out), "libgomp.so.1: cannot open") {
			h.Aviso = "Falta libgomp.so.1. No Ubuntu, confira o pacote libgomp1 ou use a instrução do guia para a pasta motor."
		}
		return h
	}
	for _, m := range gpuLinha.FindAllStringSubmatch(string(out), -1) {
		name := strings.ToLower(m[2])
		if strings.Contains(name, "llvmpipe") || strings.Contains(name, "swiftshader") || strings.Contains(name, "lavapipe") {
			continue
		}
		t, _ := strconv.Atoi(m[3])
		l, _ := strconv.Atoi(m[4])
		h.GPUs = append(h.GPUs, gpu{m[1], m[2], t, l})
	}
	return h
}
func (h equipamento) validar() error {
	if len(h.Nome) > 255 || h.Limite < 1 || h.Limite > maxThreads || len(h.Cores) < 1 {
		return errors.New("inventário de CPU inválido")
	}
	for _, g := range h.Cores {
		if len(g) == 0 {
			return errors.New("grupo de CPU vazio")
		}
	}
	for _, g := range h.GPUs {
		if !gpuID.MatchString(g.ID) || g.Total < 0 || g.Livre < 0 {
			return errors.New("inventário de GPU inválido")
		}
	}
	return nil
}

var gpuID = regexp.MustCompile("^Vulkan[0-9]+$")

func (h equipamento) oferta(ids []int, permitidas []string, limite int) (equipamento, error) {
	if limite > 0 {
		h.Limite = limite
	}
	if len(ids) > 0 {
		var groups [][]int
		for i, g := range h.Cores {
			if slices.Contains(ids, i) {
				groups = append(groups, g)
			}
		}
		if len(ids) != len(groups) {
			return h, errors.New("seleção de núcleos inválida")
		}
		h.Cores = groups
	}
	if permitidas != nil {
		gs := []gpu{}
		for _, g := range h.GPUs {
			if slices.Contains(permitidas, g.ID) {
				gs = append(gs, g)
			}
		}
		h.GPUs = gs
	}
	return h, h.validar()
}
func (h equipamento) resolver(e escolha) (recursos, error) {
	var r recursos
	if err := h.validar(); err != nil {
		return r, err
	}
	if e.Papel != "off" {
		seen := map[string]bool{}
		for _, id := range strings.Split(e.Papel, ",") {
			if seen[id] {
				return r, errors.New("dispositivo duplicado")
			}
			seen[id] = true
			if id == "CPU" {
				continue
			}
			index := slices.IndexFunc(h.GPUs, func(g gpu) bool { return id == g.ID })
			if index < 0 {
				return r, errors.New("GPU solicitada indisponível. Confira os recursos autorizados e o driver Vulkan")
			}
			r.Dev = e.Papel
		}
	}
	count := 0
	for i, group := range h.Cores {
		if len(e.Cores) > 0 && !slices.Contains(e.Cores, i) {
			continue
		}
		count++
		if e.SMT {
			r.IDs = append(r.IDs, group...)
		} else {
			r.IDs = append(r.IDs, group[0])
		}
	}
	if count == 0 || len(e.Cores) > 0 && count != len(e.Cores) {
		return r, errors.New("núcleos não oferecidos por este PC")
	}
	if e.PorNucleo < 0 || e.PorNucleo > maxThreads || e.Threads < 0 {
		return r, errors.New("quantidade de threads inválida")
	}
	r.N = e.Threads
	if r.N == 0 {
		r.N = len(r.IDs)
		if e.PorNucleo > 0 {
			r.N = count * e.PorNucleo
		}
	}
	if r.N > h.Limite {
		return r, fmt.Errorf("foram solicitadas %d threads, limite oferecido %d", r.N, h.Limite)
	}
	return r, nil
}
func (h equipamento) livre(dev string, ram int) int {
	for _, g := range h.GPUs {
		if dev == g.ID {
			return g.Livre
		}
	}
	return ram
}
func (r recursos) String() string {
	nome := "CPU"
	if r.Dev != "" {
		nome = r.Dev
	}
	return fmt.Sprintf("%s · %d threads · IDs %v", nome, r.N, r.IDs)
}
func rpc(ctx context.Context, r recursos) (*processo, string, error) {
	addr, e := portaLocal()
	if e != nil {
		return nil, "", e
	}
	dev := "CPU"
	if r.Dev != "" {
		dev = r.Dev
	}
	ready := make(chan bool, 1)
	found := map[string]bool{}
	ids := strings.Split(dev, ",")
	args := []string{"-H", local, "-p", strings.Split(addr, ":")[1], "-t", strconv.Itoa(r.N), "-d", dev}
	if r.Diretorio != "" {
		args = append(args, "-c")
	}
	m, e := iniciar(ctx, "ggml-rpc-server", args, r, "", func(line string) {
		for _, id := range ids {
			if strings.HasPrefix(strings.TrimSpace(line), id+":") {
				found[id] = true
			}
		}
		if strings.Contains(line, "transport") && strings.Contains(line, "TCP") {
			select {
			case ready <- len(found) == len(ids):
			default:
			}
		}
	})
	if e != nil {
		return nil, "", e
	}
	select {
	case ok := <-ready:
		if ok {
			return m, addr, nil
		}
		e = errors.New("dispositivo RPC não confirmado")
	case <-m.fim:
		e = m.falha()
	case <-ctx.Done():
		e = ctx.Err()
	case <-time.After(60 * time.Second):
		e = errors.New("motor RPC não iniciou a tempo")
	}
	m.fechar()
	return nil, "", e
}
