package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed painel.html
var html string

func painel(parent context.Context) error {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	c := &controle{ctx: ctx, fim: cancel, inicio: map[string]int64{}}
	c.view.Status = "Escolha a função deste PC."
	l, e := net.Listen("tcp4", local+":0")
	if e != nil {
		return e
	}
	key := segredo() + segredo()
	base := "http://" + l.Addr().String()
	url := base + "/#" + key
	if os.Getenv("SOMAR_VIEW") == "lab" {
		url = base + "/?view=lab#" + key
	}
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		w.Header().Set("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
		if r.Host != l.Addr().String() {
			http.Error(w, "Host inválido", 403)
			return
		}
		if r.Method == "GET" && r.URL.Path == "/" {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			io.WriteString(w, html)
			return
		}
		if !igual(r.Header.Get("Authorization"), "Bearer "+key) || r.Header.Get("Origin") != "" && r.Header.Get("Origin") != base {
			http.Error(w, "Acesso local inválido", 403)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == "GET" && r.URL.Path == "/info":
			json.NewEncoder(w).Encode(map[string]any{"IPs": enderecos(), "Local": localHW, "Max": maxDispositivos, "Catalogo": catalogo})
		case r.Method == "GET" && r.URL.Path == "/estado":
			json.NewEncoder(w).Encode(c.situacao())
		case r.Method == "POST" && r.URL.Path == "/acao":
			var p pedido
			if json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&p) != nil {
				http.Error(w, "pedido inválido", 400)
				return
			}
			if err := c.acao(p); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			json.NewEncoder(w).Encode(map[string]bool{"ok": true})
		default:
			http.NotFound(w, r)
		}
	})
	srv := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 8 * time.Second, WriteTimeout: 10 * time.Second, IdleTimeout: 20 * time.Second, MaxHeaderBytes: 8192}
	go func() {
		<-ctx.Done()
		timeout, stop := context.WithTimeout(context.Background(), 2*time.Second)
		defer stop()
		srv.Shutdown(timeout)
	}()
	fmt.Println("Trio IA · painel privado deste PC. Mantenha o terminal aberto.")
	fmt.Println(url)
	if os.Getenv("TRIO_SEM_NAVEGADOR") != "1" {
		abrir(url)
	}
	err := srv.Serve(l)
	cancel()
	c.mu.Lock()
	c.encerrar()
	c.mu.Unlock()
	c.jobs.Wait()
	if !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

var uso atomic.Int64

func amostrar(ctx context.Context) {
	i, t := tempos()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			idle, total := tempos()
			if total > t && idle >= i && idle-i <= total-t {
				uso.Store(int64(100 - 100*(idle-i)/(total-t)))
			}
			i, t = idle, total
		}
	}
}

type no struct {
	ID, IP          string
	HW              equipamento
	Livre           int
	Uso, Bytes, RTT int64
}
type resposta struct {
	Pergunta, Texto, Estado string
	Dados                   metricas
}
type medicao struct {
	Numero, Perguntas, Respostas, Tokens, Limite, Seed int
	Temperatura, TopP, Segundos, Velocidade            float64
	Interrompida                                       bool
}
type estado struct {
	Fluxo                                               []json.RawMessage
	Termico                                             leituraTermica
	Modo, Convite, Status, Operacao, Arquivo, Atividade string
	Conectado, Pronto                                   bool
	Nos                                                 []no
	Plano                                               *plano
	Simulacao                                           *plano
	Estudo                                              *estudo
	Medicao                                             *medicao
	Respostas                                           []resposta
	Resumo                                              string
	Trafego, Originais                                  map[string]int64
	Ajuste                                              *ajuste
	Evento                                              string
	Recuperacoes, Ajustes                               int
}
type pedido struct {
	Fluxo                                     json.RawMessage
	Repetir                                   int
	Acao, IP, Convite, ID, Pasta              string
	Limite, Modelo                            int
	Cores                                     []int
	GPUs                                      []string
	Config                                    opcoes
	Teste                                     preferencias
	Memorias                                  []int
	Continuar, Nuvem, CacheDisco, ManterCache bool
	Geracao                                   geracao
	Perguntas                                 []string
}
type controle struct {
	mu                sync.Mutex
	ctx               context.Context
	fim               context.CancelFunc
	view              estado
	h                 *central
	a                 *auxiliar
	s                 *sessao
	cancelA, cancelOp context.CancelFunc
	jobs              sync.WaitGroup
	inicio            map[string]int64
	medicoes          int
}

func (c *controle) pares() []*parceiro {
	if c.h == nil {
		return nil
	}
	return c.h.atuais()
}
func (c *controle) situacao() estado {
	c.mu.Lock()
	defer c.mu.Unlock()
	v := c.view
	v.Fluxo = slices.Clone(v.Fluxo)
	v.Termico = temperatura()
	if v.Estudo != nil {
		copia := *v.Estudo
		copia.Resultados = slices.Clone(copia.Resultados)
		v.Estudo = &copia
	}
	v.Respostas = slices.Clone(c.view.Respostas)
	v.Nos = []no{{ID: "local", HW: localHW, Livre: memoria(), Uso: uso.Load()}}
	if c.a != nil {
		v.Conectado = c.a.pronto.Load()
		if v.Conectado {
			v.Status = "Conectado a " + c.a.ip + " por TLS."
		}
		v.Nos[0].Bytes = c.a.trafego.Load()
		if atual := c.a.atual.Load(); atual != nil {
			v.Atividade = atual.String()
		} else {
			v.Atividade = "Em espera"
		}
	}
	if c.h != nil {
		v.Nos[0].IP = c.h.ip
		for _, p := range c.pares() {
			v.Nos = append(v.Nos, no{p.id, p.ip, p.hw, int(p.ram.Load()), p.uso.Load(), max(int64(0), p.trafego.Load()-c.inicio[p.id]), p.latencia.Load()})
		}
	}
	v.Pronto = c.s != nil
	return v
}
func (c *controle) limparModelo() {
	if c.s != nil {
		c.s.fechar()
		c.s = nil
	}
	c.view.Plano = nil
	c.view.Ajuste = nil
	c.view.Evento = ""
	c.view.Recuperacoes = 0
	c.view.Ajustes = 0
	c.view.Respostas = nil
	c.view.Resumo = ""
	c.view.Medicao = nil
	c.view.Trafego = nil
	c.view.Originais = nil
	c.inicio = map[string]int64{}
}
func (c *controle) encerrar() {
	if c.cancelOp != nil {
		c.cancelOp()
	}
	if c.cancelA != nil {
		c.cancelA()
	}
	c.limparModelo()
	if c.h != nil {
		c.h.parar()
		c.h.entrada.Close()
	}
	c.a = nil
	c.h = nil
	c.view = estado{Arquivo: c.view.Arquivo, Status: "Sessão encerrada."}
}
func (c *controle) tarefa(nome string, fn func(context.Context) (string, error)) {
	ctx, cancel := context.WithCancel(c.ctx)
	c.cancelOp = cancel
	c.view.Operacao = nome
	c.jobs.Add(1)
	go func() {
		defer c.jobs.Done()
		defer cancel()
		texto, e := fn(ctx)
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.view.Operacao != nome {
			return
		}
		c.view.Operacao = ""
		if nome == "pergunta" && (e != nil || ctx.Err() != nil) {
			for i, r := range c.view.Respostas {
				if r.Estado == "Na fila" || r.Estado == "Gerando" {
					c.view.Respostas[i].Estado = "Interrompida"
				}
			}
		}
		c.cancelOp = nil
		if c.s != nil && c.s.falhou() && c.ctx.Err() == nil {
			c.tratarFalha(c.s)
			return
		}
		if ctx.Err() != nil {
			c.view.Status = "Operação interrompida."
			return
		}
		if e != nil {
			c.view.Status = e.Error()
			return
		}
		c.view.Status = texto
	}()
}
func (c *controle) acao(p pedido) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ctx.Err() != nil {
		return errors.New("painel encerrado")
	}
	if p.Acao == "sair" {
		c.fim()
		return nil
	}
	if p.Acao == "parar" && c.cancelOp != nil {
		c.cancelOp()
		return nil
	}
	if c.view.Operacao != "" {
		return errors.New("aguarde ou interrompa a operação atual")
	}
	if c.a != nil && p.Acao != "encerrar" {
		return errors.New("desconecte o auxiliar antes de alterar a função")
	}
	switch p.Acao {
	case "fluxo":
		return c.rodarFluxo(p)
	case "encerrar":
		c.encerrar()
	case "criar":
		if c.s != nil || c.h != nil || (p.IP != tunel && !slices.Contains(enderecos(), p.IP)) {
			return errors.New("confira a sessão e o IP privado")
		}
		h, e := abrirCentral(c.ctx, p.IP)
		if e != nil {
			return e
		}
		c.h = h
		c.view.Modo = "central"
		c.view.Convite = h.convite
		c.view.Status = "Compartilhe o convite somente com os auxiliares de confiança."
	case "retirar":
		for _, node := range c.pares() {
			if node.id == p.ID {
				if c.s != nil {
					for _, d := range c.s.plano.Nos {
						if d.par == node {
							return errors.New("descarregue o modelo antes de desconectar este PC")
						}
					}
				}
				enviar(node.canal, "BYE")
				node.canal.Close()
				return nil
			}
		}
		return errors.New("este auxiliar já saiu")
	case "entrar":
		if c.h != nil || c.s != nil {
			return errors.New("já existe uma sessão")
		}
		hw, e := localHW.oferta(p.Cores, p.GPUs, p.Limite)
		if e != nil {
			return e
		}
		hw.CacheDisco = p.CacheDisco
		hw.cacheFixo = p.CacheDisco && p.ManterCache
		hw.Nuvem = p.Nuvem
		a, e := novoAuxiliar(p.Convite)
		if e != nil {
			return e
		}
		hw.Nuvem = hw.Nuvem || vpn(a.ip)
		ctx, cancel := context.WithCancel(c.ctx)
		c.a = a
		c.cancelA = cancel
		c.view.Modo = "auxiliar"
		c.view.Status = "Validando o convite…"
		c.jobs.Add(1)
		go func() {
			defer c.jobs.Done()
			defer cancel()
			err := a.executar(ctx, hw)
			c.mu.Lock()
			defer c.mu.Unlock()
			if c.a == a {
				c.a = nil
				c.view.Modo = ""
				c.view.Status = "Sessão encerrada."
				if err != nil {
					c.view.Status = err.Error()
				}
			}
		}()
	case "baixar":
		if c.s != nil || p.Modelo < 0 || p.Modelo >= len(catalogo) {
			return errors.New("selecione um modelo do catálogo")
		}
		c.view.Status = "Consultando o Hugging Face…"
		c.tarefa("download", func(ctx context.Context) (string, error) {
			path, e := catalogo[p.Modelo].baixar(ctx, strings.TrimSpace(p.Pasta), func(txt string) { c.mu.Lock(); c.view.Status = txt; c.mu.Unlock() })
			if e == nil {
				c.mu.Lock()
				c.view.Arquivo = path
				c.view.Plano = nil
				c.mu.Unlock()
			}
			return "Modelo disponível. SHA-256 confirmado.", e
		})
	case "simular":
		return c.simular(p)
	case "otimizar":
		return c.otimizar(p)
	case "planejar", "carregar":
		if c.s != nil {
			return errors.New("descarregue o modelo atual")
		}
		op := p.Config
		op.Arquivo = strings.TrimSpace(op.Arquivo)
		plano, e := calcular(op, localHW, c.pares())
		if e != nil {
			c.view.Plano = nil
			return e
		}
		c.view.Arquivo = op.Arquivo
		c.view.Plano = &plano
		if p.Acao == "planejar" {
			c.view.Status = fmt.Sprintf("Previsão de %d etapas em %d recurso(s) de %d PC(s).", plano.Blocos+1, len(plano.Nos), plano.quantidade())
			return nil
		}
		if plano.Alerta && !p.Continuar {
			return errors.New("RAM: a previsão ultrapassa a margem disponível. Há risco de lentidão ou falha por falta de memória. Continuar?")
		}
		c.view.Status = "Aplicando recursos e carregando as camadas…"
		c.view.Respostas = nil
		c.view.Medicao = nil
		c.view.Ajuste = nil
		c.view.Resumo = ""
		c.view.Evento = ""
		c.view.Trafego = nil
		c.view.Originais = nil
		c.view.Ajustes = 0
		c.view.Recuperacoes = 0
		for _, d := range plano.Nos {
			if d.par != nil {
				c.inicio[d.ID] = d.par.trafego.Load()
			}
		}
		c.tarefa("carga", func(ctx context.Context) (string, error) {
			if _, e := c.ativar(ctx, plano); e != nil {
				if ctx.Err() == nil && op.Recuperar && slices.ContainsFunc(plano.Nos, func(d destino) bool { return d.par != nil && d.par.ctx.Err() != nil }) {
					if _, e = c.repor(ctx, plano); e == nil {
						return "Carga concluída após redistribuir as etapas.", nil
					}
				}
				return "", e
			}
			return fmt.Sprintf("Confirmadas %d etapas em %d recurso(s) de %d PC(s) · %d consulta(s) simultânea(s).", plano.Blocos+1, len(plano.Nos), plano.quantidade(), op.Paralelo), nil
		})
	case "equilibrar":
		s, a := c.s, c.view.Ajuste
		if s == nil || a == nil || !a.Aplicavel {
			return errors.New("sem ajuste pendente")
		}
		c.tarefa("ajuste", func(ctx context.Context) (string, error) {
			novo, err := c.ajustar(ctx, s, a)
			if err != nil {
				return "", err
			}
			if novo.plano.Op.distribuicao == nil {
				return "Plano anterior mantido.", nil
			}
			return "Distribuição aplicada.", nil
		})
	case "descarregar":
		c.limparModelo()
		c.view.Status = "Modelo descarregado. A configuração pode ser alterada."
	case "perguntar":
		s := c.s
		g := p.Geracao
		if s == nil || len(p.Perguntas) == 0 {
			return errors.New("carregue o modelo e escreva uma pergunta")
		}
		if g.Tokens == 0 || g.Tokens < -1 || g.Temperatura < 0 || g.TopP <= 0 || g.TopP > 1 || g.Seed < -1 || g.Seed > 4294967295 {
			return errors.New("verifique limite de saída, temperatura, top-p e semente")
		}
		for _, q := range p.Perguntas {
			if strings.TrimSpace(q) == "" {
				return errors.New("consulta vazia")
			}
		}
		c.view.Respostas = make([]resposta, len(p.Perguntas))
		c.view.Trafego = nil
		c.view.Originais = nil
		c.view.Resumo = ""
		c.view.Medicao = nil
		for i, q := range p.Perguntas {
			c.view.Respostas[i] = resposta{Pergunta: q, Estado: "Na fila"}
		}
		c.view.Status = "Executando consultas…"
		c.tarefa("pergunta", func(ctx context.Context) (string, error) { return c.executarLote(ctx, s, p.Perguntas, g) })
	default:
		return errors.New("operação não reconhecida")
	}
	return nil
}
func (c *controle) executarLote(ctx context.Context, s *sessao, qs []string, g geracao) (string, error) {
	c.mu.Lock()
	a := c.view.Ajuste
	c.mu.Unlock()
	if a != nil && a.Aplicavel && s.plano.Op.Reequilibrar {
		novo, e := c.ajustar(ctx, s, a)
		if e != nil {
			return "", e
		}
		s = novo
	}
	inicio := time.Now()
	repetido := false
	for {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		s.tempos()
		base := map[string]int64{}
		economia := map[string]int64{}
		for _, d := range s.plano.Nos {
			if d.par != nil {
				base[d.ID] = d.par.trafego.Load()
				economia[d.ID] = d.par.economia.Load()
			}
		}
		var fila atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < min(len(qs), s.plano.Op.Paralelo); w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					i := int(fila.Add(1)) - 1
					if i >= len(qs) || ctx.Err() != nil || s.falhou() {
						return
					}
					c.mu.Lock()
					if c.s != s {
						c.mu.Unlock()
						return
					}
					if c.view.Respostas[i].Dados.Segundos > 0 {
						c.mu.Unlock()
						continue
					}
					c.view.Respostas[i] = resposta{Pergunta: qs[i], Estado: "Gerando"}
					c.mu.Unlock()
					stats, err := s.instancia(w).perguntar(ctx, qs[i], g, func(t string) {
						c.mu.Lock()
						if c.s == s {
							c.view.Respostas[i].Texto += t
						}
						c.mu.Unlock()
					})
					c.mu.Lock()
					if c.s == s {
						r := &c.view.Respostas[i]
						r.Dados = stats
						r.Estado = "Concluída"
						if ctx.Err() != nil {
							r.Estado = "Interrompida"
						} else if err != nil {
							r.Estado = err.Error()
						} else if stats.Motivo == "length" {
							r.Estado = "Limite atingido"
						}
					}
					c.mu.Unlock()
				}
			}()
		}
		wg.Wait()
		if s.falhou() && ctx.Err() == nil {
			novo, e := c.recuperar(ctx, s)
			if e != nil {
				c.mu.Lock()
				for i, r := range c.view.Respostas {
					if r.Dados.Segundos == 0 {
						c.view.Respostas[i].Estado = "Interrompida"
					}
				}
				c.mu.Unlock()
				return "", e
			}
			repetido = true
			s = novo
			continue
		}
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.s != s {
			return "", errors.New("modelo indisponível. Verifique os participantes")
		}
		c.view.Trafego = map[string]int64{}
		c.view.Originais = map[string]int64{}
		for _, d := range s.plano.Nos {
			if d.par != nil {
				c.view.Trafego[d.ID] = d.par.trafego.Load() - base[d.ID]
				c.view.Originais[d.ID] = c.view.Trafego[d.ID] + d.par.economia.Load() - economia[d.ID]
			}
		}
		soma, final := 0, 0
		for i, r := range c.view.Respostas {
			if r.Estado == "Na fila" {
				c.view.Respostas[i].Estado = "Interrompida"
			}
			if r.Dados.Segundos > 0 {
				final++
				soma += r.Dados.Tokens
			}
		}
		elapsed := time.Since(inicio).Seconds()
		c.view.Ajuste = nil
		if s.plano.Op.Divisao == "adaptativa" && ctx.Err() == nil && final == len(qs) && !repetido {
			tempos, rede := s.tempos()
			c.view.Ajuste = ajustarRede(s.plano, tempos, rede)
		}
		c.medicoes++
		c.view.Medicao = &medicao{Numero: c.medicoes, Perguntas: len(qs), Respostas: final, Tokens: soma, Limite: g.Tokens, Seed: g.Seed, Temperatura: g.Temperatura, TopP: g.TopP, Segundos: elapsed, Velocidade: float64(soma) / elapsed, Interrompida: ctx.Err() != nil}
		c.view.Resumo = fmt.Sprintf("%d/%d respostas · %d tokens · %.2f s · %.2f tokens/s no lote", final, len(qs), soma, elapsed, float64(soma)/elapsed)
		if repetido {
			c.view.Resumo += " · lote recuperado, inclui recarga e novas tentativas"
		}
		return c.view.Resumo, nil
	}
}
