package main

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/subtle"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base32"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const protocolo = "TRIO3-B13801"
const porta = "49327"
const tunel = "TUNEL"
const local = "127.0.0.1"

var alfabeto = base32.NewEncoding("0123456789ABCDEFGHJKMNPQRSTVWXYZ").WithPadding(base32.NoPadding)

func segredo() string {
	b := make([]byte, 10)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return alfabeto.EncodeToString(b)
}
func marca(der []byte) string {
	h := sha256.Sum256(der)
	return alfabeto.EncodeToString(h[:])[:20]
}
func igual(a, b string) bool { return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1 }
func privado(ip string) bool {
	a := net.ParseIP(ip)
	return a.To4() != nil && (a.IsPrivate() || vpn(ip)) && a.String() == ip
}

// A faixa compartilhada só é oferecida para iniciar uma central em uma interface VPN identificada.
func vpn(ip string) bool {
	v := net.ParseIP(ip).To4()
	return v != nil && v[0] == 100 && v[1] >= 64 && v[1] <= 127
}
func enderecos() []string {
	out := []string{}
	ifaces, _ := net.Interfaces()
	for _, i := range ifaces {
		if i.Flags&net.FlagUp == 0 {
			continue
		}
		addrs, _ := i.Addrs()
		for _, a := range addrs {
			ip, _, err := net.ParseCIDR(a.String())
			if err == nil && privado(ip.String()) {
				if vpn(ip.String()) && !interfaceVPN(i.Name) {
					continue
				}
				out = append(out, ip.String())
			}
		}
	}
	return out
}
func certificado() (tls.Certificate, error) {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		return tls.Certificate{}, err
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 128))
	if err != nil {
		return tls.Certificate{}, err
	}
	t := &x509.Certificate{SerialNumber: serial, Subject: pkix.Name{CommonName: "TrioIA"}, DNSNames: []string{"TrioIA"},
		NotBefore: time.Now().Add(-10 * time.Minute), NotAfter: time.Now().Add(48 * time.Hour),
		KeyUsage: x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
	der, err := x509.CreateCertificate(rand.Reader, t, t, &key.PublicKey, key)
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}, err
}

// O cabeçalho deve terminar exatamente no LF. Os bytes seguintes pertencem ao RPC.
func linha(c net.Conn, prazo time.Duration) (string, error) {
	c.SetReadDeadline(time.Now().Add(prazo))
	var buf [65536]byte
	for i := range buf {
		if _, e := io.ReadFull(c, buf[i:i+1]); e != nil {
			return "", e
		}
		if buf[i] == '\n' {
			return string(buf[:i]), nil
		}
		if buf[i] < 32 || buf[i] > 126 {
			break
		}
	}
	return "", errors.New("mensagem de controle inválida")
}
func enviar(c net.Conn, texto string) error {
	c.SetWriteDeadline(time.Now().Add(10 * time.Second))
	_, err := io.WriteString(c, texto+"\n")
	return err
}

type medidor struct {
	io.Writer
	soma *atomic.Int64
}

func (m medidor) Write(b []byte) (int, error) {
	n, e := m.Writer.Write(b)
	m.soma.Add(int64(n))
	return n, e
}
func ponte(ctx context.Context, a, b net.Conn, total *atomic.Int64) {
	a.SetDeadline(time.Time{})
	b.SetDeadline(time.Time{})
	encerrar := func() { a.Close(); b.Close() }
	parar := context.AfterFunc(ctx, encerrar)
	defer parar()
	done := make(chan struct{})
	go func() { io.Copy(medidor{a, total}, b); encerrar(); close(done) }()
	io.Copy(medidor{b, total}, a)
	encerrar()
	<-done
}

type parceiro struct {
	ip                 string
	hw                 equipamento
	id                 string
	respostas          sync.Map
	ram, trafego, uso  atomic.Int64
	latencia, economia atomic.Int64
	comprimir          atomic.Bool
	mbps               atomic.Int64
	segunda            net.Listener
	canal              net.Conn
	proxy              net.Listener
	ctx                context.Context
	parar              context.CancelFunc
	pendentes          sync.Map
}

func (p *parceiro) servir() {
	defer p.parar()
	defer p.proxy.Close()
	if p.segunda != nil {
		defer p.segunda.Close()
	}
	if enviar(p.canal, "OK") != nil {
		return
	}
	aceitar := func(l net.Listener, via int) {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go p.encaminhar(c, via)
		}
	}
	go aceitar(p.proxy, 0)
	if p.segunda != nil {
		go aceitar(p.segunda, 1)
	}
	for {
		msg, err := linha(p.canal, 25*time.Second)
		if err == nil && strings.HasPrefix(msg, "ACK ") {
			args := strings.SplitN(msg, " ", 3)
			if len(args) == 3 {
				if ch, ok := p.respostas.LoadAndDelete(args[1]); ok {
					ch.(chan string) <- args[2]
				}
			}
			continue
		}
		if err == nil && strings.HasPrefix(msg, "PONG ") {
			n, e := strconv.ParseInt(strings.TrimPrefix(msg, "PONG "), 10, 64)
			if e == nil {
				p.latencia.Store(max(0, time.Now().UnixMicro()-n))
			}
			continue
		}
		if err != nil || !strings.HasPrefix(msg, "RAM ") {
			return
		}
		valores := strings.Fields(msg)
		if len(valores) != 3 {
			return
		}
		carga, err := strconv.Atoi(valores[2])
		if err != nil || carga < 0 || carga > 100 {
			return
		}
		p.uso.Store(int64(carga))
		n, err := strconv.Atoi(valores[1])
		if err != nil || n < 0 {
			return
		}
		p.ram.Store(int64(n))
		if enviar(p.canal, fmt.Sprintf("ALIVE %d", time.Now().UnixMicro())) != nil {
			return
		}
	}
}
func (p *parceiro) encaminhar(c net.Conn, via int) {
	defer c.Close()
	ticket := segredo() + segredo()
	resposta := make(chan net.Conn)
	p.pendentes.Store(ticket, resposta)
	defer p.pendentes.Delete(ticket)
	verbo := "OPEN"
	compacta := p.comprimir.Load()
	if compacta {
		verbo += "Z"
	}
	if via == 1 {
		verbo += "2"
	}
	if enviar(p.canal, verbo+" "+ticket) != nil {
		return
	}
	select {
	case d := <-resposta:
		if compacta {
			ponteCompacta(p.ctx, c, d, &p.trafego, &p.economia, int(p.mbps.Load()))
		} else {
			ponte(p.ctx, c, d, &p.trafego)
		}
	case <-p.ctx.Done():
	case <-time.After(15 * time.Second):
	}
}

type central struct {
	ctx                context.Context
	parar              context.CancelFunc
	entrada            net.Listener
	cfg                *tls.Config
	ip, chave, convite string
	mu                 sync.Mutex
	pares              []*parceiro
}

func abrirCentral(parent context.Context, ip string) (*central, error) {
	endereco := ip
	if ip == tunel {
		endereco = local
	} else if !privado(ip) || !slices.Contains(enderecos(), ip) {
		return nil, errors.New("selecione o IPv4 privado da rede de teste")
	}
	cert, e := certificado()
	if e != nil {
		return nil, e
	}
	l, e := net.Listen("tcp4", net.JoinHostPort(endereco, porta))
	if e != nil {
		return nil, e
	}
	ctx, cancel := context.WithCancel(parent)
	h := &central{ctx: ctx, parar: cancel, entrada: l, ip: ip, chave: segredo(),
		cfg: &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS12}}
	code := marca(cert.Certificate[0]) + h.chave
	groups := []string{}
	for i := 0; i < len(code); i += 4 {
		groups = append(groups, code[i:i+4])
	}
	h.convite = ip + " " + strings.Join(groups, "-")
	context.AfterFunc(ctx, func() { l.Close() })
	go h.ouvir()
	return h, nil
}
func (h *central) atuais() []*parceiro {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]*parceiro(nil), h.pares...)
}
func (h *central) ouvir() {
	vagas := make(chan struct{}, 128)
	for {
		c, e := h.entrada.Accept()
		if e != nil {
			return
		}
		remoto := c.RemoteAddr().(*net.TCPAddr).IP.String()
		if (h.ip == tunel && remoto != local) || (h.ip != tunel && (!privado(remoto) || remoto == h.ip)) {
			c.Close()
			continue
		}
		select {
		case vagas <- struct{}{}:
			go h.receber(c, remoto, vagas)
		default:
			c.Close()
		}
	}
}
func (h *central) receber(raw net.Conn, ip string, vagas chan struct{}) {
	negociando, entregue := true, false
	fechar := context.AfterFunc(h.ctx, func() { raw.Close() })
	defer func() {
		fechar()
		if negociando {
			<-vagas
		}
		if !entregue {
			raw.Close()
		}
	}()
	raw.SetDeadline(time.Now().Add(10 * time.Second))
	c := tls.Server(raw, h.cfg)
	if c.HandshakeContext(h.ctx) != nil {
		return
	}
	primeira, e := linha(c, 15*time.Second)
	if e != nil {
		return
	}
	args := strings.Split(primeira, " ")
	if len(args) == 2 && args[0] == "DATA" {
		for _, p := range h.atuais() {
			if p == nil || p.ip != ip {
				continue
			}
			if ch, ok := p.pendentes.LoadAndDelete(args[1]); ok {
				select {
				case ch.(chan net.Conn) <- c:
					entregue = true
				case <-p.ctx.Done():
				case <-time.After(3 * time.Second):
				}
				return
			}
		}
		return
	}
	if len(args) != 4 || args[0] != protocolo || !igual(args[1], h.chave) {
		enviar(c, "DENIED")
		return
	}
	ram, e := strconv.Atoi(args[2])
	if e != nil || ram <= 0 {
		return
	}
	var hw equipamento
	if decodificar(args[3], &hw) != nil || hw.validar() != nil {
		return
	}
	l, e := net.Listen("tcp4", local+":0")
	if e != nil {
		return
	}
	h.mu.Lock()
	ocupado := false
	for _, p := range h.pares {
		if p.ip == ip {
			ocupado = true
			break
		}
	}
	if ocupado || h.ctx.Err() != nil {
		h.mu.Unlock()
		l.Close()
		enviar(c, "FULL")
		return
	}
	ctx, cancel := context.WithCancel(h.ctx)
	p := &parceiro{ip: ip, id: segredo(), hw: hw, canal: c, proxy: l, ctx: ctx, parar: cancel}
	if hw.Expansoes {
		p.segunda, e = net.Listen("tcp4", local+":0")
		if e != nil {
			cancel()
			l.Close()
			h.mu.Unlock()
			return
		}
	}
	p.ram.Store(int64(ram))
	h.pares = append(h.pares, p)
	h.mu.Unlock()
	negociando = false
	<-vagas
	p.servir()
	h.mu.Lock()
	for i, x := range h.pares {
		if x == p {
			h.pares = append(h.pares[:i], h.pares[i+1:]...)
			break
		}
	}
	h.mu.Unlock()
}

type auxiliar struct {
	ip, senha         string
	cfg               *tls.Config
	trafego, economia atomic.Int64
	pronto            atomic.Bool
	atual             atomic.Pointer[recursos]
}

func novoAuxiliar(convite string) (*auxiliar, error) {
	parts := strings.Fields(convite)
	if len(parts) < 2 || (parts[0] != tunel && !privado(parts[0])) {
		return nil, errors.New("cole o convite completo com IPv4 privado e código")
	}
	for _, ip := range enderecos() {
		if ip == parts[0] {
			return nil, errors.New("o coordenador deve estar em outro PC")
		}
	}
	code := strings.NewReplacer("-", "", "O", "0", "L", "1", "I", "1").Replace(strings.ToUpper(strings.Join(parts[1:], "")))
	if len(code) != 36 || strings.Trim(code, "0123456789ABCDEFGHJKMNPQRSTVWXYZ") != "" {
		return nil, errors.New("código inválido. Confira os nove grupos")
	}
	// A confiança vem do identificador do certificado presente no convite, inclusive em cada conexão de dados.
	cfg := &tls.Config{MinVersion: tls.VersionTLS12, ServerName: "TrioIA", InsecureSkipVerify: true,
		VerifyConnection: func(s tls.ConnectionState) error {
			if len(s.PeerCertificates) == 0 || !igual(marca(s.PeerCertificates[0].Raw), code[:20]) {
				return errors.New("certificado divergente. Confira o convite atual")
			}
			return nil
		}}
	if parts[0] == tunel {
		parts[0] = local
	}
	return &auxiliar{ip: parts[0], senha: code[20:], cfg: cfg}, nil
}
func (a *auxiliar) conectar(ctx context.Context) (net.Conn, error) {
	timeout, stop := context.WithTimeout(ctx, 10*time.Second)
	defer stop()
	d := tls.Dialer{Config: a.cfg}
	return d.DialContext(timeout, "tcp4", net.JoinHostPort(a.ip, porta))
}
func (a *auxiliar) ligar(ctx context.Context, destino, ticket string, compacta bool, mbps int) {
	d, e := a.conectar(ctx)
	if e != nil {
		return
	}
	defer d.Close()
	dial := net.Dialer{Timeout: 3 * time.Second}
	c, e := dial.DialContext(ctx, "tcp4", destino)
	if e != nil {
		return
	}
	defer c.Close()
	if enviar(d, "DATA "+ticket) == nil {
		if compacta {
			ponteCompacta(ctx, c, d, &a.trafego, &a.economia, mbps)
		} else {
			ponte(ctx, c, d, &a.trafego)
		}
	}
}

func codificar(v any) string { b, _ := json.Marshal(v); return base64.RawStdEncoding.EncodeToString(b) }
func decodificar(s string, v any) error {
	b, e := base64.RawStdEncoding.DecodeString(s)
	if e != nil {
		return e
	}
	return json.Unmarshal(b, v)
}
func (p *parceiro) iniciar(ctx context.Context, e escolha) error {
	p.comprimir.Store(e.Comprimir)
	p.mbps.Store(int64(e.LinkMbps))
	id := segredo()
	ch := make(chan string, 1)
	p.respostas.Store(id, ch)
	defer p.respostas.Delete(id)
	if err := enviar(p.canal, "RUN "+id+" "+codificar(e)); err != nil {
		return err
	}
	select {
	case msg := <-ch:
		if msg != "OK" {
			return errors.New(msg)
		}
		return nil
	case <-p.ctx.Done():
		return errors.New("auxiliar desconectado")
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(90 * time.Second):
		return errors.New("auxiliar não confirmou a configuração")
	}
}
func (a *auxiliar) executar(parent context.Context, hw equipamento) error {
	if err := hw.validar(); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	c, e := a.conectar(ctx)
	if e != nil {
		if errors.Is(e, context.DeadlineExceeded) {
			return fmt.Errorf("tempo limite ao conectar a %s na porta TCP %s. Confira o endereço do coordenador, a rota da VPN e a permissão de entrada desse aplicativo no firewall privado", a.ip, porta)
		}
		return fmt.Errorf("confira o convite e a porta TCP 49327. %w", e)
	}
	defer c.Close()
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	if e = enviar(c, fmt.Sprintf("%s %s %d %s", protocolo, a.senha, memoria(), codificar(hw))); e != nil {
		return e
	}
	msg, e := linha(c, 10*time.Second)
	if e != nil {
		return errors.New("sem confirmação do coordenador. Confira se todos usam a versão 0.5")
	}
	if msg == "FULL" {
		return errors.New("este endereço IP já participa da sessão")
	}
	if msg != "OK" {
		return errors.New("convite inválido ou versões incompatíveis")
	}
	a.pronto.Store(true)
	if hw.Nuvem {
		fmt.Println("Agente de nuvem conectado por TLS. Aguardando trabalho.")
	}
	defer a.pronto.Store(false)
	go func() {
		ticker := time.NewTicker(3 * time.Second)
		defer ticker.Stop()
		for {
			if enviar(c, fmt.Sprintf("RAM %d %d", memoria(), uso.Load())) != nil {
				c.Close()
				return
			}
			select {
			case <-ticker.C:
			case <-ctx.Done():
				return
			}
		}
	}()
	dir := ""
	if hw.cacheFixo {
		root, err := os.UserCacheDir()
		if err != nil {
			return err
		}
		var soltar func()
		dir, soltar, err = abrirCacheFixo(root)
		if err != nil {
			return err
		}
		defer soltar()
	} else if hw.CacheDisco {
		dir, _ = os.MkdirTemp("", "TrioIA-RPC-")
		if dir != "" {
			defer os.RemoveAll(dir)
		}
	}
	var servico, segundo *processo
	var destino, outro string
	var compacta bool
	var mbps int
	var encerrar context.CancelFunc
	var job context.Context
	liberar := func() {
		if servico != nil {
			encerrar()
			servico.fechar()
			if segundo != nil {
				segundo.fechar()
				segundo = nil
			}
			servico = nil
			a.atual.Store(nil)
		}
	}
	defer liberar()
	for {
		msg, err := linha(c, 24*time.Second)
		if err != nil {
			return errors.New("sessão encerrada ou conexão interrompida")
		}
		if strings.HasPrefix(msg, "ALIVE ") {
			if err := enviar(c, "PONG "+strings.TrimPrefix(msg, "ALIVE ")); err != nil {
				return err
			}
			continue
		}
		if msg == "BYE" {
			return errRemovido
		}
		fluxo := hw.Fluxo && (strings.HasPrefix(msg, "READ") || strings.HasPrefix(msg, "WRITE"))
		if (fluxo || strings.HasPrefix(msg, "COPY ") || strings.HasPrefix(msg, "FREE ")) && hw.Sonda && servico == nil {
			verbo, id, _ := strings.Cut(msg, " ")
			if len(id) != 16 {
				return errors.New("identificador de medição inválido")
			}
			valor := memoria()
			if fluxo {
				valor = fluxoRemoto(ctx, hw, verbo)
			} else if verbo == "COPY" {
				valor = medirCopia(ctx)
			}
			if err := enviar(c, fmt.Sprintf("ACK %s %d", id, valor)); err != nil {
				return err
			}
			continue
		}
		if msg == "STOP" {
			liberar()
			continue
		}
		if strings.HasPrefix(msg, "RUN ") {
			args := strings.SplitN(msg, " ", 3)
			if len(args) != 3 {
				return errors.New("pedido de recursos inválido")
			}
			liberar()
			var escolha escolha
			if decodificar(args[2], &escolha) != nil || escolha.Papel == "off" {
				return errors.New("configuração inválida")
			}
			r, err := hw.resolver(escolha)
			compacta = escolha.Comprimir
			mbps = escolha.LinkMbps
			if escolha.Duplo && r.N < 2 {
				err = errors.New("duas vias exigem pelo menos duas threads")
			}
			if dir != "" && escolha.CacheMiB > 0 && escolha.CacheMiB <= 1<<30 && espaco(dir) > int64(escolha.CacheMiB+2048)<<20 {
				r.Diretorio = dir
			}
			if err == nil {
				novoJob, pararJob := context.WithCancel(ctx)
				job, encerrar = novoJob, pararJob
				servico, destino, err = rpc(job, r.via(escolha.Duplo, 0))
				if err == nil && escolha.Duplo {
					segundo, outro, err = rpc(job, r.via(true, 1))
				}
				if err != nil {
					encerrar()
					liberar()
				} else {
					a.atual.Store(&r)
					for _, m := range []*processo{servico, segundo} {
						if m != nil {
							go func(j context.Context, m *processo) {
								<-m.fim
								if j.Err() == nil {
									c.Close()
								}
							}(job, m)
						}
					}
				}
			}
			resposta := "OK"
			if err != nil {
				resposta = "Falha no motor do auxiliar. Consulte a janela dele para detalhes."
				fmt.Println(err)
			}
			if enviar(c, "ACK "+args[1]+" "+resposta) != nil {
				return errors.New("coordenador indisponível")
			}
			continue
		}
		verbo, ticket, _ := strings.Cut(msg, " ")
		if len(ticket) == 32 && (verbo == "OPEN" || verbo == "OPENZ" || verbo == "OPEN2" || verbo == "OPENZ2") {
			if servico == nil {
				continue
			}
			if strings.Contains(verbo, "Z") != compacta {
				return errors.New("compressão não negociada")
			}
			alvo := destino
			if strings.HasSuffix(verbo, "2") {
				if segundo == nil {
					continue
				}
				alvo = outro
			}
			go a.ligar(job, alvo, ticket, compacta, mbps)
			continue
		}
		return errors.New("controle incompatível")
	}
}
