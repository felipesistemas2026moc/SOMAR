package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

var errRemovido = errors.New("participação encerrada pelo coordenador")

func interfaceVPN(nome string) bool {
	nome = strings.ToLower(nome)
	for _, s := range []string{"tailscale", "wireguard", "zerotier", "vpn", "wg", "tun", "tailscale0", "netbird", "tailscale tunnel"} {
		if strings.Contains(nome, s) {
			return true
		}
	}
	return false
}

type agente struct {
	Convite    string
	Cores      []int
	GPUs       []string
	Threads    int
	Reconectar bool
	CacheDisco bool
}

func servidorNuvem(ctx context.Context, arquivo string) error {
	var a agente
	if arquivo != "" {
		f, e := os.Open(arquivo)
		if e != nil {
			return e
		}
		defer f.Close()
		d := json.NewDecoder(f)
		d.DisallowUnknownFields()
		if e = d.Decode(&a); e != nil {
			return errors.New("configuração JSON do agente inválida")
		}
	} else {
		v, e := ler(ctx, bufio.NewReader(os.Stdin), "Convite privado do coordenador por VPN\n")
		if e != nil {
			return e
		}
		a.Convite = v
	}
	if a.Cores != nil && len(a.Cores) == 0 || a.Threads < 0 {
		return errors.New("oferta de CPU inválida")
	}
	h, e := localHW.oferta(a.Cores, a.GPUs, a.Threads)
	if e != nil {
		return e
	}
	h.CacheDisco = a.CacheDisco
	h.Nuvem = true
	fmt.Printf("Agente de nuvem · %d núcleos · teto de %d threads · %d GPU(s) · reconexão %t\n", len(h.Cores), h.Limite, len(h.GPUs), a.Reconectar)
	for atraso := time.Second; ctx.Err() == nil; atraso = min(time.Minute, atraso*2) {
		aux, err := novoAuxiliar(a.Convite)
		if err != nil {
			return err
		}
		inicio := time.Now()
		fmt.Println("Conectando ao coordenador", aux.ip)
		err = aux.executar(ctx, h)
		if ctx.Err() != nil || errors.Is(err, errRemovido) {
			return nil
		}
		if !a.Reconectar || err == nil || strings.Contains(err.Error(), "convite inválido") || strings.Contains(err.Error(), "certificado divergente") {
			return err
		}
		if time.Since(inicio) > time.Minute {
			atraso = time.Second
		}
		fmt.Printf("Conexão interrompida. Próxima tentativa em %s. O PC voltará em espera.\n", atraso)
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(atraso):
		}
	}
	return nil
}
