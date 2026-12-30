package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"
)

// Only the digest is used as a filename. Neither prompts nor file paths are stored.
func chavePerfil(v ...any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return fmt.Sprintf("%x", sha256.Sum256(append([]byte("somar09-b13801:"+runtime.GOOS+":"), data...)))
}

type perfilLocal struct {
	Data          int64
	Vagas, Perdas int
	MSPorToken    float64
}

func nomePerfil(key string) string {
	if len(key) != 64 || os.Getenv("SOMAR_HISTORY") == "0" {
		return ""
	}
	dir := os.Getenv("SOMAR_HOME")
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		dir = filepath.Join(home, ".somar")
	}
	return filepath.Join(dir, "profiles", chavePerfil(key)+".json")
}
func lerPerfil(key string) (p perfilLocal) {
	f := nomePerfil(key)
	if f != "" {
		b, err := os.ReadFile(f)
		if err == nil && json.Unmarshal(b, &p) == nil && p.Data > time.Now().Add(-7*24*time.Hour).Unix() && p.Data <= time.Now().Unix() {
			return p
		}
	}
	return perfilLocal{}
}
func (p perfilLocal) salvar(key string) {
	f := nomePerfil(key)
	if f == "" || os.MkdirAll(filepath.Dir(f), 0700) != nil {
		return
	}
	p.Data = time.Now().Unix()
	tmp, err := os.CreateTemp(filepath.Dir(f), ".learn-*")
	if err != nil {
		return
	}
	defer os.Remove(tmp.Name())
	err = json.NewEncoder(tmp).Encode(p)
	if tmp.Close() == nil && err == nil {
		_ = os.Rename(tmp.Name(), f)
	}
}
func (p *perfilLocal) comparar(nota, base float64) {
	if nota <= 0 || base <= 0 {
		return
	}
	if nota < base*.8 {
		p.Perdas++
	} else {
		p.Perdas = 0
	}
}
func (a *agenteFila) capacidade() int {
	if a.perfil.Vagas > 0 {
		return min(a.perfil.Vagas, a.vagas)
	}
	return a.vagas
}
func (a *agenteFila) aprender(ms float64, r retorno) {
	p := &a.perfil
	p.Vagas = a.capacidade()
	if ms > 0 && r.Dados.Tokens > 0 {
		cost := ms / float64(r.Dados.Tokens)
		if p.MSPorToken <= 0 {
			p.MSPorToken = cost
		} else {
			p.MSPorToken = .75*p.MSPorToken + .25*cost
		}
		a.latenciaMS = p.MSPorToken
	}
	t := r.Termico
	if t.Sensor == "" || t.Limite <= 0 || t.Atual <= 0 {
		return
	}
	switch {
	case t.Pausas > a.pausas || t.Atual >= t.Limite-3:
		p.Vagas = max(1, p.Vagas-1)
		a.frias = 0
	case t.Atual <= t.Retomar:
		a.frias++
		if a.frias >= 3 {
			p.Vagas = min(a.vagas, p.Vagas+1)
			a.frias = 0
		}
	default:
		a.frias = 0
	}
	a.pausas = t.Pausas
}
