package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
)

// As consultas ficam em memória. O painel jamais envia senha ao transporte.
func (c *controle) rodarFluxo(p pedido) error {
	if c.s != nil {
		return errors.New("descarregue o modelo do painel antes de usar o fluxo")
	}
	if p.Repetir < 1 || p.Repetir > 20 || len(p.Fluxo) == 0 || len(p.Fluxo) > 128<<10 || len(p.Perguntas) > 32 {
		return errors.New("revise o plano, as perguntas e as repetições do fluxo")
	}
	for _, q := range p.Perguntas {
		if len(q) > 4096 {
			return errors.New("pergunta muito longa para os estágios")
		}
	}
	if localHW.Modulo == "" {
		return errors.New("módulo de CPU indisponível")
	}
	dir, py := pasta, "python"
	if runtime.GOOS != "windows" {
		dir = filepath.Dir(pasta)
		py = "python3"
	}
	path, err := exec.LookPath(py)
	if err != nil {
		return errors.New("instale Python 3.11 ou posterior para usar o fluxo")
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	op := "--comparar"
	if len(p.Perguntas) > 0 {
		op = "--consultar"
	}
	in, err := json.Marshal(map[string]any{"plano": p.Fluxo, "perguntas": p.Perguntas})
	if err != nil {
		return err
	}
	c.view.Fluxo = nil
	c.view.Status = "Conferindo pesos e calibrando os estágios…"
	c.tarefa("fluxo", func(ctx context.Context) (string, error) {
		cmd := exec.CommandContext(ctx, path, "-B", filepath.Join(dir, "fluxo.py"), "--motor", pasta, "--modulo", localHW.Modulo, "--painel", op, "--repeticoes", strconv.Itoa(p.Repetir))
		cmd.Dir = pasta
		cmd.Env = append(os.Environ(), "TRIO_BIN="+exe, "PYTHONUTF8=1")
		cmd.Stdin = bytes.NewReader(in)
		cmd.Stderr = os.Stderr
		out, e := cmd.StdoutPipe()
		if e != nil {
			return "", e
		}
		if e = cmd.Start(); e != nil {
			return "", e
		}
		scanner := bufio.NewScanner(out)
		scanner.Buffer(make([]byte, 8192), 1<<20)
		var msg string
		for scanner.Scan() {
			var item struct{ Erro string }
			if json.Unmarshal(scanner.Bytes(), &item) != nil {
				msg = "resposta inválida do fluxo"
				continue
			}
			if item.Erro != "" {
				msg = item.Erro
				continue
			}
			c.mu.Lock()
			c.view.Fluxo = append(c.view.Fluxo, bytes.Clone(scanner.Bytes()))
			c.view.Status = "Executando o modelo por estágios…"
			c.mu.Unlock()
		}
		if scanner.Err() != nil {
			_ = cmd.Process.Kill()
			msg = "saída do fluxo interrompida"
		}
		e = cmd.Wait()
		if msg != "" {
			return "", errors.New(msg)
		}
		if e != nil {
			return "", errors.New("falha no fluxo. Confira o terminal, o modelo e cada acesso remoto")
		}
		return "Execução por estágios concluída.", nil
	})
	return nil
}
