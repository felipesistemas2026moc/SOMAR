package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type modelo struct {
	Nome, Revisao string
	Tamanho       int64
	Hash          string
}

var catalogo = []modelo{
	{"0.5", "9217f5db79a29953eb74d5343926648285ec7e67", 491400032, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"},
	{"1.5", "91cad51170dc346986eccefdc2dd33a9da36ead9", 1117320736, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"},
	{"7", "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031", 4683074240, "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"},
	{"14", "05244aa5d871c661c80082a15d3bce44714d068d", 8988110976, "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008"},
	{"32", "2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6", 19851336576, "2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e"},
	{"32-IQ2", "2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6", 9028250496, "48f89b4e11bb844ac98062d32bbde6dec6cc4b7aca06afdcf22b807c6c0de4dd"},
	{"MoE-Q4", "e4d4bafdfb96a411a163846265362aceb0b9c63a", 18556685824, "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5"},
	{"MoE-IQ2", "46f17e079cba70b04390bef39b57d2783e9fd015", 8146266784, "b78f1e4bf6ce761ec692c263f1d978851e5c7588794d3d2724f8c74704432109"},
}

func (m modelo) origem() (string, string) {
	if strings.HasPrefix(m.Nome, "MoE-") {
		arquivo, repo := "Qwen3-30B-A3B-Q4_K_M.gguf", "Qwen/Qwen3-30B-A3B-GGUF"
		if m.Nome == "MoE-IQ2" {
			arquivo, repo = "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf", "bartowski/Qwen_Qwen3-30B-A3B-GGUF"
		}
		return arquivo, "https://huggingface.co/" + repo + "/resolve/" + m.Revisao + "/" + arquivo + "?download=true"
	}
	base := "Qwen2.5-" + strings.TrimSuffix(m.Nome, "-IQ2") + "B-Instruct"
	arquivo, autor := base+"-Q4_K_M.gguf", "bartowski"
	if m.Nome == "32-IQ2" {
		arquivo = base + "-IQ2_XXS.gguf"
	}
	if m.Nome == "0.5" || m.Nome == "1.5" {
		arquivo, autor = strings.ToLower(arquivo), "Qwen"
	}
	return arquivo, "https://huggingface.co/" + autor + "/" + base + "-GGUF/resolve/" + m.Revisao + "/" + arquivo + "?download=true"
}
func (m modelo) baixar(ctx context.Context, dir string, relato func(string)) (string, error) {
	home, e := os.UserHomeDir()
	if e != nil {
		return "", e
	}
	if dir == "" {
		dir = filepath.Join(home, "TrioIA", "Modelos")
	}
	if !filepath.IsAbs(dir) {
		return "", errors.New("use o caminho completo da pasta de modelos")
	}
	if e = os.MkdirAll(dir, 0700); e != nil {
		return "", e
	}
	nome, url := m.origem()
	path := filepath.Join(dir, nome)
	temp := path + "." + m.Hash[:12] + ".parcial"
	existente := false
	if st, err := os.Lstat(path); err == nil {
		if !st.Mode().IsRegular() || st.Size() != m.Tamanho {
			return "", errors.New("já existe um arquivo diferente no destino")
		}
		existente = true
		temp = path
	} else if !os.IsNotExist(err) {
		return "", err
	}
	flags := os.O_CREATE | os.O_RDWR
	if existente {
		flags = os.O_RDONLY
	}
	f, e := arquivoParcial(temp, flags)
	if e != nil {
		return "", e
	}
	defer f.Close()
	st, e := f.Stat()
	if e != nil || !st.Mode().IsRegular() || st.Size() > m.Tamanho {
		return "", errors.New("destino parcial inválido")
	}
	pos := st.Size()
	if livre := espaco(dir); !existente && livre >= 0 && livre < m.Tamanho-pos+128*1024*1024 {
		return "", errors.New("espaço insuficiente em " + dir + ". Escolha outro disco")
	}
	if _, e = f.Seek(pos, 0); e != nil {
		return "", e
	}
	cli := http.Client{Timeout: 4 * time.Minute, CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if r.URL.Scheme != "https" || len(via) > 6 {
			return errors.New("redirecionamento recusado")
		}
		return nil
	}}
	for pos < m.Tamanho {
		ate := min(pos+32*1024*1024-1, m.Tamanho-1)
		req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
		if err != nil {
			return "", err
		}
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", pos, ate))
		r, err := cli.Do(req)
		if err != nil {
			return "", errors.New("o download foi interrompido. Confira a internet e clique novamente para retomar")
		}
		esperado := fmt.Sprintf("bytes %d-%d/%d", pos, ate, m.Tamanho)
		if r.StatusCode != 206 || r.Header.Get("Content-Range") != esperado {
			r.Body.Close()
			return "", fmt.Errorf("a origem não confirmou o intervalo de bytes. HTTP %d", r.StatusCode)
		}
		n, err := io.CopyN(f, r.Body, ate-pos+1)
		r.Body.Close()
		if err != nil {
			return "", errors.New("transferência interrompida. Tente retomar o download")
		}
		pos += n
		relato(fmt.Sprintf("Baixando %.1f%% · %.2f de %.2f GB", float64(pos)*100/float64(m.Tamanho), float64(pos)/1e9, float64(m.Tamanho)/1e9))
	}
	relato("Verificando SHA-256…")
	if _, e = f.Seek(0, 0); e != nil {
		return "", e
	}
	h := sha256.New()
	for {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		_, err := io.CopyN(h, f, 8<<20)
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
	}
	if fmt.Sprintf("%x", h.Sum(nil)) != m.Hash {
		return "", errors.New("SHA-256 divergente. Confira o arquivo " + temp)
	}
	if !existente {
		if e = f.Sync(); e != nil {
			return "", e
		}
		if e = os.Link(temp, path); e != nil {
			return "", e
		}
		if e = f.Close(); e != nil {
			return "", e
		}
		if e = os.Remove(temp); e != nil {
			return "", fmt.Errorf("modelo gravado. Confira o link parcial em %s. %w", temp, e)
		}
	}
	return path, nil
}
