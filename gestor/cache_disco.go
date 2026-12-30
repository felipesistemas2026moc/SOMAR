package main

import (
	"errors"
	"os"
	"path/filepath"
)

// Apenas o operador do auxiliar pode optar por reter o cache nativo.
// Não aceitar nomes de arquivos ou diretórios vindos do coordenador.
func abrirCacheFixo(base string) (string, func(), error) {
	if !filepath.IsAbs(base) {
		return "", nil, errors.New("diretório de cache inválido")
	}
	if err := os.MkdirAll(base, 0700); err != nil {
		return "", nil, err
	}
	dir := base
	for _, n := range []string{"TrioIA", "b13801", "rpc"} {
		dir = filepath.Join(dir, n)
		if err := os.Mkdir(dir, 0700); err != nil && !os.IsExist(err) {
			return "", nil, err
		}
		st, err := os.Lstat(dir)
		if err != nil || !st.IsDir() || st.Mode()&os.ModeSymlink != 0 {
			return "", nil, errors.New("pasta de cache insegura ou inacessível")
		}
	}
	dir = filepath.Dir(dir)
	f, err := arquivoParcial(filepath.Join(dir, ".em-uso"), os.O_RDWR|os.O_CREATE)
	if err != nil {
		return "", nil, errors.New("cache do auxiliar indisponível ou em uso")
	}
	return dir, func() { f.Close() }, nil
}
