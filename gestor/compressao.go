package main

import (
	"bytes"
	"compress/flate"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"sync/atomic"
	"time"
)

// Cada leitura vira um bloco independente, sem aguardar o próximo comando RPC.
// Dois uint16 em ordem de rede indicam o tamanho original e o transportado.
// Comprimentos iguais indicam bytes literais. A ponte roda dentro do TLS.
const blocoRPC = 32 << 10

// Detecta uma posição com expoentes típicos de ativações FP32. A heurística
// afeta apenas a seleção do filtro reversível, nunca a precisão dos dados.
func pareceVetor(b []byte) bool {
	if len(b) < 1024 {
		return false
	}
	var votos [4]int
	for i, x := range b[128:384] {
		if e := x & 127; e >= 0x36 && e <= 0x42 {
			votos[i&3]++
		}
	}
	return max(votos[0], votos[1], votos[2], votos[3]) >= 50
}

// Estima se os bytes evitados pagam a codificação na velocidade informada.
// Sempre reamostra após alguns quadros. O receptor usa o mesmo protocolo.
func valeCompactar(salvos, mbps int, dt time.Duration) bool {
	return salvos > 4 && (mbps <= 0 || float64(salvos)*8000/float64(mbps) > float64(dt.Nanoseconds()))
}

func compactar(dst io.Writer, src io.Reader, total, economia *atomic.Int64, taxa ...int) error {
	mbps := 0
	if len(taxa) > 0 {
		mbps = taxa[0]
	}
	var pular [8]uint8
	bruto := make([]byte, blocoRPC)
	quadro := make([]byte, blocoRPC+4)
	vetor := make([]byte, blocoRPC)
	var buf bytes.Buffer
	var z *flate.Writer
	for {
		n, err := src.Read(bruto)
		if n > 0 {
			dados := bruto[:n]
			filtrar := pareceVetor(dados)
			flag := 0
			// Poupar CPU em mensagens curtas e pesos quantizados de alta entropia.
			classe := 0
			if filtrar {
				classe = 4
			}
			for _, t := range []int{1024, 4096, 8192} {
				if n >= t {
					classe++
				}
			}
			if pular[classe] > 0 {
				pular[classe]--
			} else if filtrar || n >= 256 && (n < 8192 || bytes.Count(dados[:2048], []byte{0}) >= 48) {
				var inicio int64
				if mbps > 0 {
					inicio = relogioNS()
				}
				entrada := dados
				if filtrar {
					planos(vetor, dados, false)
					entrada = vetor[:n]
				}
				buf.Reset()
				if z == nil {
					z, _ = flate.NewWriter(&buf, flate.BestSpeed)
				} else {
					z.Reset(&buf)
				}
				if _, e := z.Write(entrada); e != nil {
					return e
				}
				if e := z.Close(); e != nil {
					return e
				}
				if mbps > 0 && !valeCompactar(n-buf.Len(), mbps, time.Duration(relogioNS()-inicio)) {
					pular[classe] = 7
				}
				if buf.Len()+4 < n {
					dados = buf.Bytes()
					if filtrar {
						flag = blocoRPC
					}
				}
			}
			binary.BigEndian.PutUint16(quadro, uint16(n))
			binary.BigEndian.PutUint16(quadro[2:], uint16(len(dados)+flag))
			k := 4 + copy(quadro[4:], dados)
			m, e := dst.Write(quadro[:k])
			total.Add(int64(m))
			if e != nil {
				return e
			}
			if m != k {
				return io.ErrShortWrite
			}
			economia.Add(int64(n - k))
		}
		if err != nil {
			return err
		}
	}
}

var errQuadro = errors.New("bloco RPC comprimido inválido")

func expandir(dst io.Writer, src io.Reader, total, economia *atomic.Int64) error {
	quadro := make([]byte, blocoRPC)
	saida := make([]byte, blocoRPC+1)
	var buf bytes.Reader
	var z io.ReadCloser
	for {
		if _, err := io.ReadFull(src, quadro[:4]); err != nil {
			return err
		}
		n := int(binary.BigEndian.Uint16(quadro))
		k := int(binary.BigEndian.Uint16(quadro[2:]))
		// 32768 ainda é o comprimento literal máximo. Acima dele, o bit alto sinaliza o filtro.
		filtrado := k > blocoRPC
		if filtrado {
			k -= blocoRPC
		}
		if k == 0 || k > n || n > blocoRPC || filtrado && (k >= n || n < 1024) {
			return errQuadro
		}
		dados := quadro[:k]
		if _, err := io.ReadFull(src, dados); err != nil {
			return err
		}
		if k < n {
			buf.Reset(dados)
			if z == nil {
				z = flate.NewReader(&buf)
			} else if err := z.(flate.Resetter).Reset(&buf, nil); err != nil {
				return err
			}
			if _, err := io.ReadFull(z, saida[:n]); err != nil {
				return errQuadro
			}
			if m, e := io.ReadFull(z, saida[n:n+1]); m != 0 || e != io.EOF || z.Close() != nil || buf.Len() != 0 {
				return errQuadro
			}
			dados = saida[:n]
			if filtrado {
				planos(quadro, dados, true)
				dados = quadro[:n]
			}
		}
		total.Add(int64(k + 4))
		economia.Add(int64(n - k - 4))
		m, err := dst.Write(dados)
		if err != nil {
			return err
		}
		if m != n {
			return io.ErrShortWrite
		}
	}
}

func ponteCompacta(ctx context.Context, rpc, tunel net.Conn, total, economia *atomic.Int64, taxa ...int) {
	rpc.SetDeadline(time.Time{})
	tunel.SetDeadline(time.Time{})
	encerrar := func() { rpc.Close(); tunel.Close() }
	parar := context.AfterFunc(ctx, encerrar)
	defer parar()
	fim := make(chan struct{})
	go func() { defer close(fim); expandir(rpc, tunel, total, economia); encerrar() }()
	compactar(tunel, rpc, total, economia, taxa...)
	encerrar()
	<-fim
}
