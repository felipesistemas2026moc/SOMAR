package main

import (
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Cada instância só pode suspender um filho que ela mesma criou.
// Vários motores podem ficar pausados ao mesmo tempo.
type leituraTermica struct {
	Sensor                       string
	Atual, Pico, Limite, Retomar float64
	Pausados, Pausas, Falhas     int
	Segundos                     float64
}

var termico struct {
	sync.Mutex
	leituraTermica
	inicio time.Time
}

func limitesTermicos(s string) (float64, float64) {
	if s == "0" {
		return 0, 0
	}
	a, b, ok := strings.Cut(s, ",")
	hi, e := strconv.Atoi(a)
	lo, f := strconv.Atoi(b)
	if ok && e == nil && f == nil && lo > 0 && lo < hi && hi <= 125 {
		return float64(hi), float64(lo)
	}
	return 82, 66
}

func (v leituraTermica) pausar(emPausa bool) bool {
	return v.Limite > 0 && (v.Atual >= v.Limite || emPausa && v.Atual > v.Retomar)
}

func temperatura() leituraTermica {
	termico.Lock()
	defer termico.Unlock()
	v := termico.leituraTermica
	if v.Pausados > 0 {
		v.Segundos += time.Since(termico.inicio).Seconds()
	}
	return v
}
func mudarPausa(delta int) {
	termico.Lock()
	defer termico.Unlock()
	if delta > 0 && termico.Pausados == 0 {
		termico.inicio = time.Now()
		termico.Pausas++
	}
	termico.Pausados += delta
	if termico.Pausados == 0 {
		termico.Segundos += time.Since(termico.inicio).Seconds()
	}
}
func vigiar(cmd *exec.Cmd, fim <-chan struct{}) {
	lim := os.Getenv("SOMAR_TERMICO")
	if lim == "" {
		lim = os.Getenv("TRIO_TERMICO")
	}
	hi, lo := limitesTermicos(lim)
	if hi == 0 {
		return
	}
	sensor, ler, sinal := sensorCPU(cmd.Process)
	if ler == nil {
		return
	}
	go func() {
		tick := time.NewTicker(250 * time.Millisecond)
		defer tick.Stop()
		parado := false
		defer func() {
			if parado {
				mudarPausa(-1)
			}
		}()
		var desde time.Time
		for {
			t := ler()
			termico.Lock()
			termico.Sensor, termico.Limite, termico.Retomar = sensor, hi, lo
			termico.Atual = t
			termico.Pico = max(t, termico.Pico)
			if t <= 0 {
				termico.Falhas++
			}
			v := termico.leituraTermica
			termico.Unlock()
			// Não deixar um motor suspenso indefinidamente nem continuar às cegas.
			if parado && (t <= 0 || time.Since(desde) > 90*time.Second) {
				_ = cmd.Process.Kill()
				return
			}
			if pausa := v.pausar(parado); pausa != parado {
				if err := sinal(pausa); err != nil {
					if parado {
						_ = cmd.Process.Kill()
					}
					return
				}
				parado = pausa
				if pausa {
					desde = time.Now()
					mudarPausa(1)
				} else {
					mudarPausa(-1)
				}
			}
			select {
			case <-fim:
				return
			case <-tick.C:
			}
		}
	}()
}
