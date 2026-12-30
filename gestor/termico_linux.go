package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

func sensorCPU(p *os.Process) (string, func() float64, func(bool) error) {
	geradores, _ := filepath.Glob("/sys/class/hwmon/hwmon*")
	ler := func(path string) string { data, _ := os.ReadFile(path); return strings.TrimSpace(string(data)) }
	var alvos []string
	var nome string
	for _, dir := range geradores {
		driver := ler(filepath.Join(dir, "name"))
		if driver != "k10temp" && driver != "coretemp" {
			continue
		}
		labels, _ := filepath.Glob(filepath.Join(dir, "temp*_label"))
		for _, path := range labels {
			label := ler(path)
			if driver == "k10temp" && label == "Tctl" || driver == "coretemp" && strings.HasPrefix(label, "Package id ") {
				nome = driver + " " + label
				alvos = append(alvos, strings.TrimSuffix(path, "label")+"input")
			}
		}
	}
	if len(alvos) == 0 {
		return "", nil, nil
	}
	return nome, func() float64 {
			pico := 0
			for _, path := range alvos {
				t, e := strconv.Atoi(ler(path))
				if e != nil || t <= 0 || t > 150000 {
					return 0
				}
				pico = max(pico, t)
			}
			return float64(pico) / 1000
		}, func(pausa bool) error {
			if pausa {
				return p.Signal(syscall.SIGSTOP)
			}
			return p.Signal(syscall.SIGCONT)
		}
}
