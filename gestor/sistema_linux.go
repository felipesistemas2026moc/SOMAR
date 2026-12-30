package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const plugin = "trio-vk.so"

var marcoSonda = time.Now()

func relogioNS() int64 { return time.Since(marcoSonda).Nanoseconds() }
func memoria() int {
	mem, _ := os.ReadFile("/proc/meminfo")
	for _, l := range strings.Split(string(mem), "\n") {
		if strings.HasPrefix(l, "MemAvailable:") {
			var kb int
			fmt.Sscanf(l, "MemAvailable: %d kB", &kb)
			return kb / 1024
		}
	}
	return 0
}
func vetores() string {
	b, _ := os.ReadFile("/proc/cpuinfo")
	for _, line := range strings.Split(string(b), "\n") {
		k, v, _ := strings.Cut(line, ":")
		if strings.TrimSpace(k) != "flags" {
			continue
		}
		v = " " + strings.Join(strings.Fields(v), " ") + " "
		for _, f := range []string{"avx512f", "avx2", "avx"} {
			if strings.Contains(v, " "+f+" ") {
				return strings.Replace(strings.ToUpper(f), "AVX512", "AVX-512", 1)
			}
		}
		break
	}
	return ""
}
func topologia() (string, [][]int) {
	nome := "CPU Linux"
	cpu, _ := os.ReadFile("/proc/cpuinfo")
	for _, l := range strings.Split(string(cpu), "\n") {
		if strings.HasPrefix(l, "model name") {
			_, v, _ := strings.Cut(l, ":")
			nome = strings.TrimSpace(v)
			break
		}
	}
	var grupos [][]int
	indice := map[string]int{}
	var mask [8192]byte
	_, _, err := syscall.RawSyscall(syscall.SYS_SCHED_GETAFFINITY, 0, uintptr(len(mask)), uintptr(unsafe.Pointer(&mask[0])))
	if err != 0 {
		return nome, nil
	}
	for n, b := range mask {
		for bit := 0; bit < 8; bit++ {
			if b&(1<<bit) == 0 {
				continue
			}
			i := 8*n + bit
			id, _ := os.ReadFile(fmt.Sprintf("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i))
			key := strings.TrimSpace(string(id))
			if key == "" {
				key = strconv.Itoa(i)
			}
			k, ok := indice[key]
			if !ok {
				k = len(grupos)
				indice[key] = k
				grupos = append(grupos, nil)
			}
			grupos[k] = append(grupos[k], i)
		}
	}
	return nome, grupos
}
func preparar() (func(), error) {
	f, e := os.Executable()
	if e != nil {
		return nil, e
	}
	pasta = filepath.Join(filepath.Dir(f), "motor")
	return func() {}, nil
}
func abrir(url string) {
	if os.Getenv("DISPLAY") != "" || os.Getenv("WAYLAND_DISPLAY") != "" {
		cmd := exec.Command("xdg-open", url)
		if cmd.Start() == nil {
			go cmd.Wait()
		}
	}
}
func comando(ctx context.Context, bin string, args []string, ids []int) *exec.Cmd {
	var cmd *exec.Cmd
	path := filepath.Join(pasta, bin)
	if len(ids) == 0 {
		cmd = exec.CommandContext(ctx, path, args...)
	} else {
		ls := []string{}
		for _, id := range ids {
			ls = append(ls, strconv.Itoa(id))
		}
		cmd = exec.CommandContext(ctx, "taskset", append([]string{"-c", strings.Join(ls, ","), path}, args...)...)
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	return cmd
}
func vincular(cmd *exec.Cmd, ids []int) error { return nil }
func arquivoParcial(nome string, flags int) (*os.File, error) {
	f, err := os.OpenFile(nome, flags|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0600)
	if err == nil {
		if e := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); e != nil {
			f.Close()
			return nil, e
		}
	}
	return f, err
}
func espaco(dir string) int64 {
	var d syscall.Statfs_t
	if syscall.Statfs(dir, &d) != nil {
		return -1
	}
	return int64(d.Bavail) * d.Bsize
}

func tempos() (uint64, uint64) {
	b, _ := os.ReadFile("/proc/stat")
	var u, n, s, i, w, h, q, t uint64
	fmt.Sscanf(string(b), "cpu %d %d %d %d %d %d %d %d", &u, &n, &s, &i, &w, &h, &q, &t)
	return i + w, u + n + s + i + w + h + q + t
}
