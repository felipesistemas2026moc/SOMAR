package main

import (
	"archive/zip"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
	"unsafe"
)

const plugin = "trio-vk.dll"

var kernel = syscall.NewLazyDLL("kernel32.dll")
var job uintptr

func chamar(fn string, a ...uintptr) (uintptr, error) {
	r, _, e := kernel.NewProc(fn).Call(a...)
	if r == 0 {
		return 0, e
	}
	return r, nil
}

// Cronômetro de intervalos curtos. Em alguns Windows a resolução do relógio
// usado por time.Now é maior que o custo de um bloco RPC.
var contador = kernel.NewProc("QueryPerformanceCounter")
var frequencia = func() int64 {
	var f int64
	kernel.NewProc("QueryPerformanceFrequency").Call(uintptr(unsafe.Pointer(&f)))
	return f
}()

func relogioNS() int64 {
	var ticks int64
	ok, _, _ := contador.Call(uintptr(unsafe.Pointer(&ticks)))
	if frequencia <= 0 || ok == 0 {
		return time.Now().UnixNano()
	}
	return ticks/frequencia*1e9 + ticks%frequencia*1e9/frequencia
}

func memoria() int {
	m := [8]uint64{64}
	chamar("GlobalMemoryStatusEx", uintptr(unsafe.Pointer(&m[0])))
	return int(m[2] >> 20)
}

// IsProcessorFeaturePresent informa as instruções liberadas pelo Windows.
// O carregador nativo ainda escolhe o módulo compatível do motor.
func vetores() string {
	fn := kernel.NewProc("IsProcessorFeaturePresent")
	for _, f := range []struct {
		id   uintptr
		nome string
	}{{41, "AVX-512F"}, {40, "AVX2"}, {39, "AVX"}} {
		if ok, _, _ := fn.Call(f.id); ok != 0 {
			return f.nome
		}
	}
	return ""
}
func topologia() (string, [][]int) {
	nome := "CPU Windows"
	var reg syscall.Handle
	chave, _ := syscall.UTF16PtrFromString("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0")
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, chave, 0, syscall.KEY_QUERY_VALUE, &reg) == nil {
		var text [256]uint16
		size := uint32(512)
		v, _ := syscall.UTF16PtrFromString("ProcessorNameString")
		if syscall.RegQueryValueEx(reg, v, nil, nil, (*byte)(unsafe.Pointer(&text[0])), &size) == nil {
			nome = syscall.UTF16ToString(text[:])
		}
		syscall.RegCloseKey(reg)
	}
	type registro struct {
		mask uint64
		tipo uint32
		pad  [20]byte
	}
	var n uint32
	fn := kernel.NewProc("GetLogicalProcessorInformation")
	fn.Call(0, uintptr(unsafe.Pointer(&n)))
	if n == 0 {
		return nome, nil
	}
	all := make([]registro, n/32)
	var proc, sys uintptr
	h, _ := syscall.GetCurrentProcess()
	if _, e := chamar("GetProcessAffinityMask", uintptr(h), uintptr(unsafe.Pointer(&proc)), uintptr(unsafe.Pointer(&sys))); e != nil {
		return nome, nil
	}
	var groups [][]int
	if ok, _, _ := fn.Call(uintptr(unsafe.Pointer(&all[0])), uintptr(unsafe.Pointer(&n))); ok != 0 {
		for _, r := range all {
			if r.tipo != 0 {
				continue
			}
			var g []int
			for i := 0; i < 64; i++ {
				if r.mask&uint64(proc)&(1<<i) != 0 {
					g = append(g, i)
				}
			}
			if len(g) > 0 {
				groups = append(groups, g)
			}
		}
	}
	return nome, groups
}
func extrair(exe, dir string) error {
	z, e := zip.OpenReader(exe)
	if e != nil {
		return e
	}
	defer z.Close()
	for _, f := range z.File {
		if filepath.Base(f.Name) != f.Name || f.Name == ".." || f.Name == "." || !f.Mode().IsRegular() {
			return errors.New("pacote inválido")
		}
		src, e := f.Open()
		if e != nil {
			return e
		}
		dst, e := os.OpenFile(filepath.Join(dir, f.Name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if e != nil {
			src.Close()
			return e
		}
		_, err := io.Copy(dst, src)
		src.Close()
		ec := dst.Close()
		if err != nil {
			return err
		}
		if ec != nil {
			return ec
		}
	}
	return nil
}
func preparar() (func(), error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	pasta, err = os.MkdirTemp("", "TrioIA-")
	if err != nil {
		return nil, err
	}
	apagar := func() {
		if job != 0 {
			syscall.CloseHandle(syscall.Handle(job))
		}
		for i := 0; i < 5; i++ {
			if os.RemoveAll(pasta) == nil {
				return
			}
			time.Sleep(120 * time.Millisecond)
		}
	}
	if err = extrair(exe, pasta); err != nil {
		apagar()
		return nil, err
	}
	job, err = chamar("CreateJobObjectW", 0, 0)
	if err == nil {
		var info [144]byte
		*(*uint32)(unsafe.Pointer(&info[16])) = 0x2000
		_, err = chamar("SetInformationJobObject", job, 9, uintptr(unsafe.Pointer(&info[0])), 144)
	}
	if err != nil {
		apagar()
		return nil, err
	}
	return apagar, nil
}
func abrir(url string) {
	cmd := exec.Command(filepath.Join(os.Getenv("SystemRoot"), "System32", "rundll32.exe"), "url.dll,FileProtocolHandler", url)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	if cmd.Start() == nil {
		go cmd.Wait()
	}
}
func comando(ctx context.Context, bin string, args []string, ids []int) *exec.Cmd {
	cmd := exec.CommandContext(ctx, filepath.Join(pasta, bin+".exe"), args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return cmd
}
func vincular(cmd *exec.Cmd, ids []int) error {
	h, e := syscall.OpenProcess(0x0100|0x0200|0x0400|0x0001, false, uint32(cmd.Process.Pid))
	if e != nil {
		return e
	}
	defer syscall.CloseHandle(h)
	if _, e = chamar("AssignProcessToJobObject", job, uintptr(h)); e != nil {
		return e
	}
	if len(ids) > 0 {
		var mask, got, system uintptr
		for _, id := range ids {
			mask |= 1 << id
		}
		if _, e = chamar("SetProcessAffinityMask", uintptr(h), mask); e != nil {
			return e
		}
		if _, e = chamar("GetProcessAffinityMask", uintptr(h), uintptr(unsafe.Pointer(&got)), uintptr(unsafe.Pointer(&system))); e != nil || got != mask {
			return errors.New("afinidade do processo não confirmada")
		}
	}
	return nil
}
func arquivoParcial(name string, flags int) (*os.File, error) {
	if i, e := os.Lstat(name); e == nil && (!i.Mode().IsRegular() || i.Mode()&os.ModeSymlink != 0) {
		return nil, errors.New("arquivo parcial inválido")
	}
	f, e := os.OpenFile(name, flags, 0600)
	if e != nil {
		return nil, e
	}
	var ov syscall.Overlapped
	if _, e = chamar("LockFileEx", f.Fd(), 3, 0, 0xffffffff, 0xffffffff, uintptr(unsafe.Pointer(&ov))); e != nil {
		f.Close()
		return nil, e
	}
	return f, nil
}
func espaco(dir string) int64 {
	v, e := syscall.UTF16PtrFromString(dir)
	if e != nil {
		return -1
	}
	var livre int64
	if _, e = chamar("GetDiskFreeSpaceExW", uintptr(unsafe.Pointer(v)), uintptr(unsafe.Pointer(&livre)), 0, 0); e != nil {
		return -1
	}
	return livre
}

func tempos() (uint64, uint64) {
	var idle, k, u uint64
	chamar("GetSystemTimes", uintptr(unsafe.Pointer(&idle)), uintptr(unsafe.Pointer(&k)), uintptr(unsafe.Pointer(&u)))
	return idle, k + u
}
