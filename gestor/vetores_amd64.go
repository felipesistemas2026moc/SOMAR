package main

// No x86-64 o SSE2 faz parte da arquitetura básica. Cada passo lê 16
// palavras de 32 bits sem interpretar nem arredondar os valores.

//go:noescape
func separarSSE2(dst, src *byte, quantidade int)

//go:noescape
func juntarSSE2(dst, src *byte, quantidade int)

func planos(dst, src []byte, inverter bool) {
	if len(dst) < len(src) {
		panic("saída vetorial insuficiente")
	}
	n := len(src) &^ 63
	if n > 0 {
		if inverter {
			juntarSSE2(&dst[0], &src[0], n/4)
		} else {
			separarSSE2(&dst[0], &src[0], n/4)
		}
	}
	copy(dst[n:], src[n:])
}
