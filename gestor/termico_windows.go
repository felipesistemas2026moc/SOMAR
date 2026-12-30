package main

import "os"

func sensorCPU(*os.Process) (string, func() float64, func(bool) error) { return "", nil, nil }
