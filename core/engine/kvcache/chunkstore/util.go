package chunkstore

import "math"

func floatBits(v float64) uint64 { return math.Float64bits(v) }

func roundUp(n, a int) int { return (n + a - 1) / a * a }

func mathFloat32bits(f float32) uint32     { return math.Float32bits(f) }
func mathFloat32frombits(b uint32) float32 { return math.Float32frombits(b) }
