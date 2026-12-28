package math

import (
	"fmt"
	"math"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// The table / selection ops of backend.tableOps on the CPU platform (twins of platform/rocm/shaders/tables.hip; float64 angles like
// the ROCm and CUDA kernels). Each op is a plain function on slices, registered as a kernel with the GPU argument order (buffers,
// then scalars) and exposed as a MathEngine method.

func init() {
	regKernel(backend.KERNEL_FIRST_IN_SET, func(a *kargs) error {
		topI, set, out := a.i32(0), a.i32(1), a.i32(2)
		k, w, rows := a.n(3), a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		return firstInSet(topI, set, out, rows, k, w)
	})
	regKernel(backend.KERNEL_SINCOS_TABLE, func(a *kargs) error {
		out, pos, freqs := a.f32(0), a.f32(1), a.f32(2)
		rows, half, layout := a.n(3), a.n(4), a.n(5)
		base, denom := a.fl(6), a.fl(7)
		if a.err != nil {
			return a.err
		}
		return sinCosTable(out, pos, freqs, rows, half, intconv.To[backend.SinCosLayout](layout), base, denom)
	})
	regKernel(backend.KERNEL_HANN_WINDOW, func(a *kargs) error {
		out := a.f32(0)
		n, denom := a.n(1), a.fl(2)
		if a.err != nil {
			return a.err
		}
		return hannWindow(out, n, denom)
	})
	regKernel(backend.KERNEL_DFT_BASIS, func(a *kargs) error {
		win, cosB, sinB := a.f32(0), a.f32(1), a.f32(2)
		bins, frame, fft := a.n(3), a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		return dftBasis(win, cosB, sinB, bins, frame, fft)
	})
	regKernel(backend.KERNEL_MEL_FILTER_BANK, func(a *kargs) error {
		out := a.f32(0)
		bins, mels := a.n(1), a.n(2)
		lo, hi := a.fl(3), a.fl(4)
		sr := a.n(5)
		if a.err != nil {
			return a.err
		}
		return melFilterBank(out, bins, mels, lo, hi, sr)
	})
}

func firstInSet(topI, set, out []int32, rows, k, width int) error {
	if rows <= 0 {
		return nil
	}
	if len(topI) < rows*k || len(set) < rows*width || len(out) < rows {
		return fmt.Errorf("FirstInSet: buffers too small for %d rows x %d candidates x %d set", rows, k, width)
	}
	for r := 0; r < rows; r++ {
		s := set[r*width : (r+1)*width]
		res := int32(-1)
		for j := 0; j < k; j++ {
			t := topI[r*k+j]
			if t < 0 {
				continue
			}
			if i := sort.Search(len(s), func(i int) bool { return s[i] >= t }); i < len(s) && s[i] == t {
				res = t
				break
			}
		}
		out[r] = res
	}
	return nil
}

func sinCosTable(out, pos, freqs []float32, rows, half int, layout backend.SinCosLayout, base, denom float32) error {
	if rows <= 0 || half <= 0 {
		return nil
	}
	if len(out) < rows*2*half || len(pos) < rows || (base <= 0 && len(freqs) < half) {
		return fmt.Errorf("SinCosTable: buffers too small for %d rows x %d", rows, 2*half)
	}
	lnBase := math.Log(float64(base))
	for r := 0; r < rows; r++ {
		o := out[r*2*half : (r+1)*2*half]
		for i := 0; i < half; i++ {
			var f float64
			if base > 0 {
				f = math.Exp(-lnBase * float64(i) / float64(denom))
			} else {
				f = float64(freqs[i])
			}
			ang := float64(pos[r]) * f
			s, c := float32(math.Sin(ang)), float32(math.Cos(ang))
			switch layout {
			case backend.SINCOS_COS_SIN:
				o[i], o[half+i] = c, s
			case backend.SINCOS_SIN_COS:
				o[i], o[half+i] = s, c
			default:
				o[2*i], o[2*i+1] = s, c
			}
		}
	}
	return nil
}

func hannWindow(out []float32, n int, denom float32) error {
	if n <= 0 {
		return nil
	}
	if len(out) < n {
		return fmt.Errorf("HannWindow: buffer too small for %d", n)
	}
	for i := 0; i < n; i++ {
		out[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(denom)))
	}
	return nil
}

func dftBasis(win, cosB, sinB []float32, bins, frame, fft int) error {
	if bins <= 0 || frame <= 0 {
		return nil
	}
	if len(win) < frame || len(cosB) < bins*frame || len(sinB) < bins*frame || fft <= 0 {
		return fmt.Errorf("DftBasis: buffers too small for %d x %d (fft %d)", bins, frame, fft)
	}
	parallelMACs(bins, frame*2, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			for n := 0; n < frame; n++ {
				w := float64(win[n])
				ang := 2 * math.Pi * float64((k*n)%fft) / float64(fft)
				cosB[k*frame+n] = float32(w * math.Cos(ang))
				sinB[k*frame+n] = float32(w * math.Sin(ang))
			}
		}
	})
	return nil
}

func melFilterBank(out []float32, bins, mels int, fLo, fHi float32, sr int) error {
	if bins <= 1 || mels <= 0 {
		return nil
	}
	if len(out) < bins*mels {
		return fmt.Errorf("MelFilterBank: buffer too small for %d x %d", mels, bins)
	}
	hz := func(m float64) float64 { return 700.0 * (math.Pow(10.0, m/2595.0) - 1.0) }
	mel := func(f float64) float64 { return 2595.0 * math.Log10(1.0+f/700.0) }
	melMin, melMax := mel(float64(fLo)), mel(float64(fHi))
	edges := make([]float64, mels+2)
	for i := range edges {
		edges[i] = hz(melMin + (melMax-melMin)*float64(i)/float64(mels+1))
	}
	for m := 0; m < mels; m++ {
		for b := 0; b < bins; b++ {
			fft := float64(sr/2) * float64(b) / float64(bins-1)
			down := -(edges[m] - fft) / (edges[m+1] - edges[m])
			up := (edges[m+2] - fft) / (edges[m+2] - edges[m+1])
			out[m*bins+b] = float32(math.Max(0, math.Min(down, up)))
		}
	}
	return nil
}

func (e *MathEngine) FirstInSet(ctx backend.DriverContext, topI, set, out backend.DevicePtr, rows, k, width int) error {
	return firstInSet(toInt32Slice(topI), toInt32Slice(set), toInt32Slice(out), rows, k, width)
}

func (e *MathEngine) SinCosTable(ctx backend.DriverContext, out, pos, freqs backend.DevicePtr, rows, half int, layout backend.SinCosLayout, base, denom float32) error {
	return sinCosTable(toFloat32Slice(out), toFloat32Slice(pos), toFloat32Slice(freqs), rows, half, layout, base, denom)
}

func (e *MathEngine) HannWindow(ctx backend.DriverContext, out backend.DevicePtr, n int, denom float32) error {
	return hannWindow(toFloat32Slice(out), n, denom)
}

func (e *MathEngine) DftBasis(ctx backend.DriverContext, win, cosB, sinB backend.DevicePtr, bins, frameLen, fft int) error {
	return dftBasis(toFloat32Slice(win), toFloat32Slice(cosB), toFloat32Slice(sinB), bins, frameLen, fft)
}

func (e *MathEngine) MelFilterBank(ctx backend.DriverContext, out backend.DevicePtr, bins, mels int, fmin, fmax float32, sampleRate int) error {
	return melFilterBank(toFloat32Slice(out), bins, mels, fmin, fmax, sampleRate)
}
