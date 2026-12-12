//go:build metal || darwin

package metal

import "sync"

// GPUTiming is one committed command buffer's GPU-side execution window, read
// from MTLCommandBuffer.GPUStartTime / .GPUEndTime (seconds, mach-absolute
// referenced â€” only differences are meaningful).
type GPUTiming struct {
	Label   string
	Start   float64
	End     float64
	GPUSecs float64
}

// gpuProfileState is the per-stream profiling buffer. Guarded by MetalStream.mu.
type gpuProfileState struct {
	enabled   bool
	nextLabel string
	timings   []GPUTiming
}

// profileMu guards nothing extra â€” MetalStream.mu already serializes dispatch on
// a stream â€” but keeps DrainGPUTimings safe to call from another goroutine.
var profileDrainMu sync.Mutex

// SetGPUProfiling flushes any in-flight encoder/command buffer and toggles per-command-buffer GPU timing for s, clearing accumulated timings when turned off.
func (s *MetalStream) SetGPUProfiling(on bool) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeEncoder != 0 {
		MsgSendNoArgs(s.activeEncoder, selEndEncoding)
		s.activeEncoder = 0
	}
	if s.activeCmdBuf != 0 {
		MsgSendNoArgs(s.activeCmdBuf, selCommit)
		s.lastCmdBuf = s.activeCmdBuf
		s.activeCmdBuf = 0
	}
	s.profile.enabled = on
	s.profile.nextLabel = ""
	if !on {
		s.profile.timings = nil
	}
}

// GPUProfilingEnabled reports whether GPU timing is currently enabled on s.
func (s *MetalStream) GPUProfilingEnabled() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.profile.enabled
}

// SetProfileLabel sets the label to attach to the next command buffer's recorded GPUTiming.
func (s *MetalStream) SetProfileLabel(label string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.profile.nextLabel = label
}

// DrainGPUTimings returns and clears s's accumulated GPUTiming records.
func (s *MetalStream) DrainGPUTimings() []GPUTiming {
	if s == nil {
		return nil
	}
	profileDrainMu.Lock()
	defer profileDrainMu.Unlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.profile.timings
	s.profile.timings = nil
	return out
}

// recordCmdBufTiming reads cmdBuf's GPUStartTime/GPUEndTime and appends a GPUTiming for it, tagged with the pending profile label.
func (s *MetalStream) recordCmdBufTiming(cmdBuf uintptr) {
	if cmdBuf == 0 || selGPUStartTime == 0 || selGPUEndTime == 0 {
		return
	}
	start := msgSendFloatRet(cmdBuf, selGPUStartTime)
	end := msgSendFloatRet(cmdBuf, selGPUEndTime)
	s.profile.timings = append(s.profile.timings, GPUTiming{
		Label:   s.profile.nextLabel,
		Start:   start,
		End:     end,
		GPUSecs: end - start,
	})
	s.profile.nextLabel = ""
}
