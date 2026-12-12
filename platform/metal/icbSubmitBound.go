//go:build metal || darwin

package metal

import (
	"sync"
	"time"
)

// Metal's GPU watchdog bounds how long ONE command buffer may run, not how long
// a program's replay may take, and executeICBRanges used to replay a whole
// compiled program -- every layer of it -- inside a single command buffer. A
// program whose individual dispatches are each comfortable therefore still dies
// as a unit once their sum crosses that bound:
//
//	prefill sync @1536: Metal command buffer #3 failed with status=5
//	Caused GPU Hang Error (kIOGPUCommandBufferCallbackErrorHang)
//	[encoder "gpuer-icb[0:2315]": faulted]
//
// Measured on Inkling 2 Mini, whose prefill tile is 2315 commands (24 layers
// over a looped core, 48 layer visits): a 2048-row tile faulted at position 0,
// 1024 rows likewise, 512 rows cleared a 2000-token prompt but faulted at
// position 1536 of a 6000-token one, 256 rows faulted at position 5632, and 128
// rows cleared ~6000 tokens with little room to spare. Two terms show in that
// -- a per-row constant (the visits' projection and expert work, which is what
// kills 1024 rows at position 0) and a term growing with position (attention
// walking the whole key range). Both were since confirmed per dispatch:
// moe_down_q4_1_kernel runs 13 ms at 128 rows and 96 ms at 1088, flat in
// position, while the relative-bias attention partial runs 1.8 ms at 128 rows at
// position 0 and 36 ms at position 1536 (the table in core/engine/compile's
// relBiasGrid).
//
// So neither a narrower prefill tile nor a fixed command count per submission is
// a fix. Both are constants and the positional term is not bounded: whatever
// constant is picked, a longer prompt faults again and the user sees the same
// opaque hang. What CAN be bounded is the duration already observed, so the
// bound adapts -- a submission is cut shorter while submissions run long and
// grows back while they run quick. The feedback arrives wherever the host waits
// for the GPU, and the prefill loop waits after every tile, which is the cadence
// the cost actually moves on.
//
// What makes a fixed starting point safe is the order the costs arrive in: the
// one replay that runs before any observation exists is a prompt's FIRST prefill
// tile, which is the cheapest one it will do -- position 0, the shortest key
// range. Every costlier tile is preceded by a sync that has already resized the
// bound from the tile before it.
//
// The floor is one command, and Inkling 2 Mini reaches it: at a 1088-row prefill
// tile, command 499 -- moe_down_q4_1_kernel, the DECODE-form expert projection,
// which is what Metal emits because driverCaps.go reports no grouped-GEMM MoE
// family -- faulted alone in its own command buffer. Nothing here can split one
// command; that one needs a kernel that tiles its own rows, or a caller that
// hands it fewer (modelrunner caps that architecture's prefill tile, as a guard).
//
// That dispatch has since been given a prefill form -- a grouped GEMM over each
// expert's pair list, quantization_moe_grouped.metal, 4.4x faster at that width --
// and the fault went with it: 512- and 1088-row tiles both prefill clean now.
//
// What it was NOT is disk. The expert store is resident unified memory the GPU
// reads in place (measured: 0 block input operations over a whole run, 16.6 GB
// resident, 0 layers in VRAM), so nothing was being re-read from a file. The
// decode-form dispatch measured only 96 ms at 1088 rows in isolation, which looks
// far too quick to trip a watchdog -- but that figure is a LOWER bound on the real
// one: the isolated fixture's experts are ~318 MB and freshly written, where the
// model's are 14.2 GB walked a different layer at a time, so the fixture has a
// locality the real run cannot. Worth remembering before trusting an isolated
// kernel timing as the duration a command buffer will actually see.
type submitBound struct {
	mu   sync.Mutex
	max  int           // commands per command buffer; 0 until the first submission sizes it
	seen time.Duration // longest GPU window observed for one submission since the last resize
	of   int           // commands in the submission that took `seen`
}

const (
	// ICB_SUBMIT_INITIAL_COMMANDS is what a program's first replay is cut into,
	// before any duration has been observed: roughly one layer visit of the
	// Inkling program measured above, and small enough there that a first tile
	// of the widths that backend supports is comfortable, while an ordinary
	// decode step does not pay for a hundred commits before the bound grows.
	//
	// It is deliberately NOT sized for a dispatch that is itself over the limit.
	// At a 1088-row Inkling tile on the decode-form expert kernels, 64 commands
	// faulted -- but so did 8, and so did 1, because one MoE projection was past
	// the watchdog on its own (see the floor below). No starting value fixes that
	// one; a prefill-form kernel did.
	ICB_SUBMIT_INITIAL_COMMANDS = 64

	// ICB_SUBMIT_TARGET is the GPU window one submission aims for. The watchdog
	// this guards against fires somewhere between the ~12.5 s that the 512-row
	// tile survived and the ~25 s that the 1024-row one did not, so 500 ms keeps
	// well over an order of magnitude of headroom while costing, at the Inkling
	// tile above, ~100 commits per tile against seconds of GPU work.
	ICB_SUBMIT_TARGET = 500 * time.Millisecond

	// ICB_SUBMIT_MAX_GROWTH bounds how fast the bound may rise on one
	// observation. Shrinking is immediate -- a submission that ran long is
	// evidence about the submission that follows it -- but growing on a single
	// cheap submission is how a program talks itself back up to a bound that the
	// next, costlier tile faults on, so growth is deliberately slower.
	ICB_SUBMIT_MAX_GROWTH = 2
)

var (
	submitBoundsMu sync.Mutex
	submitBounds   = map[uintptr]*submitBound{}
)

// boundFor returns the adaptive submission bound of the program recorded in icb,
// creating it on first use.
func boundFor(icb uintptr) *submitBound {
	submitBoundsMu.Lock()
	defer submitBoundsMu.Unlock()
	b := submitBounds[icb]
	if b == nil {
		b = &submitBound{}
		submitBounds[icb] = b
	}
	return b
}

// forgetBound drops icb's bound, called when the program's ICB is released so
// the map does not outlive the programs it describes.
func forgetBound(icb uintptr) {
	submitBoundsMu.Lock()
	delete(submitBounds, icb)
	submitBoundsMu.Unlock()
}

// commandsPerSubmit is how many of commandCount commands the next command buffer
// may carry. 0 means all of them.
func (b *submitBound) commandsPerSubmit(commandCount int) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.max <= 0 {
		b.max = ICB_SUBMIT_INITIAL_COMMANDS
	}
	if b.max >= commandCount {
		return 0
	}
	return b.max
}

// observe records that a submission of `cmds` commands held the GPU for d, which
// is what the next resize reasons from. Only the longest window since the last
// resize is kept: the bound has to suit the worst submission of a replay, not
// its average.
func (b *submitBound) observe(cmds int, d time.Duration) {
	if cmds <= 0 || d <= 0 {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if d > b.seen {
		b.seen, b.of = d, cmds
	}
}

// resize moves the bound toward the command count whose observed cost-per-command
// would fill ICB_SUBMIT_TARGET, and clears the observation. Called once per host
// wait rather than once per submission, so a replay is sized by its worst
// submission instead of oscillating within one.
func (b *submitBound) resize() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.seen <= 0 || b.of <= 0 {
		return
	}
	cur := b.max
	if cur <= 0 {
		cur = b.of
	}
	ideal := int(float64(b.of) * float64(ICB_SUBMIT_TARGET) / float64(b.seen))
	if ideal < 1 {
		ideal = 1
	}
	if ideal > cur*ICB_SUBMIT_MAX_GROWTH {
		ideal = cur * ICB_SUBMIT_MAX_GROWTH
	}
	// Never further above the submission just measured than one growth step. A
	// replay already covered whole by one command buffer would otherwise keep
	// doubling a bound that cannot be spent, for no gain and eventually out of
	// an int.
	if ideal > b.of*ICB_SUBMIT_MAX_GROWTH {
		ideal = b.of * ICB_SUBMIT_MAX_GROWTH
	}
	b.max = ideal
	b.seen, b.of = 0, 0
}

// cmdBufGPUWindow is how long buf held the GPU, from the same timestamps the
// per-dispatch profiler reads. 0 when the platform does not report them, which
// leaves the bound where it is rather than resizing on a guess.
func cmdBufGPUWindow(buf uintptr) time.Duration {
	if buf == 0 || selGPUStartTime == 0 || selGPUEndTime == 0 || msgSendFloatRet == nil {
		return 0
	}
	start := msgSendFloatRet(buf, selGPUStartTime)
	end := msgSendFloatRet(buf, selGPUEndTime)
	if start <= 0 || end <= start {
		return 0
	}
	return time.Duration((end - start) * float64(time.Second))
}
