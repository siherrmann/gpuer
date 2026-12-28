//go:build windows

package backend

import (
	"math"
	"syscall"
	"unsafe"

	"github.com/siherrmann/gpuer/core/intconv"
)

// procCreateDXGIFactory1 is the entry point of DXGI, the graphics infrastructure of Windows.
var procCreateDXGIFactory1 = syscall.NewLazyDLL("dxgi.dll").NewProc("CreateDXGIFactory1")

// The interfaces and methods of dxgi.h used below, as positions in their method tables.
var (
	iidDXGIFactory1 = syscall.GUID{Data1: 0x770aae78, Data2: 0xf26f, Data3: 0x4dba, Data4: [8]byte{0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}}
	iidDXGIAdapter3 = syscall.GUID{Data1: 0x645967a4, Data2: 0x1392, Data3: 0x4310, Data4: [8]byte{0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}}
)

// Positions in the method tables, and the memory segment asked for.
const (
	comQueryInterface        = 0
	comRelease               = 2
	factoryEnumAdapters1     = 12
	adapterGetDesc1          = 10
	adapterQueryVideoMemory  = 14
	dxgiMemorySegmentGroupVR = 0 // the memory of the card
)

// comObject is a COM interface pointer: its first word is the method table.
type comObject struct{ methods *[32]uintptr }

// call invokes a method. ok is false for a failure code.
func (o *comObject) call(method int, args ...uintptr) (ok bool) {
	res, _, _ := syscall.SyscallN(o.methods[method], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...) // #nosec G103 -- the system call takes the address of the value
	return intconv.Wrap[int32](res) >= 0
}

// dxgiAdapterDesc1 is DXGI_ADAPTER_DESC1.
type dxgiAdapterDesc1 struct {
	description                                   [128]uint16
	vendor, device, subSys, revision              uint32
	dedicatedVideo, dedicatedSystem, sharedSystem uintptr
	luid                                          [2]uint32
	flags                                         uint32
}

// dxgiVideoMemoryInfo is DXGI_QUERY_VIDEO_MEMORY_INFO.
type dxgiVideoMemoryInfo struct {
	budget, currentUsage, availableForReservation, currentReservation uint64
}

// VideoMemoryOfOthers is how much VRAM of the card with total bytes the desktop and other programs hold. The runtimes do not count it, and what is
// allocated beyond the rest does not fail: Windows moves it into system memory, where it is twenty times slower. Windows only tells this
// indirectly, as the budget of the process, and lowers the budget further once the process uses much: ask before the first large allocation.
func VideoMemoryOfOthers(total int64) int64 {
	if budget, ok := videoMemoryBudget(total); ok {
		return max(0, total-budget)
	}
	return 0
}

// videoMemoryBudget asks Windows how much VRAM of that card this process may use. ok is false if Windows has no answer.
func videoMemoryBudget(total int64) (budget int64, ok bool) {
	if procCreateDXGIFactory1.Find() != nil {
		return 0, false
	}
	var factory *comObject
	if res, _, _ := procCreateDXGIFactory1.Call(uintptr(unsafe.Pointer(&iidDXGIFactory1)), uintptr(unsafe.Pointer(&factory))); intconv.Wrap[int32](res) < 0 { // #nosec G103 -- the system call takes the address of the value
		return 0, false
	}
	defer factory.call(comRelease)
	for i := uintptr(0); ; i++ {
		var adapter *comObject
		if !factory.call(factoryEnumAdapters1, i, uintptr(unsafe.Pointer(&adapter))) { // #nosec G103 -- the system call takes the address of the value
			return 0, false
		}
		budget, ok = adapterBudget(adapter, total)
		adapter.call(comRelease)
		if ok {
			return budget, true
		}
	}
}

// adapterBudget is videoMemoryBudget for one adapter. ok is false if it is another card.
func adapterBudget(adapter *comObject, total int64) (budget int64, ok bool) {
	var desc dxgiAdapterDesc1
	if !adapter.call(adapterGetDesc1, uintptr(unsafe.Pointer(&desc))) { // #nosec G103 -- the system call takes the address of the value
		return 0, false
	}
	if d := intconv.To[int64](desc.dedicatedVideo) - total; d > total/20 || -d > total/20 { // both sizes leave out a little reserved memory, not the same
		return 0, false
	}
	var adapter3 *comObject
	if !adapter.call(comQueryInterface, uintptr(unsafe.Pointer(&iidDXGIAdapter3)), uintptr(unsafe.Pointer(&adapter3))) { // #nosec G103 -- the system call takes the address of the value
		return 0, false
	}
	defer adapter3.call(comRelease)
	var info dxgiVideoMemoryInfo
	if !adapter3.call(adapterQueryVideoMemory, 0, dxgiMemorySegmentGroupVR, uintptr(unsafe.Pointer(&info))) { // #nosec G103 -- the system call takes the address of the value
		return 0, false
	}
	return intconv.To[int64](min(info.budget, math.MaxInt64)), true
}
