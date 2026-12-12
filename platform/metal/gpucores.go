//go:build metal || darwin

package metal

import (
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// GPU core count via IOKit. The old heuristic in detectAppleGPUCores() guessed
// the GPU core count from runtime.NumCPU(), which on an M2 Pro (10-12 CPU cores /
// 16-19 GPU cores) overshoots badly. The old resident-threadgroup launch then ran
// with more resident threadgroups than the GPU could run
// concurrently, so the epoch grid barrier deadlocked -> GPU hang -> (at QoS high)
// a machine freeze. The real fix is to read the actual `gpu-core-count` property
// off the AGXAccelerator IOService.

var (
	gpuCoreOnce  sync.Once
	gpuCoreCount int

	iokitLib                     uintptr
	corefndLib                   uintptr
	ioServiceMatching            func(name string) uintptr
	ioServiceGetMatchingServices func(mainPort uint32, matching uintptr, iterator *uint32) int32
	ioIteratorNext               func(iterator uint32) uint32
	ioObjectRelease              func(object uint32) int32
	ioRegistryEntryCreateCFProp  func(entry uint32, key uintptr, allocator uintptr, options uint32) uintptr
	cfStringCreateWithCString    func(alloc uintptr, cstr string, encoding uint32) uintptr
	cfNumberGetValue             func(number uintptr, theType int32, valuePtr unsafe.Pointer) bool
	cfRelease                    func(cf uintptr)
)

const (
	kCFStringEncodingUTF8 = 0x08000100
	kCFNumberSInt32Type   = 3
)

// detectGPUCoreCountIOKit lazily loads IOKit/CoreFoundation and returns the
// cached GPU core count from queryAGXCoreCount, or 0 off-darwin or on load failure.
func detectGPUCoreCountIOKit() int {
	if runtime.GOOS != "darwin" {
		return 0
	}
	gpuCoreOnce.Do(func() {
		var err error
		iokitLib, err = purego.Dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil || iokitLib == 0 {
			return
		}
		corefndLib, err = purego.Dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil || corefndLib == 0 {
			return
		}
		purego.RegisterLibFunc(&ioServiceMatching, iokitLib, "IOServiceMatching")
		purego.RegisterLibFunc(&ioServiceGetMatchingServices, iokitLib, "IOServiceGetMatchingServices")
		purego.RegisterLibFunc(&ioIteratorNext, iokitLib, "IOIteratorNext")
		purego.RegisterLibFunc(&ioObjectRelease, iokitLib, "IOObjectRelease")
		purego.RegisterLibFunc(&ioRegistryEntryCreateCFProp, iokitLib, "IORegistryEntryCreateCFProperty")
		purego.RegisterLibFunc(&cfStringCreateWithCString, corefndLib, "CFStringCreateWithCString")
		purego.RegisterLibFunc(&cfNumberGetValue, corefndLib, "CFNumberGetValue")
		purego.RegisterLibFunc(&cfRelease, corefndLib, "CFRelease")

		gpuCoreCount = queryAGXCoreCount()
	})
	return gpuCoreCount
}

func queryAGXCoreCount() int {
	if ioServiceMatching == nil {
		return 0
	}
	for _, cls := range []string{"AGXAccelerator", "IOAccelerator"} {
		matching := ioServiceMatching(cls)
		if matching == 0 {
			continue
		}
		var iter uint32
		if kr := ioServiceGetMatchingServices(0, matching, &iter); kr != 0 || iter == 0 {
			continue
		}
		key := cfStringCreateWithCString(0, "gpu-core-count", kCFStringEncodingUTF8)
		if key == 0 {
			ioObjectRelease(iter)
			continue
		}
		best := 0
		for {
			entry := ioIteratorNext(iter)
			if entry == 0 {
				break
			}
			prop := ioRegistryEntryCreateCFProp(entry, key, 0, 0)
			if prop != 0 {
				var v int32
				if cfNumberGetValue(prop, kCFNumberSInt32Type, unsafe.Pointer(&v)) && int(v) > best {
					best = int(v)
				}
				cfRelease(prop)
			}
			ioObjectRelease(entry)
		}
		cfRelease(key)
		ioObjectRelease(iter)
		if best > 0 {
			return best
		}
	}
	return 0
}
