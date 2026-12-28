package rocm

import (
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	OFFLOAD_BUNDLE_MAGIC = "__CLANG_OFFLOAD_BUNDLE__" // header of a clang offload bundle holding one code object per architecture
)

// knownAMDGCNArchs mirrors the --offload-arch list in
// platform/rocm/math/math.go's go:generate line. Ordered with the newest
// consumer/datacenter archs first as a mild optimization for
// unbundleEntries' probe order (see that function) -- correctness does not
// depend on the order, since every entry is tried.
var knownAMDGCNArchs = []string{
	"gfx1201", "gfx1200",
	"gfx1102", "gfx1101", "gfx1100",
	"gfx1032", "gfx1031", "gfx1030",
	"gfx942", "gfx90a", "gfx908", "gfx906", "gfx900",
}

type offloadBundleEntry struct {
	id   string
	data []byte
}

// parseOffloadBundle parses a clang __CLANG_OFFLOAD_BUNDLE__ blob into its
// per-target entries (id plus the code slice it points to within data).
func parseOffloadBundle(data []byte) ([]offloadBundleEntry, error) {
	if len(data) < len(OFFLOAD_BUNDLE_MAGIC)+8 || string(data[:len(OFFLOAD_BUNDLE_MAGIC)]) != OFFLOAD_BUNDLE_MAGIC {
		return nil, fmt.Errorf("parseOffloadBundle: missing %q magic", OFFLOAD_BUNDLE_MAGIC)
	}

	pos := len(OFFLOAD_BUNDLE_MAGIC)
	count := binary.LittleEndian.Uint64(data[pos:])
	pos += 8

	// The count is untrusted: every entry header takes at least 24 bytes, so never preallocate
	// more than the blob could hold. A bogus count then ends in a truncation error below.
	capHint := count
	if max := intconv.To[uint64](len(data)-pos) / 24; capHint > max {
		capHint = max
	}
	entries := make([]offloadBundleEntry, 0, capHint)
	for i := uint64(0); i < count; i++ {
		if pos+24 > len(data) {
			return nil, fmt.Errorf("parseOffloadBundle: truncated entry %d header", i)
		}
		offset := binary.LittleEndian.Uint64(data[pos:])
		size := binary.LittleEndian.Uint64(data[pos+8:])
		idLen := binary.LittleEndian.Uint64(data[pos+16:])
		pos += 24
		if idLen > intconv.To[uint64](len(data)-pos) {
			return nil, fmt.Errorf("parseOffloadBundle: truncated entry %d id", i)
		}
		id := string(data[pos : pos+intconv.To[int](idLen)])
		pos += intconv.To[int](idLen)
		if size == 0 {
			continue
		}
		if offset > uint64(len(data)) || size > uint64(len(data))-offset {
			return nil, fmt.Errorf("parseOffloadBundle: entry %q out of range", id)
		}
		entries = append(entries, offloadBundleEntry{id: id, data: data[offset : offset+size]})
	}
	return entries, nil
}

// unbundleAndLoad calls load directly if blob isn't a fat offload bundle;
// otherwise it parses the bundle and tries load on each known arch's entry,
// newest first, until one loads successfully.
func unbundleAndLoad(load func(data []byte) (int, uintptr), blob []byte) (uintptr, error) {
	if len(blob) < len(OFFLOAD_BUNDLE_MAGIC) || string(blob[:len(OFFLOAD_BUNDLE_MAGIC)]) != OFFLOAD_BUNDLE_MAGIC {
		if res, mod := load(blob); res == 0 {
			return mod, nil
		} else {
			return 0, fmt.Errorf("HipModuleLoadData failed: code %d", res)
		}
	}

	entries, err := parseOffloadBundle(blob)
	if err != nil {
		return 0, err
	}

	var tried []string
	for _, arch := range knownAMDGCNArchs {
		for _, e := range entries {
			if !strings.Contains(e.id, arch) {
				continue
			}
			tried = append(tried, e.id)
			if res, mod := load(e.data); res == 0 {
				return mod, nil
			}
		}
	}
	return 0, fmt.Errorf("unbundleAndLoad: no entry loaded successfully (tried: %v)", tried)
}
