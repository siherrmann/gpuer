package rocm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseOffloadBundle(t *testing.T) {
	t.Run("parses entries and skips the empty host entry", func(t *testing.T) {
		bundle := buildTestBundle(t,
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1030", payload: []byte{0x7F, 'E', 'L', 'F', 1, 2, 3}},
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1201", payload: []byte{0x7F, 'E', 'L', 'F', 4, 5, 6, 7, 8}},
		)
		entries, err := parseOffloadBundle(bundle)
		require.NoError(t, err)
		require.Len(t, entries, 2)
		assert.Equal(t, "hipv4-amdgcn-amd-amdhsa--gfx1030", entries[0].id)
		assert.Equal(t, []byte{0x7F, 'E', 'L', 'F', 1, 2, 3}, entries[0].data)
		assert.Equal(t, "hipv4-amdgcn-amd-amdhsa--gfx1201", entries[1].id)
		assert.Equal(t, []byte{0x7F, 'E', 'L', 'F', 4, 5, 6, 7, 8}, entries[1].data)
	})
	t.Run("bundle with only a host entry has no entries", func(t *testing.T) {
		entries, err := parseOffloadBundle(buildTestBundle(t))
		require.NoError(t, err)
		assert.Empty(t, entries)
	})
	t.Run("not a bundle", func(t *testing.T) {
		_, err := parseOffloadBundle([]byte{0x7F, 'E', 'L', 'F', 0, 0, 0, 0})
		assert.ErrorContains(t, err, "missing")
	})
	t.Run("empty and nil input", func(t *testing.T) {
		_, err := parseOffloadBundle(nil)
		assert.Error(t, err)
		_, err = parseOffloadBundle([]byte{})
		assert.Error(t, err)
	})
	t.Run("magic without a count", func(t *testing.T) {
		_, err := parseOffloadBundle([]byte(OFFLOAD_BUNDLE_MAGIC))
		assert.Error(t, err)
	})
	t.Run("every truncation fails without panicking", func(t *testing.T) {
		bundle := buildTestBundle(t, bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1201", payload: []byte{1, 2, 3, 4}})
		for cut := len(OFFLOAD_BUNDLE_MAGIC); cut < len(bundle); cut += 7 {
			cut := cut
			assert.NotPanics(t, func() {
				_, err := parseOffloadBundle(bundle[:cut])
				assert.Error(t, err, "truncating to %d bytes must not succeed", cut)
			})
		}
	})
	t.Run("entry header missing", func(t *testing.T) {
		_, err := parseOffloadBundle(rawBundle(1))
		assert.ErrorContains(t, err, "truncated entry 0 header")
	})
	t.Run("id longer than the data", func(t *testing.T) {
		b := rawBundle(1, struct {
			off, size uint64
			id        string
		}{off: 0, size: 0, id: "abcdef"})
		_, err := parseOffloadBundle(b[:len(b)-3])
		assert.ErrorContains(t, err, "truncated entry 0 id")
	})
	t.Run("payload range outside the data", func(t *testing.T) {
		type e = struct {
			off, size uint64
			id        string
		}
		for name, entry := range map[string]e{
			"offset past end":   {off: 1 << 20, size: 4, id: "x"},
			"size past end":     {off: 0, size: 1 << 20, id: "x"},
			"offset+size wraps": {off: 8, size: ^uint64(0), id: "x"},
		} {
			_, err := parseOffloadBundle(rawBundle(1, entry))
			assert.ErrorContains(t, err, "out of range", name)
		}
	})
	t.Run("absurd entry count is an error, not a panic", func(t *testing.T) {
		_, err := parseOffloadBundle(rawBundle(^uint64(0)))
		assert.ErrorContains(t, err, "truncated")
	})
}

func TestUnbundleAndLoad(t *testing.T) {
	t.Run("tries each known arch until one loads", func(t *testing.T) {
		bundle := buildTestBundle(t,
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1030", payload: []byte("gfx1030-object")},
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1201", payload: []byte("gfx1201-object")},
		)
		var attempted [][]byte
		load := func(data []byte) (int, uintptr) {
			attempted = append(attempted, append([]byte(nil), data...))
			if string(data) == "gfx1201-object" {
				return 0, 0xBEEF
			}
			return 209, 0
		}
		mod, err := unbundleAndLoad(load, bundle)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0xBEEF), mod)
		require.Len(t, attempted, 1)
		assert.Equal(t, "gfx1201-object", string(attempted[0]))
	})
	t.Run("falls through to older archs when newer ones fail", func(t *testing.T) {
		bundle := buildTestBundle(t,
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1030", payload: []byte("old")},
			bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1201", payload: []byte("new")},
		)
		var order []string
		load := func(data []byte) (int, uintptr) {
			order = append(order, string(data))
			if string(data) == "old" {
				return 0, 0x30
			}
			return 209, 0
		}
		mod, err := unbundleAndLoad(load, bundle)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x30), mod)
		assert.Equal(t, []string{"new", "old"}, order, "newest arch is probed first")
	})
	t.Run("no loadable entry lists what was tried", func(t *testing.T) {
		bundle := buildTestBundle(t, bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx1030", payload: []byte("gfx1030-object")})
		_, err := unbundleAndLoad(func(data []byte) (int, uintptr) { return 209, 0 }, bundle)
		assert.ErrorContains(t, err, "no entry loaded successfully")
		assert.ErrorContains(t, err, "gfx1030")
	})
	t.Run("entries for unknown archs are never tried", func(t *testing.T) {
		bundle := buildTestBundle(t, bundleEntry{id: "hipv4-amdgcn-amd-amdhsa--gfx9999", payload: []byte("zzz")})
		called := false
		_, err := unbundleAndLoad(func(data []byte) (int, uintptr) { called = true; return 0, 1 }, bundle)
		assert.Error(t, err)
		assert.False(t, called)
	})
	t.Run("plain non-bundle object is loaded as is", func(t *testing.T) {
		raw := []byte{0x7F, 'E', 'L', 'F', 9, 9, 9}
		var got []byte
		mod, err := unbundleAndLoad(func(data []byte) (int, uintptr) { got = data; return 0, 0xCAFE }, raw)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0xCAFE), mod)
		assert.Equal(t, raw, got)
	})
	t.Run("plain object load failure reports the code", func(t *testing.T) {
		_, err := unbundleAndLoad(func(data []byte) (int, uintptr) { return 209, 0 }, []byte{1, 2, 3})
		assert.ErrorContains(t, err, "HipModuleLoadData failed: code 209")
	})
	t.Run("malformed bundle surfaces the parse error", func(t *testing.T) {
		called := false
		_, err := unbundleAndLoad(func(data []byte) (int, uintptr) { called = true; return 0, 1 }, rawBundle(1))
		assert.ErrorContains(t, err, "truncated")
		assert.False(t, called)
	})
}
