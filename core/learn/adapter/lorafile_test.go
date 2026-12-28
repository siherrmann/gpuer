package adapter

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// writeSample writes the sample adapter into a temporary directory and returns
// its path.
func writeSample(t testing.TB) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "a.safetensors")
	require.NoError(t, Write(path, sample()))
	return path
}

// rewrite reads path, hands the decoded safetensors header to mut and writes the
// file back, so a test can damage one field of a valid file.
func rewrite(t *testing.T, path string, mut func(header map[string]json.RawMessage)) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	require.NoError(t, err)
	hl := int64(binary.LittleEndian.Uint64(raw))
	var header map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(raw[8:8+hl], &header))
	mut(header)
	hb, err := json.Marshal(header)
	require.NoError(t, err)
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(hb)))
	out = append(out, hb...)
	out = append(out, raw[8+hl:]...)
	dst := path + ".patched"
	require.NoError(t, os.WriteFile(dst, out, 0o644))
	return dst
}

func TestFile_Rank(t *testing.T) {
	t.Run("is the rank of the metadata", func(t *testing.T) {
		assert.Equal(t, 2, sample().Rank())
	})

	t.Run("is zero without one", func(t *testing.T) {
		assert.Zero(t, (&File{Meta: map[string]string{}}).Rank())
		assert.Zero(t, (&File{Meta: map[string]string{"rank": "many"}}).Rank())
	})
}

func TestFile_Alpha(t *testing.T) {
	t.Run("is the alpha of the metadata", func(t *testing.T) {
		assert.Equal(t, 8.0, sample().Alpha())
	})

	t.Run("is zero without one, so the caller uses the rank", func(t *testing.T) {
		assert.Zero(t, (&File{Meta: map[string]string{"rank": "4"}}).Alpha())
	})
}

func TestFile_Scale(t *testing.T) {
	t.Run("is alpha over rank", func(t *testing.T) {
		assert.InDelta(t, 4.0, sample().Scale(), 1e-6)
	})

	t.Run("an absent alpha means alpha equals rank", func(t *testing.T) {
		assert.Equal(t, float32(1), (&File{Meta: map[string]string{"rank": "4"}}).Scale())
	})

	t.Run("a file without a rank is applied unscaled", func(t *testing.T) {
		assert.Equal(t, float32(1), (&File{Meta: map[string]string{}}).Scale())
	})
}

func TestFile_Pairs(t *testing.T) {
	t.Run("returns the projections in name order", func(t *testing.T) {
		pairs, err := sample().Pairs()
		require.NoError(t, err)
		require.Len(t, pairs, 2)
		assert.Equal(t, "blk.0.attn_q", pairs[0].Base)
		assert.Equal(t, "blk.1.ffn_up", pairs[1].Base)
		assert.Equal(t, []int{2, 3}, pairs[0].A.Shape)
		assert.Equal(t, []int{4, 2}, pairs[0].B.Shape)
	})

	t.Run("refuses an A without its B", func(t *testing.T) {
		f := sample()
		delete(f.Tensors, "blk.0.attn_q.lora_B")
		_, err := f.Pairs()
		assert.ErrorContains(t, err, "no matching lora_B")
	})

	t.Run("refuses shapes that disagree with the rank", func(t *testing.T) {
		f := sample()
		f.Meta["rank"] = "3"
		_, err := f.Pairs()
		assert.ErrorContains(t, err, "shapes")
	})

	t.Run("refuses a file without a usable rank", func(t *testing.T) {
		f := sample()
		delete(f.Meta, "rank")
		_, err := f.Pairs()
		assert.ErrorContains(t, err, "no valid rank")
	})

	t.Run("refuses a tensor that belongs to no pair", func(t *testing.T) {
		f := sample()
		f.Tensors["blk.2.stray"] = &Tensor{Shape: []int{1}, Data: []float32{1}}
		_, err := f.Pairs()
		assert.ErrorContains(t, err, "complete A/B pairs")
	})

	t.Run("an adapter without projections has no pairs", func(t *testing.T) {
		pairs, err := (&File{Meta: map[string]string{"rank": "2"}, Tensors: map[string]*Tensor{}}).Pairs()
		require.NoError(t, err)
		assert.Empty(t, pairs)
	})
}

func TestWrite(t *testing.T) {
	t.Run("writes a file Read decodes", func(t *testing.T) {
		got, err := Read(writeSample(t))
		require.NoError(t, err)
		assert.Equal(t, "toy", got.Meta["base"])
		assert.Equal(t, Format, got.Meta["format"])
		assert.Equal(t, sample().Tensors["blk.1.ffn_up.lora_B"].Data, got.Tensors["blk.1.ffn_up.lora_B"].Data)
		assert.Equal(t, 2, got.Rank())
		assert.InDelta(t, 4.0, got.Scale(), 1e-6)
	})

	t.Run("stamps the format, whatever the caller put in the metadata", func(t *testing.T) {
		f := sample()
		f.Meta["format"] = "something-else"
		path := filepath.Join(t.TempDir(), "a")
		require.NoError(t, Write(path, f))
		got, err := Read(path)
		require.NoError(t, err)
		assert.Equal(t, Format, got.Meta["format"])
	})

	t.Run("writes the same bytes for the same adapter", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, Write(filepath.Join(dir, "1"), sample()))
		require.NoError(t, Write(filepath.Join(dir, "2"), sample()))
		a, err := os.ReadFile(filepath.Join(dir, "1"))
		require.NoError(t, err)
		b, err := os.ReadFile(filepath.Join(dir, "2"))
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("the header is padded to eight bytes", func(t *testing.T) {
		raw, err := os.ReadFile(writeSample(t))
		require.NoError(t, err)
		hl := binary.LittleEndian.Uint64(raw)
		assert.Zero(t, (8+hl)%8)
	})

	t.Run("leaves no temporary file behind", func(t *testing.T) {
		path := writeSample(t)
		assert.NoFileExists(t, path+".tmp")
	})

	t.Run("reports a path it cannot write", func(t *testing.T) {
		assert.Error(t, Write(filepath.Join(t.TempDir(), "no", "such", "a"), sample()))
	})

	t.Run("writes an adapter without tensors", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "a")
		require.NoError(t, Write(path, &File{Meta: map[string]string{"rank": "2"}}))
		got, err := Read(path)
		require.NoError(t, err)
		assert.Empty(t, got.Tensors)
	})
}

func TestRead(t *testing.T) {
	t.Run("decodes the metadata and every tensor", func(t *testing.T) {
		got, err := Read(writeSample(t))
		require.NoError(t, err)
		want := sample()
		assert.Len(t, got.Tensors, len(want.Tensors))
		for n, w := range want.Tensors {
			require.Containsf(t, got.Tensors, n, "tensor %s", n)
			assert.Equalf(t, w.Shape, got.Tensors[n].Shape, "tensor %s", n)
			assert.Equalf(t, w.Data, got.Tensors[n].Data, "tensor %s", n)
		}
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := Read(filepath.Join(t.TempDir(), "missing"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("refuses a file too short to hold a header length", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "short")
		require.NoError(t, os.WriteFile(path, []byte{1, 2, 3}, 0o644))
		_, err := Read(path)
		assert.ErrorContains(t, err, "too short")
	})

	t.Run("refuses a header length past the end of the file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad")
		require.NoError(t, os.WriteFile(path, binary.LittleEndian.AppendUint64(nil, 1<<40), 0o644))
		_, err := Read(path)
		assert.ErrorContains(t, err, "corrupt header")
	})

	t.Run("refuses a header length near the largest integer", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad")
		require.NoError(t, os.WriteFile(path, binary.LittleEndian.AppendUint64(nil, math.MaxInt64), 0o644))
		_, err := Read(path)
		assert.ErrorContains(t, err, "corrupt header")
	})

	t.Run("refuses a header that is not JSON", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad")
		b := binary.LittleEndian.AppendUint64(nil, 8)
		b = append(b, []byte("not json")...)
		require.NoError(t, os.WriteFile(path, b, 0o644))
		_, err := Read(path)
		assert.ErrorContains(t, err, "header")
	})

	t.Run("refuses a file of another format", func(t *testing.T) {
		path := rewrite(t, writeSample(t), func(h map[string]json.RawMessage) {
			h["__metadata__"] = json.RawMessage(`{"format":"other"}`)
		})
		_, err := Read(path)
		assert.ErrorContains(t, err, "is not a "+Format)
	})

	t.Run("refuses a tensor that is not float32", func(t *testing.T) {
		path := rewrite(t, writeSample(t), func(h map[string]json.RawMessage) {
			h["blk.0.attn_q.lora_A"] = json.RawMessage(`{"dtype":"BF16","shape":[2,3],"data_offsets":[0,24]}`)
		})
		_, err := Read(path)
		assert.ErrorContains(t, err, "want F32")
	})

	t.Run("refuses a tensor running past the end of the file", func(t *testing.T) {
		path := rewrite(t, writeSample(t), func(h map[string]json.RawMessage) {
			h["blk.0.attn_q.lora_A"] = json.RawMessage(`{"dtype":"F32","shape":[2,3],"data_offsets":[0,1000000]}`)
		})
		_, err := Read(path)
		assert.ErrorContains(t, err, "past the end")
	})

	t.Run("refuses a shape that disagrees with the bytes", func(t *testing.T) {
		path := rewrite(t, writeSample(t), func(h map[string]json.RawMessage) {
			h["blk.0.attn_q.lora_A"] = json.RawMessage(`{"dtype":"F32","shape":[2,4],"data_offsets":[0,24]}`)
		})
		_, err := Read(path)
		assert.ErrorContains(t, err, "does not match its")
	})

	t.Run("refuses a truncated file", func(t *testing.T) {
		raw, err := os.ReadFile(writeSample(t))
		require.NoError(t, err)
		path := filepath.Join(t.TempDir(), "trunc")
		require.NoError(t, os.WriteFile(path, raw[:len(raw)-8], 0o644))
		_, err = Read(path)
		assert.Error(t, err)
	})

	t.Run("refuses a tensor entry that is not an entry", func(t *testing.T) {
		path := rewrite(t, writeSample(t), func(h map[string]json.RawMessage) {
			h["blk.0.attn_q.lora_A"] = json.RawMessage(`"not an object"`)
		})
		_, err := Read(path)
		assert.ErrorContains(t, err, "tensor")
	})
}

// FuzzRead feeds the adapter reader arbitrary bytes: an adapter file is a
// checkpoint that arrives from outside, so no input may panic, and a file it
// accepts must describe tensors whose data is exactly the product of the shape
// it declares.
func FuzzRead(f *testing.F) {
	good, err := os.ReadFile(writeSample(f))
	require.NoError(f, err)
	f.Add(good)
	f.Add([]byte(nil))
	f.Add(make([]byte, 8))
	f.Add(binary.LittleEndian.AppendUint64(nil, 1<<62))
	f.Fuzz(func(t *testing.T, data []byte) {
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, os.WriteFile(path, data, 0o644))
		got, err := Read(path)
		if err != nil {
			return
		}
		require.Equal(t, Format, got.Meta["format"], "a file without the stamp must not be accepted")
		for name, tn := range got.Tensors {
			n := 1
			for _, d := range tn.Shape {
				require.GreaterOrEqualf(t, d, 0, "tensor %q has a negative dimension", name)
				n *= d
			}
			require.Lenf(t, tn.Data, n, "tensor %q", name)
			require.LessOrEqualf(t, len(tn.Data)*4, len(data), "tensor %q holds more data than the file", name)
		}
	})
}
