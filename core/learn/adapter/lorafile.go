// lorafile.go: reads and writes low-rank adapter files, the one format both the trainer
// (which produces adapters) and the model runner (which applies them) agree on.
//
// A file is a standard safetensors container (any safetensors tool can open it) holding float32
// tensors named after the base GGUF tensor they adapt,
//
//	blk.3.attn_q.lora_A   [rank, in]
//	blk.3.attn_q.lora_B   [out, rank]
//
// plus a metadata block: format, rank, alpha (the effective update is (alpha/rank) * B A), and
// whatever else the producer records (base model, training step, eval scores). B is stored
// WITHOUT the alpha/rank factor so training can resume exactly; Scale() gives the factor the
// runner applies, on the device, when it installs the adapter.

package adapter

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

// Format is the value of the "format" metadata key.
const Format = "gpuer-lora-v1"

// Tensor is a float32 tensor.
type Tensor struct {
	Shape []int
	Data  []float32
}

// File is a decoded adapter file.
type File struct {
	Meta    map[string]string
	Tensors map[string]*Tensor
}

// Pair is the two factors of one adapted projection.
type Pair struct {
	Base string  // "blk.3.attn_q"
	A, B *Tensor // A [rank,in], B [out,rank]
}

// Rank is the adapter rank from the metadata.
func (f *File) Rank() int {
	r, _ := strconv.Atoi(f.Meta["rank"])
	return r
}

// Alpha is the LoRA alpha from the metadata (0 if absent: callers then use alpha = rank).
func (f *File) Alpha() float64 {
	a, _ := strconv.ParseFloat(f.Meta["alpha"], 64)
	return a
}

// Scale is alpha/rank, the factor applied to B A.
func (f *File) Scale() float32 {
	r := f.Rank()
	if r <= 0 {
		return 1
	}
	a := f.Alpha()
	if a == 0 {
		a = float64(r)
	}
	return float32(a / float64(r))
}

// Pairs returns the adapted projections in name order, validating that every A has its B and
// that the shapes agree with the rank.
func (f *File) Pairs() ([]Pair, error) {
	var names []string
	for n := range f.Tensors {
		if strings.HasSuffix(n, ".lora_A") {
			names = append(names, strings.TrimSuffix(n, ".lora_A"))
		}
	}
	sort.Strings(names)
	rank := f.Rank()
	if rank <= 0 {
		return nil, fmt.Errorf("lorafile: no valid rank in metadata")
	}
	out := make([]Pair, 0, len(names))
	for _, n := range names {
		a, b := f.Tensors[n+".lora_A"], f.Tensors[n+".lora_B"]
		if b == nil {
			return nil, fmt.Errorf("lorafile: %s.lora_A has no matching lora_B", n)
		}
		if len(a.Shape) != 2 || len(b.Shape) != 2 || a.Shape[0] != rank || b.Shape[1] != rank {
			return nil, fmt.Errorf("lorafile: %s has shapes A%v B%v for rank %d", n, a.Shape, b.Shape, rank)
		}
		out = append(out, Pair{Base: n, A: a, B: b})
	}
	if len(f.Tensors) != 2*len(out) {
		return nil, fmt.Errorf("lorafile: %d tensors but %d complete A/B pairs", len(f.Tensors), len(out))
	}
	return out, nil
}

type entry struct {
	DType   string   `json:"dtype"`
	Shape   []int    `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

// Write stores f atomically (temp file + rename), deterministically: the same File always
// produces the same bytes.
func Write(path string, f *File) error {
	names := make([]string, 0, len(f.Tensors))
	for n := range f.Tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	meta := map[string]string{}
	for k, v := range f.Meta {
		meta[k] = v
	}
	meta["format"] = Format // stamped last: a file this wrote is one Read accepts
	header := map[string]any{"__metadata__": meta}
	var off int64
	for _, n := range names {
		t := f.Tensors[n]
		sz := int64(len(t.Data)) * 4
		header[n] = entry{DType: "F32", Shape: t.Shape, Offsets: [2]int64{off, off + sz}}
		off += sz
	}
	hb, err := json.Marshal(header) // map keys marshal sorted
	if err != nil {
		return err
	}
	for (8+len(hb))%8 != 0 {
		hb = append(hb, ' ')
	}
	buf := make([]byte, 0, 8+int64(len(hb))+off)
	buf = binary.LittleEndian.AppendUint64(buf, uint64(len(hb)))
	buf = append(buf, hb...)
	for _, n := range names {
		for _, v := range f.Tensors[n].Data {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
		}
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Read decodes an adapter file.
func Read(path string) (*File, error) {
	raw, err := os.ReadFile(path) // #nosec G304 -- a file of the store or one the caller names
	if err != nil {
		return nil, err
	}
	if len(raw) < 8 {
		return nil, fmt.Errorf("lorafile: %s is too short", path)
	}
	hl := int64(binary.LittleEndian.Uint64(raw))
	if hl < 0 || hl > int64(len(raw))-8 {
		return nil, fmt.Errorf("lorafile: %s has a corrupt header", path)
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hl], &header); err != nil {
		return nil, fmt.Errorf("lorafile: %s header: %w", path, err)
	}
	f := &File{Meta: map[string]string{}, Tensors: map[string]*Tensor{}}
	if mb, ok := header["__metadata__"]; ok {
		_ = json.Unmarshal(mb, &f.Meta)
	}
	if f.Meta["format"] != Format {
		return nil, fmt.Errorf("lorafile: %s is not a %s file (format=%q)", path, Format, f.Meta["format"])
	}
	data := raw[8+hl:]
	for name, rb := range header {
		if name == "__metadata__" {
			continue
		}
		var e entry
		if err := json.Unmarshal(rb, &e); err != nil {
			return nil, fmt.Errorf("lorafile: tensor %q: %w", name, err)
		}
		if e.DType != "F32" {
			return nil, fmt.Errorf("lorafile: tensor %q has dtype %s, want F32", name, e.DType)
		}
		if e.Offsets[0] < 0 || e.Offsets[1] > int64(len(data)) || e.Offsets[1] < e.Offsets[0] {
			return nil, fmt.Errorf("lorafile: tensor %q runs past the end of the file", name)
		}
		n := 1
		for _, d := range e.Shape {
			n *= d
		}
		if int64(n)*4 != e.Offsets[1]-e.Offsets[0] {
			return nil, fmt.Errorf("lorafile: tensor %q: shape %v does not match its %d bytes", name, e.Shape, e.Offsets[1]-e.Offsets[0])
		}
		t := &Tensor{Shape: e.Shape, Data: make([]float32, n)}
		seg := data[e.Offsets[0]:e.Offsets[1]]
		for i := range t.Data {
			t.Data[i] = math.Float32frombits(binary.LittleEndian.Uint32(seg[i*4:]))
		}
		f.Tensors[name] = t
	}
	return f, nil
}
