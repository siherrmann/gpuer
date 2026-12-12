package adapter

import (
	"math/rand"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// sample is a two-projection adapter of rank 2 and alpha 8.
func sample() *File {
	return &File{
		Meta: map[string]string{"rank": "2", "alpha": "8", "base": "toy"},
		Tensors: map[string]*Tensor{
			"blk.0.attn_q.lora_A": {Shape: []int{2, 3}, Data: []float32{1, 2, 3, 4, 5, 6}},
			"blk.0.attn_q.lora_B": {Shape: []int{4, 2}, Data: []float32{1, 0, 0, 1, 1, 1, 2, 2}},
			"blk.1.ffn_up.lora_A": {Shape: []int{2, 3}, Data: []float32{6, 5, 4, 3, 2, 1}},
			"blk.1.ffn_up.lora_B": {Shape: []int{5, 2}, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
		},
	}
}

// randFile is an adapter of the given shape with normally distributed factors.
func randFile(r *rand.Rand, rank, in, out int, alpha float64, bases ...string) *File {
	f := &File{Meta: map[string]string{
		"rank":  strconv.Itoa(rank),
		"alpha": strconv.FormatFloat(alpha, 'f', -1, 64),
	}, Tensors: map[string]*Tensor{}}
	for _, b := range bases {
		A := &Tensor{Shape: []int{rank, in}, Data: make([]float32, rank*in)}
		B := &Tensor{Shape: []int{out, rank}, Data: make([]float32, out*rank)}
		for i := range A.Data {
			A.Data[i] = float32(r.NormFloat64())
		}
		for i := range B.Data {
			B.Data[i] = float32(r.NormFloat64())
		}
		f.Tensors[b+".lora_A"], f.Tensors[b+".lora_B"] = A, B
	}
	return f
}

// delta is scale * B A of one projection as a dense [out][in] matrix.
func delta(f *File, base string, scale float64) [][]float64 {
	A, B := f.Tensors[base+".lora_A"], f.Tensors[base+".lora_B"]
	rank, in, out := A.Shape[0], A.Shape[1], B.Shape[0]
	d := make([][]float64, out)
	for o := range d {
		d[o] = make([]float64, in)
		for i := 0; i < in; i++ {
			for k := 0; k < rank; k++ {
				d[o][i] += float64(B.Data[o*rank+k]) * float64(A.Data[k*in+i])
			}
			d[o][i] *= scale
		}
	}
	return d
}

// writeAdapter writes a small adapter of rank 2 and alpha 4 into dir.
func writeAdapter(t *testing.T, dir, name string, seed float32) string {
	t.Helper()
	f := &File{
		Meta: map[string]string{"rank": "2", "alpha": "4"},
		Tensors: map[string]*Tensor{
			"blk.0.attn_q.lora_A": {Shape: []int{2, 3}, Data: []float32{seed, 2, 3, 4, 5, 6}},
			"blk.0.attn_q.lora_B": {Shape: []int{4, 2}, Data: []float32{1, 0, 0, 1, 1, 1, 2, seed}},
		},
	}
	p := filepath.Join(dir, name)
	require.NoError(t, Write(p, f))
	return p
}

// fakeModel records what a running model was told to do, and can refuse.
type fakeModel struct {
	id               string
	calls            []string
	setErr, clearErr error
}

func (m *fakeModel) SetAdapter(f *File, id string) error {
	if m.setErr != nil {
		return m.setErr
	}
	m.id = id
	m.calls = append(m.calls, "set:"+id)
	return nil
}

func (m *fakeModel) ClearAdapter() error {
	if m.clearErr != nil {
		return m.clearErr
	}
	m.id = ""
	m.calls = append(m.calls, "clear")
	return nil
}

// newStore opens a store whose clock ticks one hour per call, plus a scratch
// directory for the adapter files a test commits from.
func newStore(t *testing.T) (*Store, string, *time.Time) {
	t.Helper()
	st, err := Open(filepath.Join(t.TempDir(), "store"))
	require.NoError(t, err)
	clock := time.Date(2026, 10, 1, 9, 0, 0, 0, time.UTC)
	st.now = func() time.Time { clock = clock.Add(time.Hour); return clock }
	return st, t.TempDir(), &clock
}

// mustCommit writes an adapter and commits it.
func mustCommit(t *testing.T, st *Store, dir, name string, seed float32, c Checkpoint) Checkpoint {
	t.Helper()
	return mustCommitFile(t, st, writeAdapter(t, dir, name, seed), c)
}

// mustCommitFile commits an adapter file that is already there.
func mustCommitFile(t *testing.T, st *Store, src string, c Checkpoint) Checkpoint {
	t.Helper()
	got, err := st.Commit(src, c)
	require.NoError(t, err)
	return got
}
