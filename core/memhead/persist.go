package memhead

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const magic = "gpuer-memhead/1\n"

// Marshal writes the head: configuration that belongs to the fingerprint, the scalar parameters, the centring vector, the tags and the places (unit keys + tokens). The
// coarse sums are NOT stored; Unmarshal rebuilds them (a GPU pass of ~1.5 ms per 1000 places). Retracted tags are kept (Restore still works after a reload).
func (h *TwoScale) Marshal(w io.Writer) error { return h.marshal(w, false) }

// MarshalLive writes only the live tags: retracted places are physically gone from the file (the keys of a deleted document do not stay on disk), so a reload yields a head
// that holds exactly what is live. Restore of a dropped tag is then an error; it has to be written again.
func (h *TwoScale) MarshalLive(w io.Writer) error { return h.marshal(w, true) }

// Dead reports the number of retracted places and tags still held (what MarshalLive drops).
func (h *TwoScale) Dead() (places, tags int) {
	for _, s := range h.segs {
		if !s.live {
			places += s.end - s.start
			tags++
		}
	}
	return
}

func (h *TwoScale) marshal(w io.Writer, liveOnly bool) error {
	bw := bufio.NewWriterSize(w, 1<<20)
	le := binary.LittleEndian
	wr := func(v any) error { return binary.Write(bw, le, v) }
	if _, err := bw.WriteString(magic); err != nil {
		return err
	}
	var segs []segment // the segments written, with their NEW ranges
	var src []segment  // and where their places are now
	var toks []int32
	n := 0
	for _, s := range h.segs {
		if liveOnly && !s.live {
			continue
		}
		src = append(src, s)
		segs = append(segs, segment{tag: s.tag, start: n, end: n + (s.end - s.start), live: s.live})
		toks = append(toks, h.hTok[s.start:s.end]...)
		n += s.end - s.start
	}
	hdr := []int64{int64(h.d), int64(h.cfg.Dp), h.cfg.Seed, int64(math.Float32bits(h.cfg.KbC)), int64(h.cfg.Vocab), int64(n), int64(len(segs)), int64(len(h.muHost))}
	if err := wr(hdr); err != nil {
		return err
	}
	p := h.cfg.Params
	if err := wr([]float32{p.KbE, p.GammaE, p.GammaC, p.Kappa, p.Eps, h.cfg.Softcap}); err != nil {
		return err
	}
	if err := wr(h.muHost); err != nil {
		return err
	}
	for _, s := range segs {
		lv := int64(0)
		if s.live {
			lv = 1
		}
		if err := wr([]int64{intconv.Wrap[int64](s.tag), int64(s.start), int64(s.end), lv}); err != nil {
			return err
		}
	}
	if err := wr(toks); err != nil {
		return err
	}
	const ch = 4096
	ctx := h.lastCtx
	for _, s := range src {
		for c := s.start; c < s.end; c += ch {
			r := min(ch, s.end-c)
			k, err := h.down(ctx, h.view(h.keys, c*h.d, r*h.d), r*h.d)
			if err != nil {
				return err
			}
			if err := wr(k); err != nil {
				return err
			}
		}
	}
	return bw.Flush()
}

// Unmarshal loads a head written by Marshal into an EMPTY head of the same fingerprint (dimension, features, seed, coarse sharpness); anything else is refused.
func (h *TwoScale) Unmarshal(ctx backend.DriverContext, r io.Reader) error {
	if h.n != 0 || h.mu != nil {
		return fmt.Errorf("memhead: Unmarshal needs an empty head")
	}
	br := bufio.NewReaderSize(r, 1<<20)
	le := binary.LittleEndian
	rd := func(v any) error { return binary.Read(br, le, v) }
	m := make([]byte, len(magic))
	if _, err := io.ReadFull(br, m); err != nil || string(m) != magic {
		return fmt.Errorf("memhead: not a memory-head file")
	}
	hdr := make([]int64, 8)
	if err := rd(hdr); err != nil {
		return err
	}
	if int(hdr[0]) != h.d || int(hdr[1]) != h.cfg.Dp || hdr[2] != h.cfg.Seed || intconv.Wrap[uint32](hdr[3]) != math.Float32bits(h.cfg.KbC) || int(hdr[4]) != h.cfg.Vocab {
		return fmt.Errorf("memhead: fingerprint mismatch (file: dim %d, features %d, seed %d, kbC bits %x, vocab %d)", hdr[0], hdr[1], hdr[2], intconv.Wrap[uint32](hdr[3]), hdr[4])
	}
	n, nseg, nmu := int(hdr[5]), int(hdr[6]), int(hdr[7])
	pr := make([]float32, 6)
	if err := rd(pr); err != nil {
		return err
	}
	h.lastCtx = ctx
	h.cfg.Params = Params{KbE: pr[0], GammaE: pr[1], GammaC: pr[2], Kappa: pr[3], Eps: pr[4]}
	h.cfg.Softcap = pr[5]
	mu := make([]float32, nmu)
	if err := rd(mu); err != nil {
		return err
	}
	type sg struct{ tag, start, end, live int64 }
	segs := make([]sg, nseg)
	for i := range segs {
		v := make([]int64, 4)
		if err := rd(v); err != nil {
			return err
		}
		segs[i] = sg{v[0], v[1], v[2], v[3]}
	}
	toks := make([]int32, n)
	if err := rd(toks); err != nil {
		return err
	}
	// A head whose centre was never fixed writes no centring vector, and a
	// loaded head of that kind must stay uncentred: there is nothing to negate.
	if nmu > 0 {
		var err error
		if h.mu, err = h.up(mu); err != nil {
			return err
		}
		h.muHost = mu
		if h.negMu, err = h.drv.Alloc(int64(h.d) * 4); err != nil {
			return err
		}
		if err := h.eng.Scale(ctx, h.mu, h.negMu, h.d, -1); err != nil {
			return err
		}
	}
	if err := h.sync(ctx); err != nil {
		return err
	}
	for _, s := range segs {
		cnt := int(s.end - s.start)
		unit, err := h.drv.Alloc(int64(cnt*h.d) * 4)
		if err != nil {
			return err
		}
		k := make([]float32, cnt*h.d)
		if err := rd(k); err != nil {
			_ = h.drv.Free(unit)
			return err
		}
		if err := h.drv.MemcpyH2D(unit, f32b(k)); err != nil {
			_ = h.drv.Free(unit)
			return err
		}
		err = h.appendUnit(ctx, unit, toks[s.start:s.end], intconv.Wrap[uint64](s.tag))
		_ = h.drv.Free(unit)
		if err != nil {
			return err
		}
		if s.live == 0 {
			if err := h.Retract(ctx, intconv.Wrap[uint64](s.tag)); err != nil {
				return err
			}
		}
	}
	return nil
}
