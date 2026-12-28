package program

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Ops of models with parallel residual streams that one learned weight per stream reads and writes, a delta-product
// recurrence and attention over single selected tokens (Mistral 5 Nano). Next to a layer with token selection the KV
// pool holds an index layer as for QSA (qsa.go): its K plane keeps the index key of every position, one head of keyDim
// floats written by an ordinary KVStoreBatchedDecode in the pool's format. A query scores every visible key
// (OP_TOKEN_SELECT), marks the best tokens in a bit mask and attends to exactly those (OP_FLASH_ATTENTION_MASKED).
// Offsets are float offsets into the activation pool unless a field says otherwise.
const (
	// OP_CLAMPED_SQUARE_RELU: max(c*tanh(x/c), 0)^2 of the DimM*DimN values at OutOffset, in place. ScalarParam1 = c.
	OP_CLAMPED_SQUARE_RELU VMOpCode = 94
	// OP_STREAM_READ: RMSNorm of the weighted sum of the DimN=S streams [DimM=rows, S, DimK=H] at InAOffset, to rows
	// at OutOffset. InBOffset = [S] stream weights, AuxOffset = [H] norm gain (weights pool byte offsets, fp32),
	// ScalarParam1 = eps.
	OP_STREAM_READ VMOpCode = 95
	// OP_STREAM_WRITE: streams [DimM=rows, DimN=S, DimK=H] at OutOffset = mix * streams + w * block output at
	// InAOffset. InBOffset = [S, S] mix, AuxOffset = [S] weights w (weights pool byte offsets, fp32).
	OP_STREAM_WRITE VMOpCode = 96
	// OP_DELTA_PRODUCT: the recurrence of DeltaProduct over DimM sequences of DimN rows with DimK heads.
	OP_DELTA_PRODUCT VMOpCode = 97
	// OP_FLASH_ATTENTION_MASKED: attention of the queries [DimM=rows, DimN=heads, DimK=head dim] at InAOffset over the
	// positions marked in the token mask at IndexOffset. AuxOffset, InBOffset = K and V planes (float offsets in the KV
	// pool), OutOffset = result, ScalarParam1 = score scale, Pad[0] = K/V heads, Pad[1] = KV slots per head.
	OP_FLASH_ATTENTION_MASKED VMOpCode = 98
	// OP_TOKEN_SELECT: marks the Pad[0] visible tokens with the largest sum_h relu(<q_h, key>)*w_h per row, all of them
	// while there are no more. InAOffset = queries [DimM=rows, DimN=heads, DimK=key dim], InBOffset = head weights
	// [rows, heads], AuxOffset = the index layer's K plane (float offset in the KV pool), IndexOffset = score scratch
	// [TokenSelectRows, slots], OutOffset = mask [rows, TokenMaskWords] u32, Pad[1] = KV slots per head.
	OP_TOKEN_SELECT VMOpCode = 99
)

// Head sizes of the delta product: its state holds DELTA_PRODUCT_KEY x DELTA_PRODUCT_VALUE floats per head.
const (
	DELTA_PRODUCT_KEY   = 128 // width of a query or key head
	DELTA_PRODUCT_VALUE = 64  // width of a value head
)

const (
	// STREAM_WRITE_MAX is the largest stream count OP_STREAM_WRITE takes.
	STREAM_WRITE_MAX = 4
	// TOKEN_SELECT_MAX_HEADS is the largest head count OP_TOKEN_SELECT takes, one wave per head.
	TOKEN_SELECT_MAX_HEADS = 8
	// TOKEN_SELECT_MAX_QUERY is the largest heads * key dim OP_TOKEN_SELECT takes.
	TOKEN_SELECT_MAX_QUERY = 1024
	// FLASH_MASKED_HEAD_GROUP is the number of query heads of one K/V head that a group of OP_FLASH_ATTENTION_MASKED
	// serves at most; more query heads per K/V head have to be a multiple of it.
	FLASH_MASKED_HEAD_GROUP = 8
	// FLASH_MASKED_MAX_HEAD_DIM is the largest head dim OP_FLASH_ATTENTION_MASKED takes.
	FLASH_MASKED_MAX_HEAD_DIM = 256
)

// tokenSelectScores is the number of scores OP_TOKEN_SELECT keeps at a time: enough rows to keep a device busy at a
// million positions.
const tokenSelectScores = 32 << 20

// DeltaProduct describes OP_DELTA_PRODUCT: per head and token the state decays once, takes Updates delta-rule updates
// and is read by the query.
type DeltaProduct struct {
	// Mixed are rows of queries [heads, key] | keys [updates, heads, key] | values [updates, heads, value], Control rows
	// of decay logits [heads] | update-rate logits [updates, heads] | output gate [heads, value] (activation pool).
	Mixed, Control uint64
	// DecayBias and DecayScale are [heads], Norm is [heads, value] (weights pool byte offsets, fp32): decay =
	// exp(softplus(logit + bias) * scale).
	DecayBias, DecayScale, Norm uint64
	State                       uint64  // float offset in PlannedBuffers.DeltaNetState
	Heads, Updates              int     // heads and updates per token
	DecayMin                    float32 // lower bound of the log decay, 0 = none
	Eps                         float32 // eps of the output norm
}

// MixedDim is the width of a Mixed row.
func (d DeltaProduct) MixedDim() int {
	return d.Heads * (DELTA_PRODUCT_KEY + d.Updates*(DELTA_PRODUCT_KEY+DELTA_PRODUCT_VALUE))
}

// ControlDim is the width of a Control row.
func (d DeltaProduct) ControlDim() int { return d.Heads * (1 + d.Updates + DELTA_PRODUCT_VALUE) }

// StateFloats is the recurrent state of one sequence.
func (d DeltaProduct) StateFloats() int { return d.Heads * DELTA_PRODUCT_KEY * DELTA_PRODUCT_VALUE }

// TokenSelectRows is how many of rows rows OP_TOKEN_SELECT scores at a time over a cache of slots positions. Its
// scratch holds that many rows of scores.
func TokenSelectRows(rows, slots int) int {
	return min(rows, max(1, tokenSelectScores/max(slots, 1)))
}

// TokenMaskWords is the number of 32-bit words of one row's token mask for a cache of slots positions.
func TokenMaskWords(slots int) int { return (slots + 31) / 32 }

// ClampedSquareReLU appends OP_CLAMPED_SQUARE_RELU over rows*cols values.
func (b *ProgramBuilder) ClampedSquareReLU(offset uint64, rows, cols int, bound float32) *ProgramBuilder {
	if rows < 1 || cols < 1 || bound <= 0 {
		b.setErr(fmt.Errorf("ClampedSquareReLU: unsupported shape [%d, %d] / bound %g", rows, cols, bound))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_CLAMPED_SQUARE_RELU),
		OutOffset:    offset,
		DimM:         intconv.To[int32](rows),
		DimN:         intconv.To[int32](cols),
		ScalarParam1: bound,
	})
	return b
}

// StreamRead appends OP_STREAM_READ.
func (b *ProgramBuilder) StreamRead(streamsOffset, weightOffset, normOffset, outOffset uint64, rows, streams, hidden int, eps float32) *ProgramBuilder {
	if rows < 1 || streams < 1 || hidden < 1 {
		b.setErr(fmt.Errorf("StreamRead: unsupported shape [%d, %d, %d]", rows, streams, hidden))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_STREAM_READ),
		InAOffset:    streamsOffset,
		InBOffset:    weightOffset,
		AuxOffset:    normOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](rows),
		DimN:         intconv.To[int32](streams),
		DimK:         intconv.To[int32](hidden),
		ScalarParam1: eps,
	})
	return b
}

// StreamWrite appends OP_STREAM_WRITE.
func (b *ProgramBuilder) StreamWrite(blockOutOffset, mixOffset, weightOffset, streamsOffset uint64, rows, streams, hidden int) *ProgramBuilder {
	if rows < 1 || streams < 1 || streams > STREAM_WRITE_MAX || hidden < 1 {
		b.setErr(fmt.Errorf("StreamWrite: unsupported shape [%d, %d, %d], at most %d streams", rows, streams, hidden, STREAM_WRITE_MAX))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_STREAM_WRITE),
		InAOffset: blockOutOffset,
		InBOffset: mixOffset,
		AuxOffset: weightOffset,
		OutOffset: streamsOffset,
		DimM:      intconv.To[int32](rows),
		DimN:      int32(streams),
		DimK:      intconv.To[int32](hidden),
	})
	return b
}

// DeltaProduct appends OP_DELTA_PRODUCT; the rows [heads*value] go to outOffset.
func (b *ProgramBuilder) DeltaProduct(outOffset uint64, seqs, rowsPerSeq int, d DeltaProduct) *ProgramBuilder {
	if seqs < 1 || rowsPerSeq < 1 || d.Heads < 1 || d.Updates < 1 {
		b.setErr(fmt.Errorf("DeltaProduct: unsupported shape (%d sequences of %d rows, %d heads, %d updates)", seqs, rowsPerSeq, d.Heads, d.Updates))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_DELTA_PRODUCT),
		InAOffset:    d.Mixed,
		InBOffset:    d.Control,
		AuxOffset:    d.DecayBias,
		IndexOffset:  d.DecayScale,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](seqs),
		DimN:         intconv.To[int32](rowsPerSeq),
		DimK:         intconv.To[int32](d.Heads),
		ScalarParam1: d.DecayMin,
		ScalarParam2: d.Eps,
		Pad:          [8]uint32{intconv.To[uint32](d.Updates), lo32(d.State), hi32(d.State), lo32(d.Norm), hi32(d.Norm)},
	})
	return b
}

// TokenSelect appends OP_TOKEN_SELECT; indexKOffset is the K plane of the index layer in the KV pool, the scores are
// [TokenSelectRows, slots], the mask [rows, TokenMaskWords] u32. slots is the slot count the KV pool is laid out for.
func (b *ProgramBuilder) TokenSelect(queryOffset, headWeightOffset, indexKOffset, scoresOffset, maskOffset uint64, rows, heads, keyDim, topTokens, slots int) *ProgramBuilder {
	if rows < 1 || topTokens < 1 || slots < 1 || heads < 1 || heads > TOKEN_SELECT_MAX_HEADS || keyDim < 32 || keyDim%32 != 0 || heads*keyDim > TOKEN_SELECT_MAX_QUERY {
		b.setErr(fmt.Errorf("TokenSelect: unsupported geometry (%d rows, %d heads of %d, %d of %d tokens)", rows, heads, keyDim, topTokens, slots))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:      uint32(OP_TOKEN_SELECT),
		InAOffset:   queryOffset,
		InBOffset:   headWeightOffset,
		AuxOffset:   indexKOffset,
		IndexOffset: scoresOffset,
		OutOffset:   maskOffset,
		DimM:        intconv.To[int32](rows),
		DimN:        int32(heads),
		DimK:        intconv.To[int32](keyDim),
		Pad:         [8]uint32{intconv.To[uint32](topTokens), intconv.To[uint32](slots)},
	})
	return b
}

// FlashAttentionMasked appends OP_FLASH_ATTENTION_MASKED: attention over the tokens the mask of TokenSelect marks.
// slots is the slot count the KV pool is laid out for.
func (b *ProgramBuilder) FlashAttentionMasked(qOffset, kCacheOffset, vCacheOffset, maskOffset, attnOutOffset uint64, rows, nHeads, nKVHeads, headDim, slots int, scale float32) *ProgramBuilder {
	if rows < 1 || slots < 1 || nKVHeads < 1 || nHeads < 1 || nHeads%nKVHeads != 0 || headDim < 32 || headDim%32 != 0 || headDim > FLASH_MASKED_MAX_HEAD_DIM ||
		(nHeads/nKVHeads > FLASH_MASKED_HEAD_GROUP && nHeads/nKVHeads%FLASH_MASKED_HEAD_GROUP != 0) {
		b.setErr(fmt.Errorf("FlashAttentionMasked: unsupported geometry (%d rows, %d heads on %d K/V heads of %d, %d slots)", rows, nHeads, nKVHeads, headDim, slots))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_FLASH_ATTENTION_MASKED),
		InAOffset:    qOffset,
		AuxOffset:    kCacheOffset,
		InBOffset:    vCacheOffset,
		IndexOffset:  maskOffset,
		OutOffset:    attnOutOffset,
		DimM:         intconv.To[int32](rows),
		DimN:         intconv.To[int32](nHeads),
		DimK:         int32(headDim),
		ScalarParam1: scale,
		Pad:          [8]uint32{intconv.To[uint32](nKVHeads), intconv.To[uint32](slots)},
	})
	return b
}
