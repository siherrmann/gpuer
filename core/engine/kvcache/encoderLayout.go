package kvcache

import "github.com/siherrmann/gpuer/backend"

// EncoderWeightsLayout is the bidirectional-encoder counterpart to
// TransformerWeightsLayout: a single BERT/DeBERTa-family block (attention
// LayerNorm + GELU FFN, not RMSNorm + SwiGLU) with biases everywhere BERT
// has them, no RoPE, no sliding window, and -- unlike the decoder side -- no
// KV-cache-related fields at all, since embedding/ranking/extraction models
// run one forward pass per input rather than an autoregressive decode loop.
// Deliberately a separate type rather than a mode inside TransformerWeightsLayout:
// the two block shapes share almost no fields once bias offsets and
// LayerNorm's weight+bias pair (vs. RMSNorm's weight-only) are accounted
// for, so reusing one struct would mean most fields going unused on either
// side. See gpuer AGENTS.md §6 and the modelrunner/modalities/encoder
// package doc for the broader plan this fits into.
type EncoderWeightsLayout struct {
	HiddenDim       int
	NumHeads        int
	HeadDim         int
	IntermediateDim int

	WqOffset     int64
	WqBiasOffset int64
	WkOffset     int64
	WkBiasOffset int64
	WvOffset     int64
	WvBiasOffset int64
	WoOffset     int64
	WoBiasOffset int64

	// AttnOutputNorm is BERT's "attention.output.LayerNorm" -- applied to
	// (attention output + residual), not a pre-attention norm like the
	// decoder side's InputRMSNormOffset.
	AttnOutputNormWeightOffset int64
	AttnOutputNormBiasOffset   int64

	FFNIntermediateOffset     int64
	FFNIntermediateBiasOffset int64
	FFNDownOffset             int64
	FFNDownBiasOffset         int64

	// FFNOutputNorm is BERT's "output.LayerNorm" -- applied to (FFN output +
	// residual), the last op in the block.
	FFNOutputNormWeightOffset int64
	FFNOutputNormBiasOffset   int64

	TotalBytes int64

	WqQuant              backend.QuantType
	WkQuant              backend.QuantType
	WvQuant              backend.QuantType
	WoQuant              backend.QuantType
	FFNIntermediateQuant backend.QuantType
	FFNDownQuant         backend.QuantType

	LayerNormEPS float32
}

// NewEncoderWeightsLayout is the weight layout of one encoder block of these
// dimensions, with the epsilon the BERT and DeBERTa configurations default to.
func NewEncoderWeightsLayout(hiddenDim, intermediateDim, numHeads, headDim int) EncoderWeightsLayout {
	return EncoderWeightsLayout{
		HiddenDim:       hiddenDim,
		IntermediateDim: intermediateDim,
		NumHeads:        numHeads,
		HeadDim:         headDim,
		LayerNormEPS:    1e-12,
	}
}

// EmbeddingWeightsLayout is the top-level (non-per-layer) weight section of
// a bidirectional encoder: token/position/token-type embedding tables, the
// embedding LayerNorm applied to their sum, and the optional BERT-style
// pooler (dense+tanh over the [CLS] position). VocabSize/MaxPositionEmbeddings/
// TypeVocabSize name the embedding tables' shapes rather than duplicating
// formats.ModelConfig's VocabularySize/ContextLength/TypeVocabSize, since a
// layout type should be self-describing without its caller re-deriving
// tensor sizes from a second struct.
type EmbeddingWeightsLayout struct {
	HiddenDim             int
	VocabSize             int
	MaxPositionEmbeddings int
	TypeVocabSize         int

	WordEmbdOffset      int64
	PositionEmbdOffset  int64
	TokenTypeEmbdOffset int64

	EmbdNormWeightOffset int64
	EmbdNormBiasOffset   int64

	// PoolerDenseOffset/PoolerDenseBiasOffset are -1 when the checkpoint has
	// no pooler (common for pure embedding models, which pool via mean- or
	// CLS-token selection over the last hidden state instead -- see the
	// encoder package's pooling primitives).
	PoolerDenseWeightOffset int64
	PoolerDenseBiasOffset   int64

	// RelEmbeddings* are DeBERTa-v2/v3's disentangled-attention fields: one
	// relative-position embedding table (2*PositionBuckets rows) shared by
	// every layer, or -1 when this checkpoint doesn't use relative
	// attention (plain BERT). RelEmbdNormWeightOffset/BiasOffset are -1
	// when the checkpoint's norm_rel_ebd doesn't include "layer_norm" (the
	// table is used as-is). See modelrunner/modalities/encoder/disentangled.go.
	RelEmbeddingsOffset     int64
	RelEmbdNormWeightOffset int64
	RelEmbdNormBiasOffset   int64
	PositionBuckets         int

	TotalBytes int64

	WordEmbdQuant      backend.QuantType
	PoolerDenseQuant   backend.QuantType
	RelEmbeddingsQuant backend.QuantType

	LayerNormEPS float32
}

func NewEmbeddingWeightsLayout(hiddenDim, vocabSize, maxPositionEmbeddings, typeVocabSize int) EmbeddingWeightsLayout {
	return EmbeddingWeightsLayout{
		HiddenDim:               hiddenDim,
		VocabSize:               vocabSize,
		MaxPositionEmbeddings:   maxPositionEmbeddings,
		TypeVocabSize:           typeVocabSize,
		PoolerDenseWeightOffset: -1,
		PoolerDenseBiasOffset:   -1,
		RelEmbeddingsOffset:     -1,
		RelEmbdNormWeightOffset: -1,
		RelEmbdNormBiasOffset:   -1,
		LayerNormEPS:            1e-12,
	}
}
