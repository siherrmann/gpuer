package gate

// ClozeScores are the per-item results of one stack on a frozen set.
type ClozeScores struct {
	Loss   []float64 `json:"loss"`   // mean nats per target token, per item
	Tokens []float64 `json:"tokens"` // target tokens per item
	Exact  []bool    `json:"exact"`  // every target token ranked first (exact reconstruction)
}

// ClaimKind names the type of a claim.
type ClaimKind string

const (
	ClaimQuote    ClaimKind = "quote"
	ClaimNumber   ClaimKind = "number"
	ClaimName     ClaimKind = "name"
	ClaimSentence ClaimKind = "sentence"
)

// Claim is one checkable statement of an answer.
type Claim struct {
	Kind      ClaimKind `json:"kind"`
	Text      string    `json:"text"`
	Supported bool      `json:"supported"`
}

// Ground is the result of checking one answer.
type Ground struct {
	Claims    []Claim `json:"claims,omitempty"`
	N         int     `json:"n"`
	Supported int     `json:"supported"`
}

// Rate is Supported/N (1 when the answer made no checkable claim: nothing was invented).
func (g Ground) Rate() float64 {
	if g.N == 0 {
		return 1
	}
	return float64(g.Supported) / float64(g.N)
}
