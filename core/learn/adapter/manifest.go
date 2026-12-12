package adapter

import (
	"fmt"
	"strings"
	"time"
)

// Role of the Brain's adapter slots: the only producer is the learning cycle, one adapter per principal.
const rolePrincipal = "principal:" // adapter of one principal (a person "user:<id>" or a group "group:<id>"), trained from real content and usage only

// PrincipalRole is the role name of a principal's adapter ("principal:user:alice", "principal:group:acme").
func PrincipalRole(pid string) string { return rolePrincipal + pid }

// RolePrincipal extracts the principal id of a "principal:<id>" role. The id has
// to name someone: "principal:user:" and "principal:group:" are not slots.
func RolePrincipal(role string) (string, bool) {
	p, ok := strings.CutPrefix(role, rolePrincipal)
	if !ok {
		return p, false
	}
	for _, kind := range []string{"user:", "group:"} {
		if id, found := strings.CutPrefix(p, kind); found && id != "" {
			return p, true
		}
	}
	return p, false
}

// ValidRole reports whether role names a slot.
func ValidRole(role string) bool {
	_, ok := RolePrincipal(role)
	return ok
}

// Status of an adapter checkpoint in the registry.
const (
	StatusCandidate  = "candidate"   // trained, not yet gated
	StatusPromoted   = "promoted"    // passed the gate and was made active
	StatusRejected   = "rejected"    // failed the gate (kept for the record, never active)
	StatusRolledBack = "rolled-back" // was active, then replaced by an earlier checkpoint
)

// TrainInfo records how an adapter was trained.
type TrainInfo struct {
	Examples   int     `json:"examples"`
	Epochs     int     `json:"epochs"`
	Batch      int     `json:"batch"`
	Steps      int     `json:"steps"`
	LR         float64 `json:"lr"`
	FinalLoss  float64 `json:"finalLoss"`
	Seconds    float64 `json:"seconds"`
	TokPerSec  float64 `json:"trainedTokPerSec,omitempty"`
	TrainerCmd string  `json:"trainerCmd,omitempty"`
}

// Manifest is the sidecar of an adapter checkpoint: what it is for, what it was trained on and how it was gated.
type Manifest struct {
	ID               string         `json:"id"`
	Role             string         `json:"role"`
	Status           string         `json:"status"`
	Created          time.Time      `json:"created"`
	ModelFingerprint string         `json:"modelFingerprint"`
	ModelName        string         `json:"modelName,omitempty"`
	Rank             int            `json:"rank"`
	Alpha            float64        `json:"alpha"`
	Targets          []string       `json:"targets"`
	MinLayer         int            `json:"minLayer"`
	TrainDataHash    string         `json:"trainDataHash"`
	Kinds            map[string]int `json:"kinds,omitempty"`
	Train            TrainInfo      `json:"train"`
	Parent           string         `json:"parent,omitempty"`
	// Eval is the gate report (suites, gain, regression) as recorded by the gate; free-form JSON so the report can grow.
	Eval   map[string]any `json:"eval,omitempty"`
	Reason string         `json:"reason,omitempty"`
	// Principal is the principal the adapter belongs to (role "principal:<id>"); it is only ever loaded for requests acting as it.
	Principal string `json:"principal,omitempty"`
	// ParentVersions records the adapter versions this one was trained on top of or stacks with (role -> checkpoint id): the previous version of the same principal.
	ParentVersions map[string]string `json:"parentVersions,omitempty"`
	// Epoch is the write epoch of the principal's store up to which the training data was taken (rollback to an earlier epoch
	// invalidates adapters trained beyond it); Anchor is the id of the first approved version (cumulative drift is measured against it).
	Epoch  uint64 `json:"epoch,omitempty"`
	Anchor string `json:"anchor,omitempty"`
	// Gate is the real-data monitor report of the promotion decision (principal adapters).
	Gate map[string]any `json:"gate,omitempty"`
	// Contributors are the member ids whose content was in the training set (members with the training flag).
	Contributors []uint32 `json:"contributors,omitempty"`
}

// Validate checks a manifest against the model it is about to be used with.
func (m Manifest) Validate(modelFP string) error {
	if !ValidRole(m.Role) {
		return fmt.Errorf("adapter %s: invalid role %q", m.ID, m.Role)
	}
	if m.ModelFingerprint != "" && modelFP != "" && m.ModelFingerprint != modelFP {
		return fmt.Errorf("adapter %s was trained for model %s, this is %s", m.ID, m.ModelFingerprint, modelFP)
	}
	return nil
}
