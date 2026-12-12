// Package draftindex is the disk-backed draft index of storage-as-compute: it
// proposes multi-token continuations of the text a model is decoding from text
// seen before (the prompt, earlier traffic, static corpora), and the model
// verifies them losslessly. The index never decides an output token.
//
// Tiers: a per-session and per-tenant hot tier in RAM (suffix automaton + a
// position chain over the most recent tokens), and a cold tier of immutable
// suffix-array segments over token streams persisted through storage/seglog,
// merged LSM-style. A query asks every tier and combines the counts.
package draftindex

// Sep separates documents inside a token stream. A match never extends across it
// and a continuation never reads past it. Real token ids are always below Sep.
const Sep uint32 = 0xFFFFFFFF
