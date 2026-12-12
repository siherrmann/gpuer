// Package depguard holds the one test that keeps gpuer's dependency direction:
// the module must not depend on modelrunner or on any other module of the
// workspace. The allowed direction is
//
//	gpuer  <-  modelrunner  <-  trainer, coder, miner, ...
//
// so a change that reaches for a sibling module has to move the code it needs
// into gpuer instead. Two checks cover it: TestDepguardSources parses every
// .go file of the module (all build tags, all GOOS variants, tests included)
// and rejects a foreign siherrmann import, and TestDepguardGoList resolves the
// package closure of `go list -deps -test ./...` for linux, windows and darwin
// and rejects a foreign siherrmann package in it.
package depguard
