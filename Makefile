.PHONY: build test test-shaders test-bench bench cover cover-html lint vuln fmt vet tidy example fuzz check clean

# Mirrors .github/workflows/coverage.yml's "go build -v ./..." step.
build:
	go build -v ./...

# The non-shader suite: everything runnable without real Metal hardware
# (backend, core/engine, platform/cpu, platform/mock, and the mocked-syscall
# cuda/rocm suites). Mirrors the CI coverage job exactly.
test:
	go test -v $$(go list ./... | grep -Ev 'gpuer/tests/(shaders|bench)$$')

# Real Metal hardware only (Apple Silicon). Not run in CI -- see
# .github/workflows/coverage.yml's comment on why.
test-shaders:
	go test -timeout 60m ./tests/shaders/...

# The benchmark package compiles and its one test (the driver-cycle leak test) runs.
test-bench:
	go test -count=1 -timeout 300s ./tests/bench/...

# Real benchmarks (need a GPU backend). See tests/bench/README.md.
bench:
	go test -run xxx -bench . -timeout 600s ./tests/bench/...

# Coverage profile for the same package set CI measures, with the per-package
# breakdown recomputed from the profile itself (same bytes CI reports on)
# rather than read off go test's inline percentages -- so there is exactly one
# coverage number per package, not two that can disagree.
cover:
	go test -coverprofile=coverage.out $$(go list ./... | grep -Ev 'gpuer/tests/(shaders|bench)$$') | sed 's/[[:space:]]*coverage:.*//'
	grep -v '/mocks/' coverage.out > coverage.out.tmp && mv coverage.out.tmp coverage.out
	@echo
	@echo "per-package coverage (generated code excluded, as CI reports it):"
	@awk 'NR>1 { \
		split($$1, a, ":"); n = split(a[1], p, "/"); dir = ""; \
		for (i = 1; i < n; i++) dir = dir (i > 1 ? "/" : "") p[i]; \
		tot[dir] += $$2; if ($$3 > 0) hit[dir] += $$2 } \
		END { for (d in tot) printf "  %-52s %6.1f%%\n", d, 100 * hit[d] / tot[d] }' coverage.out | sort
	@echo
	@go tool cover -func=coverage.out | tail -1

# Same profile as an HTML report you can open in a browser.
cover-html: cover
	go tool cover -html=coverage.out -o coverage.html

# golangci-lint with .golangci.yml; go run pins the version, so nothing has to be installed.
lint:
	go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v2.16.0 run ./...

# Known vulnerabilities of the dependencies and the Go version that the code reaches.
vuln:
	go run golang.org/x/vuln/cmd/govulncheck@v1.11.0 ./...

# go vet for this machine and for the other two systems the *_linux.go,
# *_windows.go and *_other.go files are written for.
vet:
	go vet ./...
	GOOS=linux go vet ./...
	GOOS=windows go vet ./...

# Every fuzz target for FUZZTIME, one at a time.
FUZZTIME ?= 30s
fuzz:
	@for dir in $$(grep -rl --include='*_test.go' '^func Fuzz' . | xargs -n1 dirname | sort -u); do \
		for f in $$(grep -ho '^func Fuzz[A-Za-z0-9_]*' $$dir/*_test.go | cut -c6-); do \
			go test -run '^NONE$$' -fuzz "^$$f$$" -fuzztime $(FUZZTIME) $$dir || exit 1; \
		done; \
	done

# Everything AGENTS.md asks before finishing. test-shaders needs a real GPU and
# runs on its own.
check:
	test -z "$$(gofmt -l .)" || { gofmt -l .; exit 1; }
	$(MAKE) vet lint test

fmt:
	gofmt -l .

tidy:
	go mod tidy

# Compiles the getting-started example the same way CI does (see
# example/rmsnorm/main.go's own doc comment).
example:
	go run ./example/rmsnorm

clean:
	rm -f coverage.out coverage.out.tmp coverage.html
