package depguard

import (
	"bufio"
	"bytes"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
)

const (
	self   = "github.com/siherrmann/gpuer"
	prefix = "github.com/siherrmann/"
)

// foreign reports whether an import path belongs to another siherrmann module
// (or to a sibling workspace module without the github prefix, e.g. "miner").
func foreign(p string) bool {
	if p == self || strings.HasPrefix(p, self+"/") {
		return false
	}
	if strings.HasPrefix(p, prefix) {
		return true
	}
	first := p
	if i := strings.IndexByte(p, '/'); i >= 0 {
		first = p[:i]
	}
	switch first {
	case "modelrunner", "trainer", "coder", "miner", "archer", "browser",
		"designer", "graphWriter", "toolWriter", "grapher":
		return true
	}
	return false
}

// moduleRoot returns the gpuer module directory (parent of this package).
func moduleRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Dir(wd)
	b, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("go.mod not found next to depguard: %v", err)
	}
	if !bytes.Contains(b, []byte("module "+self+"\n")) && !bytes.Contains(b, []byte("module "+self+"\r\n")) {
		t.Fatalf("%s/go.mod is not module %s", root, self)
	}
	return root
}

func TestDepguardGoMod(t *testing.T) {
	root := moduleRoot(t)
	f, err := os.Open(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "module ") || strings.HasPrefix(line, "//") {
			continue
		}
		for _, w := range strings.Fields(line) {
			if foreign(strings.Trim(w, "()")) {
				t.Errorf("go.mod:%d references another workspace module: %s", n, line)
			}
		}
		if strings.HasPrefix(line, "replace") && strings.Contains(line, "=>") && strings.Contains(line, "../") {
			t.Errorf("go.mod:%d replace onto a sibling directory: %s", n, line)
		}
	}
}

func TestDepguardSources(t *testing.T) {
	root := moduleRoot(t)
	fset := token.NewFileSet()
	var bad []string
	files := 0
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			n := d.Name()
			if p != root && (strings.HasPrefix(n, ".") || n == "testdata" || n == "vendor") {
				return filepath.SkipDir
			}
			if p != root {
				if _, err := os.Stat(filepath.Join(p, "go.mod")); err == nil {
					return filepath.SkipDir // nested module, not part of gpuer
				}
			}
			return nil
		}
		if !strings.HasSuffix(p, ".go") {
			return nil
		}
		files++
		f, err := parser.ParseFile(fset, p, nil, parser.ImportsOnly)
		if err != nil {
			t.Errorf("parse %s: %v", p, err)
			return nil
		}
		for _, im := range f.Imports {
			ip, _ := strconv.Unquote(im.Path.Value)
			if foreign(ip) {
				rel, _ := filepath.Rel(root, p)
				bad = append(bad, filepath.ToSlash(rel)+": "+ip)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if files == 0 {
		t.Fatal("no .go files found")
	}
	sort.Strings(bad)
	for _, b := range bad {
		t.Errorf("forbidden import: %s", b)
	}
}

func goTool() string {
	if p, err := exec.LookPath("go"); err == nil {
		return p
	}
	exe := "go"
	if runtime.GOOS == "windows" {
		exe = "go.exe"
	}
	return filepath.Join(runtime.GOROOT(), "bin", exe)
}

func TestDepguardGoList(t *testing.T) {
	root := moduleRoot(t)
	for _, goos := range []string{"linux", "windows", "darwin"} {
		t.Run(goos, func(t *testing.T) {
			cmd := exec.Command(goTool(), "list", "-e", "-deps", "-test", "-buildvcs=false",
				"-f", "{{.ImportPath}}", "./...")
			cmd.Dir = root
			cmd.Env = append(os.Environ(), "GOOS="+goos, "GOARCH=amd64", "CGO_ENABLED=0")
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			out, err := cmd.Output()
			if err != nil {
				t.Fatalf("go list: %v\n%s", err, stderr.String())
			}
			seen := map[string]bool{}
			for _, l := range strings.Split(string(out), "\n") {
				l = strings.TrimSpace(l)
				// test variants look like "pkg [pkg.test]"; keep the package part
				if i := strings.IndexByte(l, ' '); i >= 0 {
					l = l[:i]
				}
				// generated test mains ("pkg.test") and external test packages ("pkg_test") belong to the own module
				l = strings.TrimSuffix(strings.TrimSuffix(l, ".test"), "_test")
				if l != "" && foreign(l) && !seen[l] {
					seen[l] = true
					t.Errorf("gpuer depends on %s (GOOS=%s)", l, goos)
				}
			}
		})
	}
}
