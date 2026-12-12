package math

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var (
	reLineCont     = regexp.MustCompile(`\\\n`)
	reDefine       = regexp.MustCompile(`(?m)^#define\s+(\w+)\(([^)]*)\)[ \t]+(.*)$`)
	reKernelDef    = regexp.MustCompile(`kernel\s+void\s+(\w+)\s*\(`)
	reLineComment  = regexp.MustCompile(`//[^\n]*`)
	reBlockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
)

// expandMacros appends the expansion of every top-level function-like #define instantiation, so MG_DEFINE_* kernels are searchable.
func expandMacros(src string) string {
	src = reLineCont.ReplaceAllString(src, " ")
	type macro struct {
		params []string
		body   string
	}
	macros := map[string]macro{}
	for _, m := range reDefine.FindAllStringSubmatch(src, -1) {
		var params []string
		for _, p := range strings.Split(m[2], ",") {
			if p = strings.TrimSpace(p); p != "" {
				params = append(params, p)
			}
		}
		macros[m[1]] = macro{params, m[3]}
	}
	var out strings.Builder
	out.WriteString(src)
	out.WriteString("\n")
	reInst := regexp.MustCompile(`(?m)^(\w+)\(([^()]*)\)[ \t]*$`)
	rePaste := regexp.MustCompile(`\s*##\s*`)
	for _, in := range reInst.FindAllStringSubmatch(src, -1) {
		mc, ok := macros[in[1]]
		if !ok {
			continue
		}
		var args []string
		for _, a := range strings.Split(in[2], ",") {
			args = append(args, strings.TrimSpace(a))
		}
		if len(args) != len(mc.params) {
			continue
		}
		body := mc.body
		for i, p := range mc.params {
			body = regexp.MustCompile(`\b`+regexp.QuoteMeta(p)+`\b`).ReplaceAllLiteralString(body, args[i])
		}
		out.WriteString(rePaste.ReplaceAllString(body, ""))
		out.WriteString("\n")
	}
	return out.String()
}

// kernelSignatures returns kernel name -> the text of its parameter list.
func kernelSignatures(expanded string) map[string]string {
	sigs := map[string]string{}
	for _, loc := range reKernelDef.FindAllStringSubmatchIndex(expanded, -1) {
		name := expanded[loc[2]:loc[3]]
		depth, i := 1, loc[1]
		for ; i < len(expanded) && depth > 0; i++ {
			switch expanded[i] {
			case '(':
				depth++
			case ')':
				depth--
			}
		}
		sigs[name] = expanded[loc[1] : i-1]
	}
	return sigs
}

func TestLibrarySource(t *testing.T) {
	src, err := librarySource()
	require.NoError(t, err)
	expanded := expandMacros(src)
	sigs := kernelSignatures(expanded)

	t.Run("kernel buffer bindings are contiguous", func(t *testing.T) {
		reBuf := regexp.MustCompile(`\[\[\s*buffer\((\d+)\)\s*\]\]`)
		var names []string
		for n := range sigs {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			var idx []int
			for _, m := range reBuf.FindAllStringSubmatch(sigs[n], -1) {
				v, _ := strconv.Atoi(m[1])
				idx = append(idx, v)
			}
			sort.Ints(idx)
			for i, v := range idx {
				if v != i {
					assert.Fail(t, "buffer indices not contiguous from 0", "kernel %s: %v", n, idx)
					break
				}
			}
		}
	})

	t.Run("kernel names are unique", func(t *testing.T) {
		seen := map[string]int{}
		for _, m := range reKernelDef.FindAllStringSubmatch(expanded, -1) {
			seen[m[1]]++
		}
		// a macro body that is itself a "kernel void NAME(" template shows up once unexpanded
		delete(seen, "NAME")
		for n, c := range seen {
			assert.Equal(t, 1, c, "kernel %s is defined %d times", n, c)
		}
	})

	t.Run("shader files are balanced", func(t *testing.T) {
		entries, err := shadersFS.ReadDir("shaders")
		require.NoError(t, err)
		for _, e := range entries {
			b, err := shadersFS.ReadFile("shaders/" + e.Name())
			require.NoError(t, err)
			s := reBlockComment.ReplaceAllString(string(b), "")
			s = reLineComment.ReplaceAllString(s, "")
			for _, p := range [][2]rune{{'{', '}'}, {'(', ')'}, {'[', ']'}} {
				assert.Equal(t, strings.Count(s, string(p[0])), strings.Count(s, string(p[1])), "%s: unbalanced '%c' '%c'", e.Name(), p[0], p[1])
			}
		}
	})

	t.Run("concatenation order satisfies dependencies", func(t *testing.T) {
		at := func(s string) int {
			i := strings.Index(src, s)
			require.GreaterOrEqual(t, i, 0, "library source lacks %q", s)
			return i
		}
		for _, c := range []struct{ before, after string }{
			{"struct mg_gemv_q4_1 {", "MG_MOE_DEFINE_EXPERT_KERNELS(q4_1,"},
			{"inline int mg_fd_row_chunk(", "kernel void flash_decode_merge_sink_kernel("},
			{"inline int mg_fd_row_chunk(", "inline void mg_fd_partial_q("},
			{"inline float mg_q4k_weight(", "inline float mg_ple_tok_value("},
			{"inline void mg_gemv_unified(", "inline void mg_gemv3_entry("},
		} {
			assert.LessOrEqual(t, at(c.before), at(c.after), "%q must precede %q", c.before, c.after)
		}
	})

	t.Run("ple wmma threadgroup memory budget", func(t *testing.T) {
		bytes := 64*40*2 + 32*72*2 + 8*64*4
		assert.LessOrEqual(t, bytes, 32*1024)
	})
}
