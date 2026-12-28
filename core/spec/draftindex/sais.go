package draftindex

import "github.com/siherrmann/gpuer/core/intconv"

// SA-IS (Nong, Zhang & Chan): linear-time suffix array construction.

// BuildSuffixArray returns the suffix array of text (length n, n entries): the
// start offsets of all suffixes in lexicographic order, where a suffix that is a
// proper prefix of another sorts first. Tokens may be any uint32 below Sep; they
// are first ranked to a dense order-preserving alphabet.
func BuildSuffixArray(text []uint32) []uint32 {
	n := len(text)
	if n == 0 {
		return nil
	}
	s, k := rankAlphabet(text)
	sa := make([]int32, n+1)
	saisRec(s, sa, k)
	out := make([]uint32, n)
	for i := 1; i <= n; i++ { // sa[0] is the sentinel suffix
		out[i-1] = intconv.Wrap[uint32](sa[i])
	}
	return out
}

// rankAlphabet maps tokens to 1..K-1 preserving order and appends the sentinel 0.
func rankAlphabet(text []uint32) ([]int32, int) {
	n := len(text)
	var mx uint32
	hasSep := false
	for _, t := range text {
		if t == Sep {
			hasSep = true
		} else if t > mx {
			mx = t
		}
	}
	s := make([]int32, n+1)
	if mx < 1<<24 {
		tbl := make([]int32, mx+1)
		for _, t := range text {
			if t != Sep {
				tbl[t] = 1
			}
		}
		var r int32
		for i := range tbl {
			if tbl[i] != 0 {
				r++
				tbl[i] = r
			}
		}
		for i, t := range text {
			if t == Sep {
				s[i] = r + 1
			} else {
				s[i] = tbl[t]
			}
		}
		k := int(r) + 1
		if hasSep {
			k++
		}
		return s, k
	}
	uniq := map[uint32]struct{}{}
	for _, t := range text {
		if t != Sep {
			uniq[t] = struct{}{}
		}
	}
	keys := make([]uint32, 0, len(uniq))
	for t := range uniq {
		keys = append(keys, t)
	}
	sortU32(keys)
	rk := make(map[uint32]int32, len(keys))
	for i, t := range keys {
		rk[t] = int32(i + 1)
	}
	for i, t := range text {
		if t == Sep {
			s[i] = intconv.To[int32](len(keys) + 1)
		} else {
			s[i] = rk[t]
		}
	}
	k := len(keys) + 1
	if hasSep {
		k++
	}
	return s, k
}

func sortU32(a []uint32) {
	// radix sort, 4 passes of 8 bits
	tmp := make([]uint32, len(a))
	for shift := uint(0); shift < 32; shift += 8 {
		var cnt [257]int
		for _, v := range a {
			cnt[((v>>shift)&0xff)+1]++
		}
		for i := 1; i < 257; i++ {
			cnt[i] += cnt[i-1]
		}
		for _, v := range a {
			b := (v >> shift) & 0xff
			tmp[cnt[b]] = v
			cnt[b]++
		}
		a, tmp = tmp, a
	}
}

// saisRec computes the suffix array of s (alphabet 0..k-1) into sa. s must end
// with a unique smallest symbol 0.
func saisRec(s []int32, sa []int32, k int) {
	n := len(s)
	if n == 1 {
		sa[0] = 0
		return
	}
	t := make([]bool, n) // true = S-type
	t[n-1] = true
	for i := n - 2; i >= 0; i-- {
		t[i] = s[i] < s[i+1] || (s[i] == s[i+1] && t[i+1])
	}
	isLMS := func(i int) bool { return i > 0 && t[i] && !t[i-1] }
	bkt := make([]int32, k)
	buckets := func(end bool) {
		for i := range bkt {
			bkt[i] = 0
		}
		for _, c := range s {
			bkt[c]++
		}
		var sum int32
		for i := 0; i < k; i++ {
			sum += bkt[i]
			if end {
				bkt[i] = sum
			} else {
				bkt[i] = sum - bkt[i]
			}
		}
	}
	induce := func() {
		buckets(false)
		for i := 0; i < n; i++ {
			j := sa[i] - 1
			if sa[i] > 0 && !t[j] {
				sa[bkt[s[j]]] = j
				bkt[s[j]]++
			}
		}
		buckets(true)
		for i := n - 1; i >= 0; i-- {
			j := sa[i] - 1
			if sa[i] > 0 && t[j] {
				bkt[s[j]]--
				sa[bkt[s[j]]] = j
			}
		}
	}
	// Step 1: sort LMS substrings.
	for i := range sa {
		sa[i] = -1
	}
	buckets(true)
	n1 := 0
	for i := 1; i < n; i++ {
		if isLMS(i) {
			bkt[s[i]]--
			sa[bkt[s[i]]] = int32(i)
			n1++
		}
	}
	induce()
	// Compact sorted LMS substrings.
	m := 0
	for i := 0; i < n; i++ {
		if isLMS(int(sa[i])) {
			sa[m] = sa[i]
			m++
		}
	}
	// Name them.
	nm := make([]int32, n)
	for i := range nm {
		nm[i] = -1
	}
	name := int32(0)
	prev := -1
	for i := 0; i < n1; i++ {
		pos := int(sa[i])
		diff := false
		for d := 0; ; d++ {
			if prev == -1 || s[pos+d] != s[prev+d] || t[pos+d] != t[prev+d] {
				diff = true
				break
			}
			if d > 0 && (isLMS(pos+d) || isLMS(prev+d)) {
				break
			}
		}
		if diff {
			name++
			prev = pos
		}
		nm[pos] = name - 1
	}
	s1 := make([]int32, 0, n1)
	p1 := make([]int32, 0, n1)
	for i := 0; i < n; i++ {
		if nm[i] >= 0 {
			s1 = append(s1, nm[i])
			p1 = append(p1, int32(i))
		}
	}
	sa1 := make([]int32, n1)
	if int(name) < n1 {
		saisRec(s1, sa1, int(name))
	} else {
		for i, v := range s1 {
			sa1[v] = int32(i)
		}
	}
	// Step 3: induce from the sorted LMS suffixes.
	for i := range sa {
		sa[i] = -1
	}
	buckets(true)
	for i := n1 - 1; i >= 0; i-- {
		j := p1[sa1[i]]
		bkt[s[j]]--
		sa[bkt[s[j]]] = j
	}
	induce()
}
