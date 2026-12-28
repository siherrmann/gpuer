// Package membytes views Go values as their raw bytes, for copies to and from a device, and raw bytes as values.
package membytes

import "unsafe"

// Of returns the memory of s as bytes. The view shares the memory of s; T must hold no pointers.
func Of[T any](s []T) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*int(unsafe.Sizeof(s[0]))) // #nosec G103 -- the view covers exactly the elements of s
}

// OfValue returns the memory of *v as bytes. T must hold no pointers.
func OfValue[T any](v *T) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(v)), unsafe.Sizeof(*v)) // #nosec G103 -- the view covers exactly *v
}

// As returns b as values of T, without the bytes of an incomplete last one. The view shares the memory of b, which must be aligned for T; T must hold no pointers.
func As[T any](b []byte) []T {
	var t T
	n := len(b) / int(unsafe.Sizeof(t))
	if n == 0 {
		return nil
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&b[0])), n) // #nosec G103 -- the view covers whole values inside b
}
