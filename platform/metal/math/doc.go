// Package math is the Metal math engine: the shaders of
// platform/metal/math/shaders compiled into one library, the pipeline cache
// over them, and the Metal Performance Shaders seam for the GEMMs.
//
// Its implementation is built only on darwin (and under the metal build tag);
// elsewhere the package is this file alone.
package math
