// Package page is a generic, dependency-free library for graph-affine page layouts: given a (growing) weighted
// graph and the byte size of every node record, it decides which node lives on which fixed-size page so that
// related nodes tend to share a page and distant ones do not. It contains the layout algorithms (arrival, random,
// Morton/Hilbert space-filling curves, spectral, Louvain dendrogram order, recursive balanced bisection, streaming
// LDG/Fennel placement, hierarchy-following), a page-cache simulator, workload generators and an LFR-style
// synthetic graph generator used to compare them. It imports only the standard library and gpuer/core/graph (the CSR graph, Louvain, dendrogram order and bisection live there; it must never import
// modelrunner or any model knowledge). The synthetic generators are SYSTEMS benchmarks, never training data.
//
// Append-mode files: Writer builds a paged record file by appending records (same page structure as File, plus a CRC32C in the
// last 4 bytes of every page and an optional per-page head region); Reader opens such a file with per-page verification,
// resident heads and per-page error reporting. Files written by Writer are also readable by the unchanged File.
package page
