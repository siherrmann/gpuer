"""Shared I/O for reference scripts.

Tensors cross the boundary as raw little-endian float32 plus a JSON manifest of
shapes, which avoids a serialisation dependency on the Go side and keeps the
bytes bit-exact — these tests compare numerics, so a lossy text round-trip would
defeat the point.
"""
import json
import os
import sys

import numpy as np

# WORK is the run folder of this call (torchref.go gives every call its own,
# below /work): the one the script itself lives in.
WORK = os.path.dirname(os.path.abspath(sys.argv[0]))


def load():
    """Returns (tensors, params, blobs).

    blobs are raw uint8 arrays — quantised weights cross as their actual bytes,
    because the whole point of the quant tests is to check this repo's
    interpretation of a block format against an independent one.
    """
    with open(os.path.join(WORK, "in.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    out = {}
    for name, shape in manifest["tensors"].items():
        a = np.fromfile(os.path.join(WORK, name + ".bin"), dtype="<f4")
        out[name] = a.reshape(shape) if shape else a
    blobs = {}
    for name in manifest.get("blobs", []):
        blobs[name] = np.fromfile(os.path.join(WORK, name + ".u8"), dtype=np.uint8)
    return out, manifest.get("params", {}), blobs


def save(**tensors):
    manifest = {}
    for name, t in tensors.items():
        a = np.ascontiguousarray(np.asarray(t, dtype="<f4"))
        a.tofile(os.path.join(WORK, "out_" + name + ".bin"))
        manifest[name] = list(a.shape)
    with open(os.path.join(WORK, "out.json"), "w", encoding="utf-8") as f:
        json.dump({"tensors": manifest}, f)
