#!/bin/bash
# Rebuild kernels.hsaco (all platform kernels, including the packed-sequence ops of shaders/packed.hip) for the RDNA2/3/4 and CDNA
# targets of the go:generate line in math.go. Windows toolchain paths (HIP SDK 7.2 + MSVC/Windows SDK headers); on Linux plain
# `hipcc --genco --offload-compress -I.. --offload-arch=... kernels.hip -o kernels.hsaco` is enough.
# --offload-compress keeps the 13 targets far below the 100 MB a file may have on GitHub; the HIP runtime unpacks them (ROCm 6 or newer).
# Usage: build_kernels.sh [output]   (default: kernels.hsaco; the output is written to a temporary file first)
set -e
cd "$(dirname "$0")"
OUT="${1:-kernels.hsaco}"
HIP="C:/Program Files/AMD/ROCm/7.2/bin/hipcc"
MSVC="C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.44.35207/include"
SDK="C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0"
NEWOUT="${OUT%.hsaco}.new.hsaco"
"$HIP" --genco --offload-compress -parallel-jobs=8 -isystem "$MSVC" -isystem "$SDK/ucrt" -isystem "$SDK/shared" -isystem "$SDK/um" -I.. \
  --offload-arch=gfx900,gfx906,gfx908,gfx90a,gfx942,gfx1030,gfx1031,gfx1032,gfx1100,gfx1101,gfx1102,gfx1200,gfx1201 kernels.hip -o "$NEWOUT"
mv -f "$NEWOUT" "$OUT"
ls -la "$OUT"
