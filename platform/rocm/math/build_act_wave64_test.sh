#!/bin/bash
# Debug build for the wave-size independence test of the portable activation kernels (TestActPortableWave64 in gpuer/actPortable_test.go):
# shaders/act.hip compiled for the local RDNA architecture in WAVE64 mode (-mwavefrontsize64), i.e. what a CDNA GPU executes. In this build
# the gfx12 WMMA kernels are compiled out, so GemmAct / VarlenAttentionAct must choose the portable kernels. Usage: build_act_wave64_test.sh [arch] [output]
set -e
cd "$(dirname "$0")"
ARCH="${1:-gfx1201}"
OUT="${2:-act_wave64.hsaco}"
HIP="C:/Program Files/AMD/ROCm/7.2/bin/hipcc"
MSVC="C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.44.35207/include"
SDK="C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0"
printf '#include "shaders/common.hip"
#include "shaders/act.hip"
' > "${OUT%.hsaco}.wrap.hip"
"$HIP" --genco -mwavefrontsize64 -isystem "$MSVC" -isystem "$SDK/ucrt" -isystem "$SDK/shared" -isystem "$SDK/um" -I.. \
  --offload-arch="$ARCH" "${OUT%.hsaco}.wrap.hip" -o "$OUT"
rm -f "${OUT%.hsaco}.wrap.hip"
ls -la "$OUT"
