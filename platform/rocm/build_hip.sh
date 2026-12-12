#!/bin/bash
# Rebuild the ROCm kernel blob. Usage: scripts_build_hip.sh gfx1201   (fast, this GPU only)
#                                       scripts_build_hip.sh fat       (all 13 targets, ~3.5 min)
set -e
cd "$(dirname "$0")/math"
HIP="C:/Program Files/AMD/ROCm/7.2/bin/hipcc"
MSVC="C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.44.35207/include"
SDK="C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0"
if [ "$1" = "fat" ]; then
  ARCH="gfx900,gfx906,gfx908,gfx90a,gfx942,gfx1030,gfx1031,gfx1032,gfx1100,gfx1101,gfx1102,gfx1200,gfx1201"
else
  ARCH="${1:-gfx1201}"
fi
"$HIP" --genco -I.. -isystem "$MSVC" -isystem "$SDK/ucrt" -isystem "$SDK/shared" -isystem "$SDK/um" --offload-arch="$ARCH" kernels.hip -o kernels.hsaco
ls -la kernels.hsaco
