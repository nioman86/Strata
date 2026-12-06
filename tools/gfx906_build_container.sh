#!/bin/bash
# ogden gfx906 build container recipe (reproducible).
# Image: mixa3607/rocm-gfx906:7.14-complete (the image docs/AMD_HIP.md names for gfx906:
# rocBLAS/hipBLAS carry gfx906 kernels; AMD's own ROCm no longer ships them).
# Ubuntu noble's apt cmake is 3.22 (< the project's 3.24), so cmake comes from pip pinned to 3.31.
set -euo pipefail

NAME=ogden-q4-build
IMG=mixa3607/rocm-gfx906:7.14-complete
SRC=/mnt/user/appdata/hermes-agent/Strata-fork
BUILD=/mnt/cache/ogden-build

docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$BUILD"
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108862 \
  -v "$SRC":/src:ro -v "$BUILD":/build:rw -v /mnt/disk4/llm-models:/models:ro \
  -w /src "$IMG" sleep infinity

docker exec "$NAME" bash -euo pipefail -c '
  export DEBIAN_FRONTEND=noninteractive
  apt-get -q update >/dev/null
  apt-get install -y -q build-essential ninja-build python3-pip ca-certificates >/dev/null
  pip3 install --break-system-packages --quiet "cmake==3.31.*" >/dev/null 2>&1 || pip3 install --break-system-packages --quiet "cmake==3.31.*"
  cmake --version | head -1
  ninja --version
  ls /opt/rocm/lib/librocblas.so* | head -2
  ls /opt/rocm/lib/rocblas/library | grep -c gfx906
'
echo "container ready: $NAME"
