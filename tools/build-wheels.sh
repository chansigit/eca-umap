#!/bin/bash
# Release wheels of a commit, built with apptainer from a clean export (git archive):
#   OUT=<dir> bash tools/build-wheels.sh general|manylinux2014|image [commit]
# general  Linux x86-64 wheels for CPython 3.9 to 3.13, built in quay.io/pypa/manylinux_2_28_x86_64 (glibc 2.28 or
#          newer), version as in pyproject.toml: what `pip install` takes from a release.
# manylinux2014  the same for glibc 2.17 (CentOS 7), built in quay.io/pypa/manylinux2014_x86_64 by the GCC at
#          GCC=<prefix> (bin/gcc, bin/g++, lib64/libgomp.so; 13 or newer, its libraries needing glibc 2.17 at most, as
#          Sherlock's gcc/14.2.0 module: the image's own GCC 10 knows neither x86-64-v3/v4 nor znver4). libstdc++ and
#          libgcc are linked in and their symbols hidden (--exclude-libs: a static libstdc++'s GNU-unique symbols
#          would merge with CentOS 7's libstdc++ when scipy loads it later, and crash). pip prefers the general
#          wheels wherever glibc is 2.28 or newer, so only older systems get these.
# image    one CPython 3.12 wheel for ECA-RSI's compute image, built in python:3.12-trixie as eca-harmony's is; the
#          version gets the commit (0.1.1+g1234567) so the wheel names its source.
# CUDA=<toolkit> (optional): the wheels carry the GPU layout (device="cuda") too, the CUDA runtime linked in. Its
# object is compiled once, in the manylinux image (CUDA 12.8's headers do not compile against trixie's glibc 2.41; the
# manylinux2014 one for manylinux2014, nvcc's host compiler then GCC's g++), and linked into every wheel. Without CUDA the wheels are CPU only.
# auditwheel puts libgomp into each wheel. setup.py compiles the epoch kernel for every CPU family whatever the build
# machine, so any x86-64 machine can build. Images: MANYLINUX_IMG and TRIXIE_IMG (.sif files; pulled when missing).
# The build dependencies come from PyPI. The export stays in $TMPDIR (printed).
set -euo pipefail
KIND=${1:?general or image}; REF=${2:-HEAD}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:?OUT=<dir for the wheels>}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
SHA=$(git -C "$SRC" rev-parse --verify "$REF^{commit}")
T=$(mktemp -d "${TMPDIR:-/tmp}/eca-umap-wheels.XXXXXX"); echo "building $KIND wheels of $SHA in $T"
git -C "$SRC" archive --prefix=src/ "$SHA" | tar x -C "$T"
MLX=${MANYLINUX_IMG:-$T/manylinux_2_28_x86_64.sif}
BIND="$T,$OUT"; ENVS=(--env "OUT=$OUT")
WHEELS='gcc --version | sed -n 1p
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      for w in dist/*.whl; do auditwheel repair ${PLAT:-} -w "$OUT" "$w"; done'
CIMG=$MLX  # where the CUDA object is compiled
case $KIND in
  general)
    IMG=$MLX
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux_2_28_x86_64
    SCRIPT=$WHEELS ;;
  manylinux2014)
    IMG=${MANYLINUX2014_IMG:-$T/manylinux2014_x86_64.sif}; CIMG=$IMG
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux2014_x86_64
    GCC=${GCC:?GCC=<prefix of a GCC 13+ built for glibc 2.17>}
    BIND="$BIND,$GCC"
    ENVS+=(--env "PATH=$GCC/bin:/usr/local/bin:/usr/bin:/bin" --env "LD_LIBRARY_PATH=$GCC/lib64" --env CC=gcc
           --env CXX=g++ --env "LDFLAGS=-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL"
           --env "PLAT=--plat manylinux2014_x86_64")
    SCRIPT=$WHEELS ;;
  image)
    IMG=${TRIXIE_IMG:-$T/python312-trixie.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://python:3.12-trixie
    sed -i -E "s/^version = \"([^\"]+)\"/version = \"\1+g${SHA:0:7}\"/" "$T/src/pyproject.toml"
    SCRIPT='gcc --version | head -1
      python -m venv venv && venv/bin/pip install -q build auditwheel patchelf
      export PATH=$PWD/venv/bin:$PATH  # auditwheel runs patchelf from PATH
      python -m build --wheel --outdir dist ./src > build.log 2>&1 || { tail -40 build.log; exit 1; }
      auditwheel repair -w "$OUT" dist/*.whl' ;;
  *) echo "general, manylinux2014 or image" >&2; exit 2 ;;
esac
if [ -n "${CUDA:-}" ]; then
  [ -f "$CIMG" ] || apptainer pull "$CIMG" docker://quay.io/pypa/manylinux_2_28_x86_64
  BIND="$BIND,$CUDA"; ENVS+=(--env "ECA_UMAP_CUDA=$CUDA" --env "ECA_UMAP_CUDA_OBJ=$T/cuda_layout.o")
  # setup.py writes the object while building one throwaway wheel; every wheel below links it
  apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$CIMG" \
    /opt/python/cp312-cp312/bin/python -m pip wheel -q --no-deps -w "$T/cuda-only" ./src
  ls -la "$T/cuda_layout.o"
fi
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$IMG" bash -euo pipefail -c "$SCRIPT"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
