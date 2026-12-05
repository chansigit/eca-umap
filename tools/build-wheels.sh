#!/bin/bash
# Release wheels of a commit, built with apptainer from a clean export (git archive):
#   OUT=<dir> bash tools/build-wheels.sh general|image [commit]
# general  Linux x86-64 wheels for CPython 3.9 to 3.13, built in quay.io/pypa/manylinux_2_28_x86_64 (glibc 2.28 or
#          newer), version as in pyproject.toml: what `pip install` takes from a release.
# image    one CPython 3.12 wheel for ECA-RSI's compute image, built in python:3.12-trixie as eca-harmony's is; the
#          version gets the commit (0.1.1+g1234567) so the wheel names its source.
# CUDA=<toolkit> (optional): the wheels carry the GPU layout (device="cuda") too, the CUDA runtime linked in. Its
# object is compiled once, in the manylinux image (CUDA 12.8's headers do not compile against trixie's glibc 2.41),
# and linked into every wheel. Without CUDA the wheels are CPU only.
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
if [ -n "${CUDA:-}" ]; then
  [ -f "$MLX" ] || apptainer pull "$MLX" docker://quay.io/pypa/manylinux_2_28_x86_64
  BIND="$BIND,$CUDA"; ENVS+=(--env "ECA_UMAP_CUDA=$CUDA" --env "ECA_UMAP_CUDA_OBJ=$T/cuda_layout.o")
  # setup.py writes the object while building one throwaway wheel; every wheel below links it
  apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$MLX" \
    /opt/python/cp312-cp312/bin/python -m pip wheel -q --no-deps -w "$T/cuda-only" ./src
  ls -la "$T/cuda_layout.o"
fi
case $KIND in
  general)
    IMG=$MLX
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://quay.io/pypa/manylinux_2_28_x86_64
    SCRIPT='gcc --version | head -1
      for py in cp39-cp39 cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
        /opt/python/$py/bin/python -m pip wheel -q --no-deps -w dist ./src
      done
      for w in dist/*.whl; do auditwheel repair -w "$OUT" "$w"; done' ;;
  image)
    IMG=${TRIXIE_IMG:-$T/python312-trixie.sif}
    [ -f "$IMG" ] || apptainer pull "$IMG" docker://python:3.12-trixie
    sed -i -E "s/^version = \"([^\"]+)\"/version = \"\1+g${SHA:0:7}\"/" "$T/src/pyproject.toml"
    SCRIPT='gcc --version | head -1
      python -m venv venv && venv/bin/pip install -q build auditwheel patchelf
      export PATH=$PWD/venv/bin:$PATH  # auditwheel runs patchelf from PATH
      python -m build --wheel --outdir dist ./src > build.log 2>&1 || { tail -40 build.log; exit 1; }
      auditwheel repair -w "$OUT" dist/*.whl' ;;
  *) echo "general or image" >&2; exit 2 ;;
esac
# --cleanenv: the host's compiler settings must not reach the image's compiler.
apptainer exec --cleanenv --bind "$BIND" --pwd "$T" "${ENVS[@]}" "$IMG" bash -euo pipefail -c "$SCRIPT"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
