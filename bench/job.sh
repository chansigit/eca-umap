#!/bin/bash
# python3 of a container image with eca-umap, umap-learn 0.6 and eca-rsi (cellgraph, for brisc) on the path, for
# batch jobs. Set the locations first:
#   RUN    run directory (data/, ref/ = umap-learn 0.6 installed with pip --target, numba-cache/)
#   SRC    eca-umap checkout, built in place;  RSI  eca-rsi checkout;  IMAGE  the image (.sif)
#   BINDS  directories to bind into the container (default /scratch,/home)
# then: bash bench/job.sh script.py args...  (run from $RUN; relative data paths resolve there)
set -u
: "${RUN:?set RUN}" "${SRC:?set SRC}" "${RSI:?set RSI}" "${IMAGE:?set IMAGE}"
cd "$RUN"
exec apptainer exec --cleanenv --bind "${BINDS:-/scratch,/home}" --env LC_ALL=C \
  --env "PYTHONPATH=$SRC:$RUN/ref:$RSI:/opt/rsi-python" \
  --env PYTHONDONTWRITEBYTECODE=1 --env "NUMBA_CACHE_DIR=$RUN/numba-cache" --env "NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}" \
  --env "THREADS=${THREADS:-1}" --env "SEEDS=${SEEDS:-5}" --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}" \
  "$IMAGE" /usr/local/bin/python3 "$@"
