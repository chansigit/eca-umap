#!/bin/bash
# python3 of the science image with eca-umap, umap-learn 0.6 ($RUN/ref) and eca-rsi (cellgraph, for brisc) on the
# path, for batch jobs: bash bench/job.sh script.py args...  (run from $RUN; relative data paths resolve there)
set -u
R=/scratch/groups/lei/chensj16/eca/runs/eca-umap-20261203
SRC=/home/groups/lei/chensj16/eca/src/eca-umap
RSI=/home/groups/lei/chensj16/eca/src/eca-rsi
SCI=/home/groups/lei/chensj16/eca/images/rsi-science-20261203-1.sif
cd $R
exec apptainer exec --cleanenv --bind /scratch,/home,/oak --env LC_ALL=C --env "PYTHONPATH=$SRC:$R/ref:$RSI:/opt/rsi-python" \
  --env PYTHONDONTWRITEBYTECODE=1 --env NUMBA_CACHE_DIR=$R/numba-cache --env "NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}" \
  --env "THREADS=${THREADS:-1}" --env "SEEDS=${SEEDS:-5}" --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}" \
  $SCI /usr/local/bin/python3 "$@"
