"""Run timed layouts one per process, each pinned to its first `threads` CPUs of the job:
python bench/speed_driver.py out_dir plan
plan: lines of "impl data.npz threads ..." (several thread counts per line). Writes out_dir/results.jsonl and
out_dir/stderr.log (eca-umap's phase times with ECA_UMAP_VERBOSE=1)."""

import os
import subprocess
import sys

out, plan = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cpus = sorted(os.sched_getaffinity(0))
one = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speed_one.py")
with open(os.path.join(out, "cpu.txt"), "w") as f:
    f.write(open("/proc/cpuinfo").read().split("\n\n")[0] + f"\nallowed cpus: {cpus}\n")
for line in open(plan):
    if not line.strip() or line.startswith("#"):
        continue
    impl, data, *ts = line.split()
    for t in map(int, ts):
        if t > len(cpus):
            continue
        mask = set(cpus[:t])
        env = dict(os.environ, NUMBA_NUM_THREADS=str(t), OMP_NUM_THREADS=str(t), ECA_UMAP_VERBOSE="1")
        try:
            p = subprocess.run([sys.executable, one, impl, data, str(t)], env=env, capture_output=True, text=True,
                               timeout=1800, preexec_fn=lambda m=mask: os.sched_setaffinity(0, m))
            res, err = p.stdout.strip(), p.stderr
        except subprocess.TimeoutExpired:
            res, err = f'{{"impl": "{impl}", "data": "{data}", "threads": {t}, "error": "timeout"}}', ""
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write((res or f'{{"impl": "{impl}", "data": "{data}", "threads": {t}, "error": "no output"}}') + "\n")
        with open(os.path.join(out, "stderr.log"), "a") as f:
            f.write(f"=== {impl} {data} threads {t}\n{err}\n")
        print(res, flush=True)
