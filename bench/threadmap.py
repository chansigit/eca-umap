"""Where the threads of a process run: every 0.3 s, threads per NUMA node and CPUs holding 2+ of them.

python3 threadmap.py <pid>   (stops when the process exits)
"""

import glob
import os
import sys
import time
from collections import Counter

pid = int(sys.argv[1])
node = {}
for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"):
    n = glob.glob(d + "/node*")
    node[int(d.rsplit("cpu", 1)[1])] = int(n[0].rsplit("node", 1)[1]) if n else 0
t0 = time.time()
while True:
    cpus = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{t}/stat") as f:
                rest = f.read().rsplit(")", 1)[1].split()
            cpus.append(int(rest[36]))  # field 39, the CPU it last ran on
    except (FileNotFoundError, ProcessLookupError):
        break
    per_cpu = Counter(cpus)
    per_node = Counter(node[c] for c in cpus)
    stacked = sorted(c for c, v in per_cpu.items() if v > 1)
    print(
        f"  t+{time.time() - t0:5.1f}s threads {len(cpus):2d} per-node {dict(sorted(per_node.items()))} "
        f"cpus-with-2+ {len(stacked)} {stacked}",
        flush=True,
    )
    time.sleep(0.3)
