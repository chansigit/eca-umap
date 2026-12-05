"""Which functions of an eca_umap._core .so use instructions beyond baseline x86-64 (SSE2)? Only the epoch kernels
built for newer CPUs (eu::k_avx2, k_znver2, k_avx512, k_skx, k_znver4) may; anything else would crash on a CPU that
lacks them, before or regardless of the run-time dispatch (2026-12-04, owner's question).
python3 bench/isa_check.py eca_umap/_core*.so   (needs objdump from binutils)"""

import re
import subprocess
import sys

KERNELS = re.compile(r"eu::k_(avx2|znver2|avx512|skx|znver4)::")
# not in baseline x86-64: VEX/EVEX (mnemonics starting with v), wide or mask registers, BMI/ABM/MOVBE/POPCNT and
# SSE3..SSE4.2 instructions
BEYOND = re.compile(
    r"^(v\w+|(popcnt|lzcnt|tzcnt|movbe)[wlq]?|(andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx"
    r"|adcx|adox)[lq]?|crc32[bwlq]?|pshufb|palignr|pmulld|pminsd|pmaxsd|pminud|pmaxud|pminsb|pmaxsb|pminuw|pmaxuw"
    r"|ptest|round[sp][sd]|blendv?p[sd]|pblendvb|pblendw|insertps|extractps|pextr[bdq]|pinsr[bdq]|dpp[sd]"
    r"|h(add|sub)p[sd]|addsubp[sd]|movddup|movs[hl]dup|lddqu|pabs[bwd]|psign[bwd]|ph(add|sub)(w|d|sw)|pmaddubsw"
    r"|pmulhrsw|pcmpeqq|pcmpgtq|packusdw|pmov[zs]x\w+|mpsadbw|phminposuw|pcmp[ei]str[im]|movntdqa)$"
)
WIDE = re.compile(r"%(ymm|zmm)\d+|%k[0-7]\b")

out = subprocess.run(
    ["objdump", "-d", "-C", "--no-show-raw-insn", sys.argv[1]],
    capture_output=True,
    text=True,
    check=True,
).stdout
func, bad = None, {}
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
    if m:
        func = m.group(1)
        continue
    m = re.match(r"^\s+[0-9a-f]+:\s+(\S+)\s*(.*)$", line)
    if not m or func is None:
        continue
    mnem, ops = m.group(1), m.group(2)
    if BEYOND.match(mnem) or WIDE.search(ops):
        bad.setdefault(func, set()).add(mnem)
kernel = {f: s for f, s in bad.items() if KERNELS.search(f)}
other = {f: s for f, s in bad.items() if not KERNELS.search(f)}
print(f"{len(kernel)} functions of the newer kernels use newer instructions (expected)")
print(
    f"{len(other)} other functions do"
    + (":" if other else " (none: baseline everywhere else)")
)
for f, s in sorted(other.items()):
    print(f"  {f}: {' '.join(sorted(s)[:12])}")
sys.exit(1 if other else 0)
