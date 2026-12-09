# Performance experiments

Every performance experiment made on eca-umap is recorded here, whether it was kept or rejected. Each entry gives
the measurement and the reason it helped or did not. A rejected idea without its reason tends to be tried again, so
add new experiments to this file as they happen.

Numbers are wall-clock seconds on one CPU core unless a thread count is given. Use them to compare entries in the
same table: different harnesses and different days give different absolute numbers (see "Pitfalls").

## How we measure

**Data.** These are graphs and Harmony coordinates from real eca-rsi runs. The graph is scanpy's connectivities,
pruned at w_max / 200.

| name | cells | edges after pruning | what it is |
|---|---|---|---|
| lung_zoom | 17,756 | 378,200 | a zoom-in lineage |
| pbmc_T | 57,592 | | a zoom-in lineage (T cells), quality runs only |
| lung_cross | 58,712 | | cross-sample, quality runs only |
| pbmc_cross | 67,573 | 1,588,868 | cross-sample |
| lymph | 122,695 | 2,784,218 | cross-sample, the main timing case |

On lymph one run of 200 epochs makes 167M attractions and 553M repulsions. Per epoch that is 834k and 2.77M, about
7 and 23 per cell. The mean of w / w_max is 0.30.

**Harness.** `bench/dump_raw.py` writes a dataset as raw arrays. `bench/kbench.cpp` runs `eu::umap` on those
arrays with no Python in the way and prints a checksum of the layout. It is built from the sources with the same
flags as `setup.py`, and each kernel gets its own `-march`:

```bash
mkdir -p build/kb
C="-O3 -std=c++17 -fopenmp -fno-math-errno -fno-trapping-math -g1 -Isrc"
for s in graph init layout api dispatch cuda/stub; do
  g++ $C -march=x86-64 -mtune=generic -ffp-contract=off -c src/$s.cpp -o build/kb/$(basename $s).o
done
g++ $C -march=x86-64 -c bench/kbench.cpp -o build/kb/kbench.o
for k in "sse2 -march=x86-64 -mtune=generic" "avx2 -march=x86-64-v3 -mtune=generic" "znver2 -march=znver2" \
         "avx512 -march=x86-64-v4 -mtune=generic" "znver4 -march=znver4"; do
  set -- $k; n=$1; shift
  printf '#define EU_NS k_%s\n#include "%s/src/kernel.cpp"\n' $n "$PWD" > build/kb/k_$n.cpp
  g++ $C "$@" -ffp-contract=fast -fno-loop-unroll-and-jam -c build/kb/k_$n.cpp -o build/kb/k_$n.o
done
g++ -fopenmp build/kb/*.o -o build/kb/kbench
python bench/dump_raw.py lymph.npz raw/lymph                          # once per dataset (needs eca_umap built)
ECA_UMAP_VERBOSE=1 taskset -c 3 build/kb/kbench raw/lymph 1 1 200     # one thread, pinned to one core, 200 epochs
```

**Rules for a timing.**
- Pin single-thread timings to one core (`taskset`). Interleave the builds being compared (A B A B), repeat each
  build at least twice, and take the minimum.
- Time multi-threaded runs on a node of their own: a batch job that asks for the CPU type by constraint, or a short
  interactive allocation for a few threads. Never time them on a shared, busy node.
- Equal checksums mean identical layouts. A speed change must keep the checksum, or explain why it changes.
  Examples: different math, or a deliberately broken diagnostic build.
- For the reasons behind a timing, count hardware events without multiplexing, at most 6 events per run:
  `perf stat -x, -e cycles,instructions,rc3,r0224,r20ae,r40ae`, then a second run with the next six events. Also
  run `perf annotate` by source line (`ECA_UMAP_LINES=1` builds line tables). Zen 2 raw events used here:

| event | meaning |
|---|---|
| rc2 / rc3 | retired branches / mispredicted branches |
| r0224 | store-to-load interlock (STLI): a load waited because store forwarding failed |
| r20ae / r40ae | dispatch stalled: FP register file full / FP scheduler full |
| r20af | dispatch stalled: reorder buffer full |
| r02ae / r04ae | dispatch stalled: load queue / store queue full |
| r01ae / r08ae | dispatch stalled: integer register file / integer scheduler full |
| r0864 | L2 misses |
| r0143 / r0243 / r0843 | data cache refills from L2 / from another cache / from DRAM |

**Correctness gates for any kernel change.**
- The test suite (`tests/`) passes with every kernel build: force one with `ECA_UMAP_ARCH=sse2|avx2|znver2|...`.
- `bench/check_kernel.py`: the kernel is compared with the line-by-line port on the same schedule, from the same
  state, over 1 to 32 epochs. They may differ only by float rounding.
- `bench/check_threads.py`: 1, 2, 3, 8 and 16 threads give identical layouts, and another seed gives another layout.

**Pitfalls we hit.**
- On a busy shared node, the lung_zoom layout once took 35 s instead of 1.2 s, and 16 threads were slower than 1.
  Those numbers were thrown away.
- `setup.py` did not rebuild when only `kernel.cpp` changed, so a "new" kernel was timed with the old binary. Since
  then the extension lists its headers and kernel as `depends`. Check the timestamp of the `.so` when a result looks
  odd.
- The Python harness (`bench/speed_one.py`) and kbench give different absolute times for the same kernel. One
  example is lymph, 9.4 s against 8.5 s. Compare only within one harness and one session.
- GCC 14 does not always inline a lambda that is called from two places, and an `omp simd` loop inside a lambda
  that is not inlined is not vectorized. The first try at pipelining (p1, below) put the row preparation and the
  force loop into two lambdas: same checksum, but lymph took 26.4 to 28.0 s instead of 7.2 s because the force loop
  came out scalar (`vsqrtss`, `vdivss`). After any restructuring, look at the disassembly
  (`objdump -d --no-show-raw-insn`): the force loop must use `vsqrtps` and `vdivps` on ymm registers.
- GCC's unroll-and-jam (on at `-O3`) unrolls the loop over blocks by 2 and fuses the two copies of the block
  loop once the force math is cheap enough. With the lower-degree math (lp, below) it did: the force function
  grew from about 900 to 1,240 instructions, 4 to 13 divisions and 189 to 392 stack accesses, and the
  cheaper math gained nothing (lymph cycles 2.43e10 to 2.48e10 against 2.42e10 for the tanh change alone).
  `-fno-peel-loops`, `-fno-unswitch-loops`, `-fno-unroll-loops`, `-fno-split-loops`, `#pragma GCC unroll 1`
  and `#pragma GCC novector` on the block loop did not stop it; `-fno-loop-unroll-and-jam` did. The kernels are
  built with it since lp. Count the instructions of the force function (`epoch...omp_fn.0`) after a math change.

## Where the time goes

All rows here are the 19bb0fd kernel on lymph, one thread, on Rome (EPYC 7502).

**Skip-one-part builds.** These are diagnostic builds of the kernel with one part disabled. Their layouts are
wrong, so they serve only to find where the time goes. Build switch: `-DEXP=n`.

| build | what it skips | layout |
|---|---|---|
| full kernel | nothing | 8.49 to 8.56 s |
| x1 | partners and negatives replaced by nearby cells (i XOR 1..4): no random memory access | 8.34 to 8.42 s |
| x2 | no force math: the loop only sums dx, dy | 4.38 to 4.40 s |
| x3 | no repulsion at all (no negatives) | 4.47 s |

- At this size, random memory access is not the bottleneck: x1 saves only 0.15 s of 8.5. The counters agree.
  DRAM refills were 3.5M against 780M refills from L2 and L3, so the coordinates stay in the caches.
- The force math is about half the time (x2).
- The other half is the per-interaction bookkeeping: finding the firing edges, counting and hashing negatives,
  copying coordinates into the buffers, and the Adam step.
- Repulsion with its bookkeeping is about half the time (x3).

**Counters.** These are from the kernel after the new math (m1, below), lymph, one thread:

- 2.87e10 cycles and 4.47e10 instructions, 1.56 per cycle. That is about 1,170 cycles and 1,830 instructions per
  cell per epoch.
- Dispatch stalls:
  - FP register file full: 4.4e9 cycles, 15 %.
  - Reorder buffer full: 3.6e9 cycles, 13 %.
  - FP scheduler full: 1.7e9 cycles, 6 %.
- Mispredicted branches: 1.2e8, about 5 per cell per epoch. These are mostly loop exits: each row has its own
  trip counts.
- STLI: 9.1e7, about 4 per cell per epoch.

**Model.** Each 8-lane block of the force loop is one long chain of dependent operations, well over 100 cycles on
Zen 2:

- the coordinate difference;
- log2;
- exp2;
- a division;
- tanh;
- a second division.

The out-of-order window holds only a few such blocks at once: the FP registers and the FP scheduler fill first. So
the time per block is roughly (µops per block × chain latency) / window size. Two consequences:

- A shorter chain helps directly. That is why the new math worked.
- More independent work per iteration does not help, because the window is already full. That is why unrolling
  failed.
- Work off the chain costs little, so removing it gains little. n2 and n3 (below) removed a square root and a
  division that run beside the chain, not in it, and gained nothing.

## Kept

These are in order. Each row was measured against the row before it.

| change | commit | measurement | why it works |
|---|---|---|---|
| First version: a line-by-line port of umap-learn 0.6, then the optimized kernel on the closed-form edge schedule (the 4 double counters per edge are not stored) | 6c5695f | lung_zoom layout 2.28 s | 32 bytes less per edge. Fewer loads per edge in the scan. |
| Kernel v3: one vector loop per cell over whole blocks of 8 lanes. Attraction and repulsion share the loop. Buffers are 64-byte aligned and padded with zeros (a padded lane adds 0). | 19bb0fd | lung_zoom 2.28 → 1.37 s | Rows have a few dozen interactions. Fixed-width blocks do no scalar prologue or epilogue (compare v2 below). |
| Negatives counted in a vector loop: the closed form without branches, masks as arithmetic | 19bb0fd | lung_zoom 1.37 → 1.25 s | The scalar count was 22 % of the profile. The branch-free form vectorizes. |
| New math. s^b as exp2(b·log2 s): log2 is a minimax x·P6(x) on [√½, √2) with absolute error 4.0e-7; exp2 uses the 1.5·2^23 rounding trick and a degree-5 polynomial with relative error 2.9e-7. tanh(u)/u uses Eigen's rational function. All three polynomials are evaluated by Estrin's scheme. | 0834dd8 | lymph 8.5 → 7.6 s (Rome). Siena 7.2 → 6.1 s. | The chain of each block is about 100 cycles shorter. Estrin's scheme has depth about log2(degree) where Horner's has depth = degree. One log2 serves both powers. |
| Firing edges found 8 at a time (AVX2): two float multiplies and truncations per 8 edges, then a byte-table shuffle (`vpermd`) packs the firing ones | 325a941 | lymph 7.62 → 7.16 s; initialization 0.96 → 0.80 s (the coarse levels use the same kernel) | Identical firing sets, so the checksum is unchanged. About 3 instructions per edge instead of about 12; a cell has 23 edges, of which 7 fire in an epoch. |
| Thread rule: one thread per 16,384 edges and at least 64 cells per thread (was one per 1,024 cells). Dynamic chunks of n / (8T) cells, clamped to 16..256. The projection sort of the hard negatives runs in parallel from 4,096 cells. | 325a941 | lymph initialization on Rome, 8 threads, together with the scan above: 0.282 → 0.204 s (the scan alone, at one thread: 0.931 → 0.781 s) | Coarse levels have few cells but many edges each, so they deserve threads. Even chunks balance the uneven rows. |
| The negatives' indices are hashed in the copy loop itself; the buffer of indices (generated 8 at a time, then read back one by one) is gone | 96e2d99 | lymph, one thread: 7.24 and 7.27 → 7.14 and 7.13 s. Cycles −1.5 %. | 0.4 % more instructions, but the load queue was full 77 % less often (2.58e8 → 6.0e7 cycles): 23 fewer loads per cell and epoch. STLI fell only 8 % (1.83e8 → 1.68e8), so the index buffer was not the main STLI source either. One buffer less per thread. Same layouts bit for bit, with and without hard negatives (32 epochs, compared with the build of da5430d). |
| Initialization in parallel. Label propagation: the votes get one thread per 256 candidates, in chunks that share them out (it was all threads or none at 4,096 candidates, in chunks of 1,024). The new labels and the marking of the unlabelled neighbours of newly labelled nodes run in the same parallel region, and the marks are idempotent byte stores. The next candidates are collected in node order by a scan of the marks (8 bytes at a time while clear), not by a sort. `transition()`: row sums and counts in parallel. `summed()`: one pass, not two; each thread appends its parts' rows to a buffer of its own, then the rows are copied into place. The prune: max, per-row counts and per-row copies in parallel from 65,536 edges per thread. | 3de682e | Pinned threads (`OMP_PROC_BIND=close`), job 54648098, best of 2, prune + initialization + layout: lymph 16 threads 0.662 → 0.623 s, 8 threads 1.126 → 1.085 s; pbmc_cross 16 threads 0.369 → 0.338 s; lung_zoom 0.111 → 0.107 s. Initialization alone, lymph: 0.172 → 0.141 s at 16 threads. One thread: no change (0.85 s). | Propagation had about 27 ms of serial work at every thread count (applying labels, collecting and sorting candidates), and small candidate sets ran on one thread. The one-pass sums gain little with threads (lymph 0.138 against 0.141 s) but save a pass at one thread. Same layouts bit for bit. |
| n1: the negatives counted inside the vector scan, in registers, for all 8 lanes of each block and masked to the firing ones (the same float operations lane by lane, so the same counts). The packed r and k are no longer stored, padded and read back. AVX2 builds only; the baseline build keeps the count loop. | 09d2d11 | Rome, job 54651878, 3 repeats each: 16 pinned threads lymph 0.616-0.618 → 0.596-0.602 s, pbmc_cross 0.333-0.336 → 0.326-0.330 s, lung_zoom 0.096 → 0.093-0.094 s; one thread lymph 7.74-7.78 → 7.59-7.62 s. Counters, lymph, one thread: STLI 1.67e8 → 4.7e7, cycles −2.3 %, instructions +0.4 %, branches −12 %. | This was the STLI that s1 doubled: the count loop loaded r and k 8 at a time from positions that several overlapping 32-byte stores and the scalar padding stores had just written, and a load put together from several stores cannot be forwarded. The math now runs on every lane of the scan, about 3 blocks per node instead of 1, which costs part of the gain: the initialization, whose coarse nodes have many edges of which few fire, got slower at one thread (lymph 0.71 → 0.76 s). n5 (below) tried to get that back. Same layouts bit for bit. |
| p4: a pinned team takes a level from 2 × 4,096 edges on (unpinned: 16,384, as before); that is i2, now only for pinned teams | 09d2d11 | Rome, job 54651878, 16 pinned threads, on top of n1: initialization lymph 0.135 → 0.129 s, lung_zoom 0.026 → 0.022 s; pbmc_cross unchanged | i2 was rejected because unpinned threads fail in short regions; pinned ones do not. With `team()` such a level runs on the whole team. |
| lp: lower-degree math, with the owner's approval (2026-12-04: relative errors of about 1e-4 instead of 1e-6). log2 is x·P4 (absolute error 1.5e-5), exp2 has degree 3 (relative error 7.5e-5), tanh(u)/u is a rational function of degrees 2 and 2 in u² on u ≤ 4.97 (relative error 5.1e-5; above 4.97 the kernel takes tanh(u) = 1, off by at most 9.6e-5). The kernels are built with `-fno-loop-unroll-and-jam` (see Pitfalls). Variants and errors: "Lower-degree math", below. | 48c1ccd | Jobs 54656254 (Rome, 16 CPUs over two NUMA nodes), 54656259 (Siena, 8 CPUs), 54656261 (Skylake-SP, 8 CPUs), best of 3, prune + initialization + layout, against 09d2d11. lymph, one thread: Rome 7.62 → 6.78 s, Siena 6.24 → 5.97 s, Skylake-SP 11.53 → 10.07 s. lymph, all CPUs pinned: 0.608 → 0.544 s, 0.925 → 0.884 s, 2.01 → 1.79 s. Counters, lymph, one thread, Rome: cycles 2.66e10 → 2.38e10 (−11 %), instructions 3.60e10 → 3.42e10, FP register file full 5.5e9 → 4.9e9 cycles, FP scheduler full 3.6e9 → 3.3e9 | Each block's chain got shorter, as the model predicts: tanh's rational went from degrees 6 and 3 in u² to 2 and 2, and log2 and exp2 each need one power of x fewer (x² instead of x⁴), so each Estrin chain is a step or two shorter. The tanh change alone gave −9 % of the cycles (variant T below); log2 and exp2 add 2 to 3 %. The layouts change (other math), so the checksums do; quality against umap-learn is unchanged (below). |
| n4 (on lp): u² = g·(g·(s·γ⁻²)) instead of g·g·s·γ⁻¹·γ⁻¹, two multiplies on the chain after g instead of four | 48c1ccd | Same jobs, against lp. lymph, one thread: Rome 6.78 → 6.67 s, Siena 5.97 → 5.86 s, Skylake-SP 10.07 → 10.07 s; pbmc_cross, one thread: Rome 3.64 → 3.58 s, Skylake-SP 4.98 → 4.83 s. All CPUs: within 1 % (Rome lymph 0.544 → 0.533 s). Cycles, Rome: 2.38e10 → 2.34e10. Before lp (jobs 54652609, 54652615, against 09d2d11): Skylake-SP −3 to −5 %, Siena 0 to +2 %, Rome cycles −2 % | Two operations fewer on the chain: s·γ⁻² does not depend on g and runs beside it. Another rounding order, so not bit-identical. |

Overall (min of 2 runs, Slurm jobs):

| CPU | data | threads | 19bb0fd | 325a941 |
|---|---|---|---|---|
| Rome 7502 | lymph | 1 | 9.29 s | 7.89 s |
| Rome 7502 | lymph | 8 | 1.39 s | 1.13 s |
| Rome 7502 | pbmc_cross | 8 | 0.80 s | 0.61 s |
| Rome 7502 | lung_zoom | 8 | 0.21 s | 0.16 s |
| Siena 8224P | lymph | 1 | 8.16 s | 6.40 s |
| Siena 8224P | lymph | 4 | 2.35 s | 1.86 s |

Overall since the parallel initialization, the vector scan and pinning (best of 3, Slurm jobs 54656254, 54656259,
54656261; kbench; prune + initialization + layout):

| CPU | data | threads | 09d2d11 (n1, p4) | 48c1ccd (lp, n4) |
|---|---|---|---|---|
| Rome 7502 | lymph | 1 | 7.62 s | 6.67 s |
| Rome 7502 | lymph | 16 | 0.608 s | 0.533 s |
| Rome 7502 | pbmc_cross | 16 | 0.330 s | 0.311 s |
| Rome 7502 | lung_zoom | 16 | 0.095 s | 0.079 s |
| Siena 8224P | lymph | 1 | 6.24 s | 5.86 s |
| Siena 8224P | lymph | 8 | 0.925 s | 0.883 s |
| Siena 8224P | pbmc_cross | 8 | 0.503 s | 0.493 s |
| Siena 8224P | lung_zoom | 8 | 0.137 s | 0.126 s |
| Skylake-SP Gold 5118 | lymph | 1 | 11.53 s | 10.07 s |
| Skylake-SP Gold 5118 | lymph | 8 | 2.01 s | 1.80 s |
| Skylake-SP Gold 5118 | pbmc_cross | 8 | 0.982 s | 0.908 s |
| Skylake-SP Gold 5118 | lung_zoom | 8 | 0.253 s | 0.239 s |

n1 and p4 on the other CPUs (jobs 54652609 and 54652615, best of 3, against 313bc83): Siena lymph one thread 6.40 →
6.23 s, 8 pinned threads 0.977 → 0.944 s, lung_zoom 0.149 → 0.140 s; Skylake-SP lymph one thread 12.12 → 12.39 s,
8 pinned threads 1.99 → 1.99 s. Zen 4 gains like Zen 2; Skylake-SP does not (not looked into).

**Lower-degree math (lp).** The owner allowed errors of about 1e-4 instead of 1e-6 on 2026-12-04, if speed gains
and the quality against umap-learn's seed spread holds. `bench/fit_math.py` fits the approximations (minimax by
reweighted least squares, rounded to float32, Estrin's scheme) and emulates the kernel's float32 force
coefficients against float64 on 400,001 squared distances from 1e-6 to 1e5. Variants, all built with
`-fno-loop-unroll-and-jam`; cycles of lymph, one thread, Rome, two runs each:

| variant | log2 | exp2 | tanh(u)/u | max relative error, min_dist 0.5: s^b / attraction / repulsion | cycles |
|---|---|---|---|---|---|
| before lp | x·P6 (4.0e-7 abs.) | degree 5 (2.9e-7) | Eigen's 6/3, u ≤ 7.9 | 2.2e-6 / 2.2e-6 / 2.2e-6 | 2.670e10, 2.670e10 |
| T | x·P6 | degree 5 | 2/2, u ≤ 4.97 | 2.2e-6 / 2.2e-6 / about 1e-4 | 2.421e10, 2.441e10 |
| A | x·P3 (1.0e-4 abs.) | degree 3 (7.5e-5) | 2/2, u ≤ 4.97 | 1.7e-4 / 1.7e-4 / 2.2e-4 | 2.342e10, 2.363e10 |
| B (kept) | x·P4 (1.5e-5 abs.) | degree 3 | 2/2, u ≤ 4.97 | 8.9e-5 / 8.9e-5 / 1.4e-4 | 2.381e10, 2.379e10 |
| C | x·P3 | degree 4 (2.8e-6) | 2/2, u ≤ 4.97 | 9.9e-5 / 9.9e-5 / 1.5e-4 | 2.369e10, 2.380e10 |

- B was kept. A is about 1 % faster, which is within the spread between runs, at twice B's error, above the 1e-4
  the owner allowed. C costs the same as B with a larger error at min_dist 0.5.
- The errors hold for every place the kernel runs: min_dist 0.1, the coarse levels of the initialization (a and b
  to the power 1/4, γ = 4) and the small-graph rule (attraction halved).
- tanh(u)/u: with the cut at 4.97, tanh(4.97) = 1 − 9.6e-5 sets the error, so a better rational buys nothing; for
  errors of 1e-6 the cut has to move out to about 7.9, where degrees 2/2 give 4.7e-4 and 4/2 give 9.6e-6.
  At 4.97, 3/2 gives 3.6e-6 and 4/2 5.3e-7.
- The rational fits of degrees 6/3 do not converge with this method (errors of 1e-2); the kernel before lp used
  Eigen's coefficients for those.
- Effect on the check against the port (`bench/check_kernel.py`, lung_zoom): see "Agreement with umap-learn 0.6".

Before lp, measured against float64 on 5 million random inputs per case:

- s^b: relative error at most 6.5e-6 for b = 1.33. The old Cephes ln/exp code gave 6.4e-6. In both, the error is
  float32 rounding of b·log2(s), not the polynomials.
- tanh(u)/u: relative error 2.9e-7.
- Degrees were chosen as the lowest that keep the error near 1e-6:
  - log2: x·P5 gives 2.2e-6, x·P6 gives 4.0e-7.
  - exp2: degree 4 gives 2.7e-6, degree 5 gives 2.9e-7.

## Rejected

| experiment | measurement | why it failed |
|---|---|---|
| v2: the compiler vectorizes the scalar loops itself (`omp simd` on loops with run-time trip counts) | lung_zoom 4.93 s against 2.28 s scalar | Rows have a few dozen interactions, so most of the time went to the scalar prologue and epilogue around a short vector body. The profile was all scalar FMAs. |
| Partner coordinates copied as 8-byte (x, y) pairs into one interleaved buffer (Python harness) | lung_zoom 1.48 s against 1.24 s | Probably the stride-2 loads: the compiler deinterleaves the pairs with shuffles inside the force loop, which costs more than the second copy saves. Not confirmed with counters. |
| Prefetch of the next row's negatives (software prefetch; Python harness) | lung_zoom 1.29 s against 1.24 s; lymph 10.07 s against 9.37 s | The coordinates are already in L2 and L3 (see x1). The prefetches only add address arithmetic. The plan had listed this; it was measured and dropped. |
| v4: the same kernel written with explicit GCC vector types (Python harness) | lung_zoom 1.31 s against 1.24 s; lymph 9.50 s against 9.37 s | No gain: the compiler already produced the same vector code from v3's `omp simd` blocks. v5 to v7 were built on it. |
| v5: AVX2 gather instructions (`vgatherdps`) load partners and negatives straight into vectors | lymph 10.24 to 10.55 s against 8.55 to 8.66 s | Zen 2 runs a gather as microcode, many µops at low throughput. The plan expected this, and it was measured. Skylake with the Downfall microcode fix is reported to be slow too; not measured here. |
| Force loop unrolled by 2 or 3 blocks (u2, u3; build switch `-DUNR=n`) | lymph 9.42 to 9.65 s and 9.87 to 9.97 s against 8.45 to 8.80 s | The window is already full (see the model). More blocks per iteration most likely only add register pressure: AVX2 has 16 vector registers. |
| v6: separate attraction and repulsion loops, with the rare capped repulsion (a negative closer than about 0.3) moved off the main path | lymph 8.34 s against 7.62 s (both with the new math) | The extra buffer copies cost more than the work saved: STLI 2.1e8 against 9.1e7, and store-queue stalls 8.3e8 against 5.6e7. |
| v7: fused loops. Each (x, y) pair is loaded straight into vector registers (`vmovq`/`vmovhps`), with no buffer copies. | lymph 8.73 to 8.78 s against 7.53 to 7.61 s | 11 % fewer instructions and almost no STLI (2.1e7), but FP scheduler stalls were 5 times higher: 9.2e9 cycles against 1.7e9. On Zen 2 a load into a vector register holds an FP scheduler entry until its data arrives. With about 30 random loads per cell, the scheduler fills and the math waits. |
| i2: more threads on small levels, one per 4,096 edges instead of 16,384 (the level-4 layout of lymph, 479 parts, gets 5 threads instead of 1) | Pinned, 16 threads: lymph initialization 0.141 → 0.131 s, lung_zoom 0.036 → 0.025 s. Unbound: lymph initialization 0.335 s once, lung_zoom 4.5 s once. | Short parallel regions are where unbound threads fail (see "Threads and NUMA nodes"). Kept later for pinned teams only (p4, above). |
| c1: the copies go through integer registers. Partner and negative coordinates are copied as raw bits (integer loads and stores, padding with the cell's own coordinates), and the force loop subtracts in vectors. | lymph 7.27 and 7.29 s against 7.24 and 7.32 s (same checksum) | The aim was to keep the scalar copies off the FP side, which the force loop is short of. They moved, but the pressure moved with them: integer register file stalls went from 7.4e7 to 5.9e8 cycles. And every block's chain now starts with a vector subtraction. Cycles unchanged (table below). |
| p2: software pipelining. Row i+1 is prepared (scan, negatives, copies) before row i is computed, in two buffer sets, so the stores of the copies retire long before the force loop loads them. Aimed at the STLI. | lymph 7.74 and 7.78 s against 7.24 and 7.32 s (same checksum) | The STLI barely changed (1.84e8 → 1.70e8), so most of it is not between the copies and the force loop. The two buffer sets and the alternating rows cost 7 % more instructions, 26 % more mispredicted branches and 4.8 times the store-queue stalls. |
| n2 (on n1): the capped repulsion (u > TANH_C, tanh(u) = 1 in float) left out of the force loop, saving a square root and a division per lane; a node with such a lane is done again with the cap | lymph, one thread, Rome: cycles 2.609e10 → 2.936e10, instructions +7 %, FP scheduler full 3.5e9 → 7.2e9 cycles. Same checksums | The case is not rare: a negative closer than about 0.3 to the node, frequent in dense clusters. Counted: 5.4 % of node updates on lung_zoom, 9.3 % on pbmc_cross. Doing those nodes twice costs more than the square root and division save. |
| n3 (on n1): one division for both kinds of repulsion: numerator and denominator selected first (p and q of the tanh, or the cap and sqrt(s)), then divided | lymph, one thread: cycles 2.635e10 against 2.609e10 for n1. Same checksums | The divider is not what limits the loop; the FP scheduler and register file are. A GCC note: it turns `(c ? a : b) / (c ? d : e)` back into two divisions, and also when the selects are separate statements but a condition on c follows the division (it copies the division into both branches). Only `scale * (num / den)`, with every select before the division, kept one division. |
| n5 (on n1 + p4): the firing edges' (r, k) gathered in two registers across the blocks of the scan (a rotation by the number already pending, then a blend), their negatives counted when 8 are pending and once at the end, so the math runs once per 8 firing edges instead of once per 8 edges | lymph, one thread: cycles 2.641e10 against 2.625e10; instructions −0.6 %, mispredicted branches +2.8 %. pbmc_cross initialization at one thread 0.421 against 0.445 s (busy node). Same checksums | The rotation and blends cost about as much as the math they save on the main level (3 blocks per node, about 7 firing edges), and the branch when 8 are pending mispredicts. Only the initialization gains a little. Not worth the code. |
| n1ps1: GCC's instruction scheduling before register allocation for the kernels (`-fschedule-insns -fsched-pressure`) | lymph, one thread, Rome: cycles 2.610e10 against 2.653e10 for the same code without it; the spread between runs on the busy node is about 1.5 %. Same checksums | Within the noise. The hope was that independent work placed between the steps of a block's chain would keep the FP scheduler from filling with one chain. |
| 16 lanes on Zen 4: AVX-512, 16-wide blocks (`-mprefer-vector-width=512`) | Siena, lymph 6.68 s against 6.40 s; pbmc_cross 3.60 against 3.37 s; lung_zoom 0.88 against 0.86 s | Zen 4 executes 512-bit operations as two 256-bit halves, so there is no extra throughput. Longer blocks also mean more padding per short row. The 512-bit width might pay on Skylake-SP or Sapphire Rapids (not measured). |

The perf counters of m1, v6 and v7 (lymph, one thread, Rome):

| | m1 (kept) | v6 | v7 |
|---|---|---|---|
| cycles | 2.87e10 | 3.05e10 | 3.19e10 |
| instructions | 4.47e10 | 4.56e10 | 3.98e10 |
| mispredicted branches | 1.18e8 | 1.20e8 | 7.2e7 |
| STLI | 9.1e7 | 2.07e8 | 2.1e7 |
| FP register file full | 4.43e9 | 2.65e9 | 2.40e9 |
| FP scheduler full | 1.73e9 | 2.69e9 | 9.23e9 |
| reorder buffer full | 3.64e9 | 4.06e9 | 3.48e9 |
| store queue full | 5.6e7 | 8.34e8 | 8.97e8 |

Counters of c1 and p2 against their baseline s1 (325a941, the vector scan), lymph, one thread, Rome:

| | s1 (kept) | c1 | p2 |
|---|---|---|---|
| cycles | 2.73e10 | 2.74e10 | 2.90e10 |
| instructions | 3.57e10 | 3.54e10 | 3.82e10 |
| mispredicted branches | 1.18e8 | 1.24e8 | 1.50e8 |
| STLI | 1.84e8 | 1.80e8 | 1.70e8 |
| FP register file full | 4.44e9 | 4.58e9 | 3.98e9 |
| FP scheduler full | 2.34e9 | 2.70e9 | 2.40e9 |
| reorder buffer full | 4.07e9 | 3.82e9 | 3.36e9 |
| integer register file full | 7.4e7 | 5.90e8 | 5.93e8 |
| store queue full | 8.5e7 | 1.42e8 | 4.05e8 |

s1 has twice the STLI of m1 (1.84e8 against 9.1e7). The first guess was the packed indices that the copy loop
reads back one by one; c3 removed a similar buffer with little effect, so a 32-byte store forwards to 4-byte loads
well enough. The cause was the count of the negatives: it loaded r and k 8 at a time, each load put together from
several overlapping 32-byte stores of the scan and the scalar padding stores. n1 (Kept) counts in the scan instead:
STLI 1.67e8 → 4.7e7.

## Considered but not tried

| idea | why not |
|---|---|
| Tabulate the force as a function of the squared distance, instead of computing polynomials | Each lane would need 3 or 4 table loads. Gathers are slow on Zen 2 (v5), and FP-side loads fill the scheduler (v7). |
| Compute the attraction once per symmetric pair | One thread would have to write the other cell's gradient, which is owned by another thread: atomics or a second pass. |
| Number the cells in the coarsening order (locality) | It only helps the partner loads, and x1 shows that all random access together costs 0.15 s of 8.5 at 122k cells. |
| Edge weights in half precision | The plan says "test, then decide". Decided without a test: the weights (as r = w / w_max) are read only by the scan, in order, which the hardware prefetches, and the kernel is limited by the force math (see the model above), not by memory. And r in half precision (11-bit mantissa) would move the epochs in which edges fire, against up to 500 epochs: a change of results, not only of rounding. |
| Hub selection in parallel (the `nth_element` and the sort of the parts in `coarsen`) | Serial, but small: a guess of 2 to 3 ms of level 1's 41 ms at 16 threads on lymph (not measured), under 0.5 % of a run. |
| AVX-512's `vgetexpps`/`vgetmantps` and `vscalefps` for log2 and exp2 on Zen 4 and Skylake-SP | They would replace only the bit manipulation around the polynomials, a few cycles of a chain of about 150; and the force loop would have to be written with intrinsics. |

## Threads and NUMA nodes

The Rome nodes here have one EPYC 7502 (32 cores) split into two NUMA nodes of 16 cores (CPUs 0-15 and 16-31),
with automatic NUMA balancing on (`/proc/sys/kernel/numa_balancing` = 1). A Slurm allocation often takes CPUs
from both nodes.

Job 54646440 on sh03-01n54 had 16 CPUs: 6-13 on node 0, and 16-19 and 21-24 on node 1. Each run below is one
process of s1 (325a941) under `taskset`. Numbers are prune + initialization + layout, one per repeat:

| run | lymph | lung_zoom |
|---|---|---|
| 16 threads, unbound (the default) | 10.97, 2.68, 3.83 s | 5.61, 6.28 s |
| 16, pinned (`OMP_PROC_BIND=close OMP_PLACES=cores`) | 0.66, 0.66, 0.67 s | 0.11, 0.11 s |
| 16, threads sleep at barriers (`OMP_WAIT_POLICY=passive`) | 0.80, 0.78 s | 0.16, 0.18 s |
| 16, shorter spinning (`GOMP_SPINCOUNT=10000`) | 1.22, 1.13 s | 0.54, 0.54 s |
| 16, unbound, memory interleaved over both nodes (`numactl --interleave=all`) | 9.42, 3.62 s | 6.12, 4.20 s |
| 8 on one node, unbound | 1.13, 1.15 s | |
| 8 split 4 + 4 over the two nodes, unbound | 13.22, 9.85, 1.16 s | |
| 8 split 4 + 4, pinned | 1.15, 1.15 s | |

All checksums were identical.

**What happens.** `bench/threadmap.py` samples every 0.3 s which CPU each thread last ran on. In an unbound
16-thread run, 0.6 s in, 13 of the 16 threads were on node 0's 8 CPUs, and 5 CPUs held two threads each. The
scheduler took about 3 s to get back to 8 + 8. While two threads share a CPU, the other 14 spin at every barrier
(libgomp spins about 300,000 times before it sleeps) until the slower one of the pair gets its time slice. An
epoch then takes tens of milliseconds instead of 2.4. Once the threads are spread out, the layout runs at full
speed: in the second unbound repeat the layout took 0.474 s. So the damage depends on how long the bad
placement lasts: 1.2 to 13 s on lymph within one job.

**Conclusions.**
- The cause is the span over two NUMA nodes, not the number of threads. 8 threads on one node never failed. 8
  threads split over two nodes failed 2 times out of 3.
- It is not where the memory is. Interleaving the pages over both nodes changes nothing. The threads themselves
  are pulled to one node, most likely by the scheduler's wake-up placement or by NUMA balancing.
- Pinned threads never fail, and they are the fastest: lymph 0.66 s at 16 threads against 1.13 s at 8.
- Threads that sleep at barriers (passive) make it harmless without pinning. They cost 20 % on lymph (0.79 s) and
  50 % on lung_zoom (0.17 s against 0.11 s) compared with pinned threads.
- A pool task of eca-rsi runs under `taskset` with one unbound thread per CPU. That is exactly the failing case
  whenever the task's CPUs span both nodes.

**Earlier observations, the same cause.**
- sh03-01n13, CPUs 0-12 and 29-31 (both nodes): times jumped around for all builds. pbmc_cross took 0.96 to
  10.2 s, and CPU time was 12 to 15 times the wall time.
- sh03-01n25, CPUs 8-23 (both nodes), job 54642296: lymph at 16 unbound threads took 5.73 s (19bb0fd) and 10.83 s
  (s1), against 0.84 and 0.66 s pinned. At 8 threads (CPUs 8-15, one node), pinning changed nothing.
- sh03-01n43: 16 threads scaled normally. That allocation was probably inside one node; its CPUs were not
  recorded.

**Inside one NUMA node, too.** In job 54648098 (sh03-01n13), 8 unbound threads on CPUs 0-7, all on node 0, took
more than 1.3 times as long as 8 pinned threads in 9 of 36 runs. The slow runs include the committed builds:
pbmc_cross 2.62 s against 0.57 s, lung_zoom 4.50 s against 0.15 s, lung_zoom with s1 0.21 against 0.16 s. A single
phase blows up (lung_zoom's level-1 layout 0.494 s against 0.008 s). Short parallel regions suffer most, so the
more of the initialization runs in parallel, the more often an unbound run hits it. Pinned runs never did.

**Why not just set `OMP_PROC_BIND` for the process.** libgomp reads it when it loads and pins the loading thread
at once. With `taskset -c 12-15` and `OMP_PROC_BIND=close OMP_PLACES=cores`, Python's main thread had CPUs 12-15
before `import eca_umap` and only CPU 12 after it. It kept that after the layout, and a thread started afterwards
inherited CPU 12 alone. Every thread pool another library starts later would then share one core.

**Decision (2026-12-03): eca-umap pins its own threads, for the duration of a call.** The plan said eca-umap
would not touch CPU affinity. That rule came from brisc and eca-harmony, whose imports widen the CPU set to the
whole job. Pinning inside the caller's set is a different thing, and the measurements above leave no real
alternative: passive waiting costs 20 to 50 %, and leaving it to the caller leaves every pool task exposed. The
rule, in `api.cpp` (`Pin`):
- Only when the team has one thread per CPU of the calling thread's set, as in a pool task, where cellgraph's
  `threads()` is the size of the set. Thread t then runs on the t-th CPU of the set.
- With fewer threads than CPUs, nothing is pinned. On a shared machine the scheduler can then keep the threads
  off busy CPUs. (The first version pinned to the first CPUs of the set whatever the count, and the test suite
  went from 11 s to 31 s on a busy shared compute node. I blamed CPUs that other work was using. It was most
  likely the bug described below: the fixed version runs the suite in 12.8 s.)
- While pinned, every parallel region runs with the whole team or with one thread (`team()` in `eca_umap.hpp`),
  so that libgomp keeps the same threads for the whole call (see the bug below).
- At the end of the call, also after an error, every thread gets the caller's set back. The set is never widened
  or narrowed. A thread started afterwards gets the full set (checked).
- `pin_threads=False` turns it off. Two calls at the same time in one process would pin to the same CPUs; they
  should pass False.
- Not through `OMP_PROC_BIND`, for the reason above.

**The first pinning (48ee9a8) stacked the threads on one CPU.** Job 54649409 (sh03-01n17, CPUs 0-15, one node)
was meant to confirm it, and timed out instead: lymph at 16 pinned threads took 112.6 s against 0.72 s unpinned,
pbmc_cross at 8 pinned threads on CPUs 0-7 48.2 s. On the session node, lung_zoom at 4 threads on CPUs 12-15 took
15.7 s pinned against 0.69 s unpinned; `/proc/<pid>/task/*/status` showed three of the four threads allowed CPU 12
alone. The cause is in libgomp. A parallel region with fewer threads than the one before ends the threads it
leaves out, and a later, larger region starts new ones (a small program printing thread ids showed it; regions
with one thread leave the pool alone). A new thread inherits the affinity of the thread that starts it, which is
the calling thread, pinned to the first CPU. The kernel, the label propagation and the prune choose their thread
counts by the size of the work, so this happened in every run. `OMP_PROC_BIND=close` (the measurements above) did
not have the problem: libgomp keeps and binds its threads itself then.

Fix: while pinned, `team(T)` gives every region with T > 1 the whole team, and regions of one thread stay serial.
The sizes of the chunks are still computed from T. Also: no pinning when called from inside a parallel region, or
when the runtime gives a smaller team (a thread limit). The test `test_pinned_threads_each_keep_a_cpu_of_their_own`
samples `/proc/self/task` during a pinned call and fails if two threads are pinned to the same CPU. It fails with
the old code and passes with the fix. Layouts are the same bit for bit (checksums; `check_threads.py` 1, 2, 3, 16
threads). The tests that should have caught it checked only that the caller's CPU set comes back afterwards.

**Measured after the fix** (job 54651878, sh03-01n23: 16 CPUs, 2 on NUMA node 0 and 14 on node 1; 313bc83,
prune + initialization + layout, three repeats each; all checksums identical):

| run | lymph | pbmc_cross | lung_zoom |
|---|---|---|---|
| 16 threads, pinned by eca-umap | 0.616, 0.618, 0.618 s | 0.335, 0.333, 0.336 s | 0.096, 0.096, 0.096 s |
| 16, `OMP_PROC_BIND=close`, not pinned by eca-umap | 0.622, 0.624, 0.620 s | 0.347, 0.348, 0.350 s | 0.111, 0.110, 0.111 s |
| 16, not pinned (`pin_threads=False`) | 0.883, 0.865, 0.873 s | 0.448, 0.618, 0.680 s | 0.431, 0.360, 1.240 s |
| 8 on 16 CPUs (fewer threads than CPUs: not pinned) | 1.092, 1.119, 1.093 s | 0.595, 0.601, 0.596 s | 0.166, 0.165, 0.165 s |
| 8 pinned, on 8 CPUs of node 1 | 1.090, 1.088, 1.093 s | 0.574, 0.576, 0.577 s | 0.157, 0.158, 0.158 s |

- eca-umap's pinning is as fast as libgomp's own binding on lymph and faster on the smaller sets, because a
  pinned team runs every parallel region with all its threads: the initialization of lung_zoom took 0.025 s
  against 0.039 s.
- Without pinning, the initialization took 0.29 to 1.15 s instead of 0.025 to 0.13 s; the main layout was hit
  less (lymph 0.470 s either way).
- 8 threads with 16 CPUs to choose from were as fast as 8 pinned threads, within 5 %: leaving spare CPUs unpinned
  costs little.

**Why unpinned teams are slow** (job 54656375, Siena 8224P, 8 CPUs on one NUMA node; the build of lp with a
switch that keeps the whole team in every region without pinning; initialization, best of 3):

| run | lymph | pbmc_cross | lung_zoom |
|---|---|---|---|
| 8 threads, pinned | 0.167 s | 0.103 s | 0.027 s |
| 8, not pinned | 0.695 s | 0.646 s | 0.224 s |
| 8, not pinned, the whole team in every region | 0.302 s | 0.332 s | 0.298 s |
| 8, not pinned, `OMP_WAIT_POLICY=passive` | 0.195 s | 0.122 s | 0.034 s |
| 8, not pinned, whole team, passive | 0.186 s | 0.119 s | 0.032 s |
| 4 on the 8 CPUs, not pinned | 0.238 s | 0.137 s | 0.033 s |

- Threads that sleep while they wait are almost as fast as pinned ones; keeping the same threads for every region
  is not enough. So the cause is the spinning: an idle libgomp thread spins on its CPU for a while before it
  sleeps, and when the scheduler has put two of our threads on one CPU, a region waits for a time slice. With
  spare CPUs (4 threads on 8) the scheduler moves them apart and nothing is lost.
- The main layout was not hit (lymph 0.687 to 0.700 s in all five runs of 8 threads): its regions are long.
- Nothing to change. Pinning covers the case where it happens, one thread per CPU. A library cannot set
  `OMP_WAIT_POLICY` (libgomp reads it when it loads), and setting it for the whole process would slow down other
  OpenMP code in it.
- The same pattern is in the unpinned rows above and in jobs 54652609 and 54652615: the initialization 2 to 36
  times slower than pinned, the layout not.

**Parallel prune (q1, uncommitted).** Max, per-row counts and per-row copies in parallel from 65,536 edges per
thread; same checksums.
- At 16 pinned threads: prune 0.016 → 0.008 s.
- At 8 unbound threads on one node: the prune took 0.040 to 0.044 s, and the initialization was slower too (0.28
  to 0.34 s against 0.21 to 0.23 s). Total 1.23 to 1.29 s against 1.13 to 1.15 s. Most likely the spinning
  threads described above.
- In job 54648098 (pinned, and 8 unbound on one node), the prune took 0.005 to 0.011 s against 0.016 s serial, in
  every run kind. Committed with the initialization changes.

## Agreement with umap-learn 0.6

These checks were made while porting. Each change above has to keep them.

- **Fuzzy graph**: bit-identical to umap-learn 0.5.12 and 0.6.0 on lung_zoom and lymph, with both settings of
  fix_self_nn. Getting there took one fix: numba runs the σ bisection of smooth_knn_dist in float64. A float32
  bisection made 31 of the first 2,000 rows differ in the last bits. Computing exp in float64 and rounding the
  result to float32 did not fix it.
- **Coarsening**:
  - On lung_zoom every level is identical, up to the numbering of the parts.
  - On lymph, levels 2 to 4 are identical up to numbering. Level 1 has the same hub set, but a tie in degree at the
    boundary of the hub list is broken differently, and 559 labels differ.
  - Why the tie breaks differently: scipy sums each row's weights in another order, so 64,897 of 122,695 float32
    degrees differ in the last bit.
  - umap-learn's propagation, given our hub numbering, gives exactly our labels, so the propagation itself is exact.
- **Learning-rate schedules**: within 2.8e-17. **Expansion**: within 9.5e-9. **Procrustes rotation**: within 6e-8.
- **Closed-form edge schedule** against the counters, on 200,006 edges:
  - 200 epochs: firings differ on 1 edge, by 1; negatives on 6 edges, by at most 3. Total firings 19,771,424
    against 19,771,425.
  - 500 epochs: firings are identical; negatives differ on 6 edges.
- **Kernel against the port** on the same schedule:
  - after 32 epochs, at most 1.7e-5 on a layout 41.6 wide; median 0 (before lp).
  - With lp's math: 1.7e-3 after one epoch, 4.6e-3 after 32; median 4.8e-6. The largest differences are at cells
    whose forces nearly cancel: Adam divides the first moment by the root of the second plus 1e-4, so a step is
    about ±α unless the gradient is near 1e-4, and there a relative error of 1e-4 in forces that sum to about 0.1
    moves the step by about 1e-3. Most cells take a full step and agree to the last bit after one epoch.
  - With hard negatives (`negative_selection_range` 2,000 on lung_zoom), they agree as closely up to 16 epochs
    (5e-5), then part ways: 0.32 after 32 epochs, median 0.012. The build of 19bb0fd does the same (0.26, median
    0.008). Each epoch ranks the cells by a projection of their coordinates, and a difference of 1e-5 swaps cells
    that are nearly tied. A swapped cell draws its negatives from a shifted window, and the dynamics amplify that.
    Only the first 16 epochs check the arithmetic there. With lp's math they part ways after 2 to 4 epochs (0.077
    after 4).
  - Against the port with per-edge counters, the difference grows to 2.0 after 32 epochs. The two schedules differ
    on a few edges and the layout's dynamics amplify that, so this comparison cannot check the arithmetic.

## Quality and speed against umap-learn 0.6 and brisc

**Quality.** Same graph and parameters (min_dist 0.5), 5 seeds each, Rome, kernel of 19bb0fd. The test is whether
eca-umap's mean falls inside umap-learn's own range over its 5 seeds. The metrics:

- knn: share of the 15 nearest neighbours kept in 2D;
- purity: Leiden purity of 2D neighbourhoods (the pipeline's msp_leiden_r1.0);
- rho: Spearman correlation of distances between cluster centres;
- span: the 5–95 % span of the layout;
- edge: weighted median edge length.

| data | knn | purity | rho | span | edge |
|---|---|---|---|---|---|
| lung_zoom | in | in | in | in | in |
| pbmc_T | in | in | in | in | in |
| lung_cross | in | in | in | in | in |
| pbmc_cross | in | in | in | in | in |
| lymph | in | above (eca 0.856, umap-learn 0.791 to 0.855) | below (eca mean 0.503, umap-learn 0.506 to 0.548) | in | in |

brisc (umap-learn 0.5's algorithm) has a lower rho on every dataset: 0.19 on lymph, against 0.52 for umap-learn
0.6.

Lymph again with 10 seeds each, kernel of 3f18e85 (dev partition, 4 CPUs, job 54654030). Every eca-umap mean now
falls inside umap-learn's range:

| metric | umap-learn 0.6, mean [min, max] | eca-umap, mean [min, max] |
|---|---|---|
| knn | 0.0468 [0.0458, 0.0473] | 0.0470 [0.0465, 0.0477] |
| purity | 0.842 [0.787, 0.866] | 0.851 [0.836, 0.864] |
| rho | 0.526 [0.505, 0.567] | 0.542 [0.502, 0.561] |
| span | 17.78 [16.93, 19.53] | 17.44 [16.91, 18.41] |
| edge | 0.0219 [0.0199, 0.0230] | 0.0223 [0.0211, 0.0231] |

The two exceptions of the 5-seed run were seed noise. A single seed's rho ranges from 0.50 to 0.56 in both
programs, so a mean of 5 seeds can miss by as much as it did. The kernels between 19bb0fd and 3f18e85 change only
rounding.

**lp's math** (dev partition, 4 CPUs, jobs 54656277, 54656282 and 54661219; `bench/quality.py`'s metrics, run
for one build and a range of seeds at a time). 10 seeds each of lp and of 3f18e85 on the five datasets;
umap-learn's seeds 5 to 9 added to the 0 to 4 above. All 25 means of lp fall inside umap-learn's range, as do
those of 3f18e85. The largest difference between the two eca-umap builds was lymph's rho, 0.513 against 0.542
(Mann-Whitney p 0.03 over 10 seeds), so lymph got 20 more seeds of each build and 10 more of umap-learn:

| lymph, mean [min, max] | umap-learn 0.6, 20 seeds | eca-umap 3f18e85, 30 seeds | eca-umap lp, 30 seeds | p, lp against 3f18e85 |
|---|---|---|---|---|
| knn | 0.0468 [0.0458, 0.0477] | 0.0472 [0.0461, 0.0482] | 0.0472 [0.0462, 0.0481] | 0.89 |
| purity | 0.848 [0.787, 0.868] | 0.850 [0.836, 0.864] | 0.852 [0.834, 0.872] | 0.37 |
| rho | 0.526 [0.466, 0.567] | 0.528 [0.478, 0.564] | 0.518 [0.466, 0.562] | 0.08 |
| span | 17.58 [16.93, 19.53] | 17.57 [16.91, 18.52] | 17.53 [16.90, 18.32] | 0.76 |
| edge | 0.0222 [0.0199, 0.0233] | 0.0222 [0.0210, 0.0231] | 0.0222 [0.0212, 0.0231] | 0.72 |

Over 30 seeds the rho difference is 0.011, half of one seed's spread (umap-learn's sd 0.023), and not
significant. The first 10 seeds of 3f18e85 happened to be high: its seeds 10 to 29 average 0.522. Both builds keep
slightly more neighbours than umap-learn (0.0472 against 0.0468, p 0.01 to 0.02), as before lp.

**Speed and memory.** Same job, one process per run.

| data | eca-umap 1 thread | eca-umap 16 threads | umap-learn 0.6, 1 thread | umap-learn 0.6, 16 threads | brisc (single-threaded) |
|---|---|---|---|---|---|
| lung_zoom | 1.33 s | 0.27 s | 8.39 s | 1.01 s | 5.03 s |
| pbmc_cross | 5.55 s | 0.61 s | 40.3 s | 3.98 s | 20.5 s |
| lymph | 10.07 s | 0.98 s | 73.6 s | 7.10 s | 37.5 s |

On lymph, peak memory above the Python process was about 90 MB for eca-umap, about 270 MB for brisc and about
370 MB for umap-learn.

eca-umap alone at 3f18e85, through Python (`bench/speed_driver.py`), Rome 7502, 16 CPUs, pinned threads (job
54653899; the 1- and 16-thread runs repeated within 3 %):

| data | 1 thread | 2 | 4 | 8 | 16 | peak memory above the process, 1 / 16 threads |
|---|---|---|---|---|---|---|
| lung_zoom (17,756) | 1.04 s | 0.60 s | 0.37 s | 0.23 s | 0.17 s | 23 / 29 MB |
| pbmc_cross (67,573) | 4.02 s | 2.12 s | 1.19 s | 0.66 s | 0.44 s | 59 / 82 MB |
| lymph (122,695) | 7.86 s | 4.00 s | 2.18 s | 1.18 s | 0.68 s | 90 / 125 MB |

The same at 48c1ccd (lp, n4), 1 and 16 threads, two runs each (job 54661669, sh03-01n17, CPUs 0-15 on one NUMA
node): lung_zoom 0.886 and 0.887 s / 0.151 and 0.163 s; pbmc_cross 3.734 and 3.735 s / 0.372 and 0.379 s; lymph
6.872 and 6.895 s / 0.613 and 0.629 s. Peak memory unchanged.

**Inside eca-rsi's `cellgraph.graph()`** (the step that builds the graph, the Leiden clusterings and the UMAP; job
54662078, Rome, 16 CPUs; eca-rsi unchanged, its steps timed one by one by `graphtime.py` in the run directory, with
the image's umap-learn 0.5.12, as in production; seconds):

| step | lymph (122,695) | pbmc_cross (67,573) | lung_zoom (17,756) |
|---|---|---|---|
| import brisc | 0.9 to 1.7 | 0.85 | 0.85 |
| brisc's neighbour search | 0.66 | 0.31 | 0.23 |
| scanpy's graph (`sc.pp.neighbors`), first call in a process: import umap-learn, then numba compiles | 6.7 + 3.6 | 6.3 + 3.4 | 6.4 + 3.3 |
| the same, later calls | 0.66 | 0.35 | 0.08 |
| Leiden at 0.3, 1.0 and 2.0 (igraph, one thread) | 6.6 + 6.8 + 6.7 | 3.6 + 3.7 + 3.6 | 0.65 + 0.57 + 0.56 |
| brisc's UMAP (today) | 37.7 | 20.6 | 5.0 |
| eca-umap on scanpy's graph | 0.62 | 0.41 | 0.17 |
| `eca_umap.fuzzy_graph(fix_self_nn=True)` on brisc's neighbours | 0.08 | 0.04 | 0.01 |

- `eca_umap.fuzzy_graph` on brisc's neighbours gives scanpy's connectivities bit for bit on all three datasets
  (same pattern, same float32 values; also with umap-learn 0.6), so the Leiden clusterings cannot change. The plan
  made that the condition for building the graph in eca-umap.
- With eca-umap's UMAP, the graph would save about 10 s per process. Lymph's `graph()` would go from about 70 s to
  about 23 s, and lung_zoom's from about 18 s to about 3 s.
- What is left after that is Leiden: 20 of lymph's 23 s, on one thread.
- Not yet measured inside a pool task, whose numba caches are set up differently. umap-learn 0.5.12's import took
  6.3 to 6.7 s in every run here; umap-learn 0.6 with pynndescent 0.7 (the run directory's copy) took 1.5 to 1.7 s.

## Groups thrown far from the rest (2026-12-04)

Found on the example figure for the README: pbmc3k and the lymph node, each laid out by umap-learn 0.6's default
(the 0.5 layout), by its new layout and by eca-umap, on the same graph, min_dist 0.5, seed 0. Rome, 16 CPUs, job
54663184; `fig_layouts.py` and `fig_plot.py` in the run directory. On the lymph node, umap-learn's new layout and
eca-umap both put the myeloid and mast cells, about 3,000 of 122,695, far from everything else. The rest of the
layout ends up in a corner of the picture. The 0.5 layout does not do this, and neither does brisc. On pbmc3k the
three layouts look alike.

The quality comparison above missed it: its span is the 5–95 % range, which a few percent of cells far out do not
move. `bench/quality.py` now also reports two more measures. Let r be each cell's distance from the layout's median
and r90 its 90th percentile. Then:

- reach = max r / r90;
- far = the share of cells beyond 3 × r90.

**How often.** Five datasets, seeds 0 to 2. Each cell gives reach (range over the seeds) / far. Sources:

- umap-learn and brisc: Rome, 16 CPUs, job 54664213, `initvar.py`;
- eca-umap: dev partition, 4 CPUs, job 54663965, `farjob.py`.

| data | brisc | umap-learn, 0.5 layout | umap-learn, new layout | eca-umap | umap-learn new, PCA init | umap-learn new, coarse repulsion 1 |
|---|---|---|---|---|---|---|
| lung_zoom | 1.25 / 0 | 1.23–1.24 / 0 | 7.36–8.03 / 4.6 % | 7.61–7.66 / 4.6 % | 3.45–3.46 / 3.9 % | 8.05–8.31 / 4.6 % |
| pbmc_T | 1.31 / 0 | 1.28–1.32 / 0 | 1.78–1.92 / 0 | 1.74–1.85 / 0 | 1.86–1.87 / 0 | 1.84–1.89 / 0 |
| lung_cross | 1.23 / 0 | 1.14–1.17 / 0 | 2.10–2.19 / 0 | 2.21–2.36 / 0 | 2.13 / 0 | 2.12–2.23 / 0 |
| pbmc_cross | 1.44 / 0 | 1.43–1.50 / 0 | 1.71–1.78 / 0 | 1.76–1.85 / 0 | 2.29–2.31 / 0 | 1.74–1.82 / 0 |
| lymph | 1.37 / 0 | 1.46–1.57 / 0 | 9.41–10.11 / 2.8–2.9 % | 7.07–8.39 / 2.5 % | 4.75–4.77 / 1.9 % | 8.86–10.78 / 2.5–2.9 % |

The new layout does this on two of the five datasets:

- lung_zoom: one Leiden cluster of 808 cells;
- lymph: myeloid and mast cells, about 3,000 cells.

eca-umap throws out as many cells as umap-learn on lung_zoom (4.6 % at every seed) and slightly fewer on lymph
(2.5 % against 2.8 to 2.9 %).

**Where it comes from** (lymph, seed 0, `initcheck.py`). The graph is one connected component, also after
pruning. The myeloid and mast cells have 2.9 % of their edge weight to other cells. umap-learn's recursive
initialization, made exactly as `simplicial_set_embedding` makes it, already puts these cells at a median distance
of 103.6 from the layout's median. That is 8.3 × r90, with 3,522 cells beyond 3 × r90. After the 200 Adam epochs
they are at 102.8 (umap-learn) and 96.0 (eca-umap). So the initialization throws them out, and the main
optimization neither causes it nor repairs it.

**Options umap-learn 0.6 has itself:**

- `recursive_repulsion_strength` 1 instead of 4 at the coarse levels changes nothing. A likely reason, not checked
  level by level: Adam's step hardly depends on the size of a steady force, so a weaker push moves a group as far.
  (This guess turned out wrong: an optimizer without per-point normalisation keeps the groups as far out. No
  optimizer moves a group that is out of contact with the rest; see "More compact".)
- `init="pca"` with Adam halves the reach on lung_zoom and lymph, but 3.9 % and 1.9 % of the cells stay beyond
  3 × r90.
- `init="spectral"` with Adam was not tried.

**Quality of the variants**, same job. rho is the Spearman correlation of distances between Leiden centres, data
against layout, range over seeds 0 to 2. The other measures:

- knn: the new layout and its variants keep slightly fewer neighbours than the 0.5 layout on lung_zoom (0.155 to
  0.161 against 0.165 to 0.167) and on lung_cross (0.146 to 0.150 against 0.160 to 0.162), about as many
  elsewhere;
- purity: about the same, except on lung_cross, where the new layout's is a little lower (0.917 to 0.926
  against 0.931 to 0.934).

| data | brisc | 0.5 layout | new layout | PCA init | coarse repulsion 1 |
|---|---|---|---|---|---|
| lung_zoom | 0.491 | 0.530–0.575 | 0.526–0.563 | 0.546–0.571 | 0.532–0.551 |
| pbmc_T | 0.843 | 0.835–0.844 | 0.879–0.903 | 0.911–0.913 | 0.890–0.906 |
| lung_cross | 0.326 | 0.290–0.307 | 0.377–0.410 | 0.429–0.444 | 0.370–0.381 |
| pbmc_cross | 0.421 | 0.396–0.430 | 0.380–0.499 | 0.615–0.619 | 0.394–0.502 |
| lymph | 0.193 | 0.183–0.216 | 0.506–0.511 | 0.686–0.688 | 0.493–0.513 |

**Neither layout keeps the distances.** Lymph, seed 0: distance of each group's centre from the T cells' centre,
in units of the T–B distance.

| | B | plasma | NK | myeloid | mast | fibroblast / stromal |
|---|---|---|---|---|---|---|
| Harmony coordinates (the data) | 1.00 | 1.29 | 1.24 | 2.43 | 2.78 | 3.24 |
| umap-learn, 0.5 layout | 1.00 | 0.63 | 0.80 | 1.01 | 1.26 | 0.68 |
| umap-learn, new layout | 1.00 | 0.76 | 0.69 | 6.32 | 5.17 | 0.45 |
| eca-umap | 1.00 | 0.70 | 0.67 | 5.58 | 4.68 | 0.26 |

- The 0.5 layout pulls the myeloid cells in next to the lymphocytes: 1.0 against 2.4 in the data.
- The new layout pushes them out about 2.5 times too far.
- Neither keeps the fibroblasts where they are.
- The new layout's higher rho comes from ranking distances better overall, not from keeping the far groups at the
  right distance.

**What it means for eca-rsi** (read in the code, not measured). These all read the layout's coordinates:

- zoom-in's islands: `umap_islands` in zmip/plan.py, the components of a kNN graph of the 2D layout;
- standissect's fragments: Leiden on the 2D layout;
- the UMAP figures the agents read.

A group thrown out in pieces along a line, as on the lymph node, would come out as several islands or fragments.

### Where in the initialization, and the fix

**The coarsest level.** `levels.py` traces umap-learn's recursive initialization of the lymph node (seed 0) level
by level. It records the layout before and after each coarse Adam run and after each expansion, all mapped back to
the cells. The coarsest level has 479 parts and is placed straight from the PCA anchor. There the myeloid and mast
cells are already at 10.8 × r90 (median). The first coarse Adam run (gamma 4) brings them in to 8.1 × r90, and
the later levels keep them about there: 8.3 × r90 at the end.

**Why the anchor puts them there** (`pca_axis_ratio.py`). The anchor and the coarsest level are both scaled one
axis at a time:

- the anchor: each axis to [0, 10];
- the coarsest level: each axis to the same 5–95 % range.

On the lymph node the PCA's second axis is the myeloid cells against all the others. Their centre lies 43.4 out
along it, while all cells span only 7.6 on that axis (5–95 %), against 23.7 on the first axis. Giving both axes
the same range stretches the second axis 3.1 times relative to the first, and the group goes out with it:

| | PCA as it is | each axis scaled by itself |
|---|---|---|
| lymph: group's median distance / r90 | 3.4 | 9.9 |
| lung_zoom: cluster 14's median distance / r90 | 3.0 | 5.7 |

umap-learn's own final rescale of the initialization (`init_rescale="isotropic"`) already uses one factor, the
geometric mean of the two ranges.

**The fix**, two places, both one factor for both axes:

- `eca_umap._anchor`: scale into [0, 10] by the larger of the two ranges;
- `base_case` in src/init.cpp: the geometric mean of the two 5–95 % ranges, as in the final rescale.

The same change patched into umap-learn (`isopatch.py`, `isoproto.py`, job 54665883) gives the same results as
in eca-umap. The tables below are eca-umap's.

**Regression test** `test_a_group_on_an_axis_of_its_own_stays_near` (synthetic data; the same case is in
`synth_far.py`). Two blobs, plus 100 points 40 out along an axis of their own, tied to one blob by a thin bridge.
The far blob sits at 4.9 to 6.1 × r90 before the fix and at 2.9 to 3.3 after (seeds 0 to 2). The test asserts a
reach below 4: it fails before the fix and passes after. Suite: 21 passed.

**How far the groups go now** (Rome, job 54666202, seeds 0 to 9; before = 48c1ccd, seeds 0 to 2):

| data | reach before | reach after | far before | far after |
|---|---|---|---|---|
| lung_zoom | 7.61–7.66 | 3.47–3.74 | 4.6 % | 4.2 % |
| pbmc_T | 1.74–1.85 | 1.54–1.74 | 0 | 0 |
| lung_cross | 2.21–2.36 | 2.15–2.40 | 0 | 0 |
| pbmc_cross | 1.76–1.85 | 2.14–2.62 | 0 | 0 |
| lymph | 7.07–8.39 | 2.93–3.31 | 2.5 % | 0 to 1.6 % |

**The groups now sit where the data has them.** Distance of a group's centre from a reference centre, in units of
the distance between two big groups. Lymph: myeloid from T, in T–B distances (`centre_ratios_lymph.py`). lung_zoom:
cluster 14 from the largest cluster, in units of the distance between the two largest (`centre_ratios_lung.py`).

| | lymph: myeloid | lymph: mast | lung_zoom: cluster 14 |
|---|---|---|---|
| Harmony coordinates (the data) | 2.43 | 2.78 | 12.3 |
| umap-learn, 0.5 layout | 1.01 | 1.26 | 3.1 |
| umap-learn, new layout | 6.32 | 5.17 | 30.1 |
| umap-learn's new layout, patched | 2.34 | 2.28 | 16.1 |
| eca-umap after the fix (seeds 0 to 2 for lymph) | 2.19–2.28 | 2.11–2.38 | 16.9 |

So the fix removes an exaggeration of about 2.5 times. It does not make these groups look near: they are far from
the rest in the data too. On the lymph node the myeloid cells also still lie in a few pieces along a line, one
piece per subtype at its own distance on the PCA's second axis.

**Quality against umap-learn's new layout** (10 seeds each; `isocmp.py`). Each mean is tested against
umap-learn's range over its 10 seeds:

- knn and purity: inside the range on every dataset, except lymph's knn, which is above it (0.0477 against
  0.0458 to 0.0473).
- rho: inside on lung_zoom, lung_cross and pbmc_cross; above on pbmc_T (0.913 against at most 0.909); below on
  lymph (0.503 against at least 0.505). pbmc_cross's rho rose from 0.435 (before the fix) to 0.546.
- span and edge: outside on lung_zoom and lymph (lymph: span 19.8 against 16.9 to 19.5, edge 0.0196 against
  0.0199 to 0.0230). These two describe the layout's shape, which changed on purpose there.

Lymph with 30 seeds (`lymph30_iso.py`; seeds 10 to 29 in job 54666753), against umap-learn's 20 and eca-umap
before the fix (30):

| lymph, mean [min, max] | umap-learn 0.6, 20 seeds | eca-umap before, 30 seeds | eca-umap after, 30 seeds | p, after against umap-learn |
|---|---|---|---|---|
| knn | 0.0468 [0.0458, 0.0477] | 0.0472 [0.0462, 0.0481] | 0.0478 [0.0468, 0.0485] | < 0.001 |
| purity | 0.848 [0.787, 0.868] | 0.852 [0.834, 0.872] | 0.852 [0.818, 0.864] | 0.69 |
| rho | 0.526 [0.466, 0.567] | 0.518 [0.466, 0.562] | 0.492 [0.456, 0.528] | < 0.001 |
| span | 17.58 [16.93, 19.53] | 17.53 [16.90, 18.32] | 19.86 [19.23, 21.83] | < 0.001 |
| edge | 0.0222 [0.0199, 0.0233] | 0.0222 [0.0212, 0.0231] | 0.0196 [0.0178, 0.0203] | < 0.001 |

**Where lymph's rho is lost** (`rhosplit.py`, seeds 0 to 2). The 351 pairs of the 27 Leiden clusters are split by
each cluster's majority type, and rho is computed within each class:

| rho | before the fix | after the fix |
|---|---|---|
| lymphoid–lymphoid pairs (253) | 0.27–0.37 | 0.26–0.34 |
| lymphoid–myeloid pairs (92) | 0.56–0.59 | 0.59–0.60 |
| all pairs | 0.50–0.56 | 0.46–0.52 |

No class of pairs got worse; only the mix of the classes did. Another way to see it: how often is a
lymphoid–myeloid pair longer than a lymphoid–lymphoid pair?

- the data: 84 %;
- umap-learn's new layout and eca-umap before the fix: 100 %;
- after the fix: 97 %;
- the 0.5 layout: 62 %.

Thrown far, the myeloid clusters are about equally far from every lymphoid cluster, which suits a rank
correlation. Back at their true distance, a 2D layout has them nearer some lymphoid clusters than others, and not
always the ones the data says.

**pbmc3k** (`fig_fixed.py`, `fig_review.py` → figs/umap-review.png in the run directory): the layout looks as
before.

**eca-rsi's UMAP steps on these layouts** (`downstream.py`, job 54668108; eca-rsi's code unchanged; seed 0).
Islands are zoom-in's `umap_islands`. The fragment counts are standissect-lite's minor siblings on the pipeline's
Leiden r1.0; msp uses its lowest resolution, and r1.0 stands in for it. Each cell gives islands / cells in
minor-sibling fragments.

| data | brisc (production) | eca-umap before | eca-umap after |
|---|---|---|---|
| lung_zoom | 4 / 5,865 | 3 / 5,063 | 3 / 5,354 |
| pbmc_T | 1 / 14,972 | 2 / 21,900 | 2 / 20,508 |
| lung_cross | 5 / 12,629 | 3 / 17,950 | 4 / 13,396 |
| pbmc_cross | 5 / 23,952 | 5 / 14,690 | 6 / 21,135 |
| lymph | 4 / 46,360 | 8 / 36,349 | 8 / 46,089 |

- The fragments go up and down against brisc with no direction.
- The islands change on the lymph node only, from 4 to 8. Its myeloid cells go from 92 % in one island (brisc) to
  64 % + 11 % + 8 % noise (before the fix) and 68 % + 11 % + 4 % noise (after; `islands.py`).

## More compact (2026-12-04)

**The request.** The owner looked at the fixed layouts and asked for more: groups loosely tied to the rest should
sit next to it, in one piece, as in the 0.5 layout. This shrinks distances the data has. For example, the lymph
node's myeloid cells are 2.4 T–B distances from the T cells in the data and about 1.0 in the 0.5 layout. The owner
accepted that. The owner also asked why Adam, the better optimizer, should give the worse look.

**Measures.** As in "Groups thrown far from the rest", plus:

- islands: zoom-in's `umap_islands` on the pipeline's Leiden labels;
- myeloid's largest island: the share of the lymph node's myeloid cells in their largest island (brisc: 92 %).

Seeds 0 to 2 unless said otherwise. Scripts are in the run directory:

- `compact.py`: the variants and their measures;
- `ecaproto.py`: eca-umap rebuilt from its test hooks, with knobs (at the defaults it was identical to
  `eca_umap.umap`);
- `csum.py`: summaries.

The running notes are in compact/NOTES.md.

### The start decides, not the optimizer

Dev partition, 4 CPUs, job 54670120; last row job 54705485. In the table, "cl. 14" is lung_zoom's cluster 14,
and "largest isl." is the myeloid cells' largest island.

| layout | lung_zoom: reach | cl. 14 | rho | lymph: reach | myeloid | rho | islands | largest isl. |
|---|---|---|---|---|---|---|---|---|
| 0.5 layout (spectral init, 0.5 SGD) | 1.22–1.24 | 2.7–3.9 | 0.49–0.50 | 1.47–1.60 | 0.89–0.93 | 0.14–0.17 | 3–5 | 92 % |
| spectral init alone | 2.18 | 1,552 (rest collapsed) | 0.64 | 3.72 | 0.29 | 0.22 | | |
| spectral init + Adam | 2.07–2.09 | 10.7–10.9 | 0.59–0.60 | 23.6–24.1 | 0.32 | 0.16–0.17 | 7–8 | 81–92 % |
| recursive init alone | 3.15–3.27 | 42–44 | 0.60–0.62 | 3.33–3.61 | 2.33–2.40 | 0.48–0.52 | 9–10 | 41–63 % |
| recursive init + Adam (eca-umap) | 3.56–3.61 | 16.6–16.9 | 0.55–0.56 | 3.08–3.15 | 2.19–2.28 | 0.46–0.51 | 6–8 | 68–77 % |
| recursive init in the [0, 10] box + 0.5 SGD | 1.23–1.26 | 3.7–4.3 | 0.49–0.50 | 1.36–1.65 | 1.07–1.33 | 0.23–0.30 | 5–6 | 81–92 % |
| recursive init at Adam's size + 0.5 SGD | 3.75–4.00 | 15.7–16.4 | 0.53–0.57 | 3.02–4.20 | 2.38–2.50 | 0.47–0.52 | 7 | 78 % |

- **The 0.5 SGD follows its start.** From the recursive init shrunk into the 0.5 layout's [0, 10] box, it is as
  compact as the 0.5 layout. From the same init at the size Adam gets it, it spreads as far as Adam does.
- **Adam follows its start too.** From the spectral init, it leaves the lymph node's mast cells 11 T–B distances
  out (reach 24).
- **The [0, 10] box is a small start.** It holds the recursive init at 0.143 times (lymph) and 0.174 times
  (lung_zoom) the size Adam starts from, because the far group stretches the box. umap-learn 0.6 rescales the new
  pipeline's start to a 5–95 % span of 3 × log10(n), about the size of the final layout.

**Optimizer settings that change nothing.** umap-learn 0.6 with the one-factor fix patched in. lung_zoom: job
54705721. lymph: job 54706926 (compare eca-umap's row above).

| | lung_zoom: reach | cl. 14 | rho | lymph: reach | myeloid | rho |
|---|---|---|---|---|---|---|
| Adam | 3.61–3.73 | 16.1–16.2 | 0.55–0.56 | | | |
| momentum optimizer (no per-point normalisation) | 3.63–3.74 | 16.1–16.2 | 0.54 | 3.13–3.57 | 2.33–2.40 | 0.45–0.50 |
| Adam, 800 epochs (pruned as for 200) | 3.72–3.81 | 16.2–16.4 | 0.54–0.56 | 2.97–4.16 | 2.35–2.44 | 0.47–0.52 |

The guess in "Groups thrown far from the rest" was that Adam's step hardly depends on the size of a steady force.
It was wrong:

- an optimizer that does not normalise per point keeps the groups as far out;
- four times the epochs do not bring them in.

Adam is not at fault.

**Why the start decides** (a likely reason, not measured edge by edge):

- A loosely tied group has few edges to the rest. The lymph node's myeloid and mast cells have 2.9 % of their edge
  weight there.
- An edge pulls only the two cells at its ends. A weak edge also fires seldom: its weight's share of the largest,
  times the epochs.
- The pulled cell is held by its own group's edges. So the group as a whole hardly moves, and at most its edge
  cells are drawn out toward the rest. This makes the pieces between the two.
- Repulsion falls off fast with distance.

So under any optimizer a group ends about where the start puts it. Started small, the groups overlap. They then
push each other apart only until they stop touching, which is what makes the 0.5 layout compact.

### Ways to a compact start

eca-umap through `ecaproto.py`. Jobs 54706887, 54708590, 54709444 and 54712087.

- **sX** (scale): multiply the rescale's target span by X. This is umap-learn 0.6's own option
  `init_scale_factor` (default 1).
- **ng**: the main Adam run with the learning-rate schedule for a rough start (`good_initialization=False`), which
  takes bigger steps early.
- **eN**: N main epochs instead of 200. The graph is pruned as for 200.
- **radC**: pull far cells in. After the recursive init and before the rescale, a cell further than r90 from the
  median moves to r90 + C·r90·tanh((r − r90)/(C·r90)) on the same ray. So none starts beyond (1 + C)·r90, and
  nearer cells stay.

The tables below give the range over seeds 0 to 2.

Lymph:

| variant | reach | myeloid | rho | knn | islands | myeloid's largest island |
|---|---|---|---|---|---|---|
| 0.5 layout | 1.47–1.60 | 0.89–0.93 | 0.14–0.17 | 0.049–0.050 | 3–5 | 92 % |
| eca-umap (s1) | 3.08–3.15 | 2.19–2.28 | 0.46–0.52 | 0.047–0.048 | 6–8 | 68–77 % |
| s0.5 | 3.01–3.06 | 2.03–2.14 | 0.44–0.50 | 0.046–0.047 | 4–5 | 78 % |
| s0.25 | 1.88–1.96 | 1.51–1.60 | 0.32–0.38 | 0.045–0.046 | 3–5 | 79 % |
| s0.2 | 1.63–1.70 | 1.38–1.46 | 0.29–0.35 | 0.044–0.045 | 2–3 | 97–100 % |
| s0.15 | 1.51–1.55 | 1.30–1.39 | 0.27–0.34 | 0.044–0.045 | 2–3 | 97–100 % |
| s0.1 | 1.42–1.48 | 1.24–1.35 | 0.24–0.32 | 0.044–0.045 | 2–3 | 97–100 % |
| ng | 3.09–3.12 | 2.20–2.30 | 0.46–0.51 | 0.048–0.049 | 6–7 | 68–78 % |
| e800 | 3.05–3.33 | 2.19–2.32 | 0.48–0.53 | 0.048–0.049 | 5–7 | 78 % |
| s0.25 ng | 1.75–1.81 | 1.37–1.47 | 0.26–0.36 | 0.048–0.049 | 5 | 79.5 % |
| s0.1 ng | 1.41–1.43 | 1.17–1.23 | 0.08–0.33 | 0.046–0.047 | 2–4 | 92–93 % |
| s0.1 e300 | 1.43–1.51 | 1.24–1.38 | 0.29–0.35 | 0.046 | 3–4 | 92–97 % |
| s0.1 e400 | 1.45–1.52 | 1.23–1.41 | 0.33–0.37 | 0.047 | 3–4 | 92 % |
| s0.1 ng e400 | 1.37–1.39 | 1.18–1.23 | 0.12–0.37 | 0.047 | 3–5 | 92–93 % |
| s0.15 e300 | 1.48–1.55 | 1.28–1.42 | 0.31–0.36 | 0.046 | 3–5 | 92 % |
| rad0.5 | 1.47–1.50 | 1.15–1.20 | 0.39–0.46 | 0.047–0.048 | 6–7 | 79.5 % |
| rad0.25 | 1.24–1.29 | 0.98–1.03 | 0.31–0.39 | 0.047–0.048 | 5–6 | 91–92 % |
| rad0.1 | 1.15–1.18 | 0.88–0.92 | 0.26–0.34 | 0.047–0.048 | 5–6 | 92 % |
| rad0.25 s0.5 | 1.27–1.34 | 0.96–1.00 | 0.26–0.34 | 0.045–0.046 | 3–4 | 92 % |
| rad0.25 s0.35 | 1.26–1.37 | 1.04–1.08 | 0.26–0.32 | 0.044–0.046 | 2 | 100 % |
| rad0.1 s0.5 | 1.19–1.31 | 0.89–0.93 | 0.23–0.31 | 0.045–0.046 | 2–4 | 92–100 % |

lung_zoom:

| variant | reach | cl. 14 | rho | knn | islands |
|---|---|---|---|---|---|
| 0.5 layout | 1.22–1.24 | 2.7–3.9 | 0.49–0.50 | 0.165 | |
| eca-umap (s1) | 3.56–3.61 | 16.6–16.9 | 0.55–0.56 | 0.158–0.161 | 3–4 |
| s0.5 | 2.73–2.77 | 8.1–8.3 | 0.52–0.55 | 0.155–0.158 | 3 |
| s0.25 | 1.62–1.66 | 4.1–4.3 | 0.43–0.51 | 0.156–0.157 | 2–3 |
| s0.2 | 1.40–1.43 | 3.45–3.6 | 0.40–0.47 | 0.155–0.157 | 1–3 |
| s0.15 | 1.28–1.29 | 3.0–3.2 | 0.38–0.43 | 0.155–0.158 | 1–2 |
| s0.1 | 1.22–1.27 | 2.7–2.9 | 0.38–0.42 | 0.155–0.156 | 1–2 |
| ng | 3.52–3.58 | 16.7–17.0 | 0.53–0.55 | 0.159–0.162 | 2–4 |
| e800 | 3.71–3.81 | 16.7–17.0 | 0.54–0.57 | 0.161–0.163 | 2–3 |
| s0.25 ng | 1.55–1.56 | 4.5–4.6 | 0.42–0.50 | 0.158–0.161 | 2–3 |
| s0.1 ng | 1.24–1.29 | 3.1–3.3 | 0.38–0.42 | 0.159–0.161 | 2–3 |
| s0.1 e300 | 1.21–1.23 | 2.9–3.2 | 0.41–0.44 | 0.158–0.160 | 1–2 |
| s0.1 e400 | 1.20–1.22 | 3.05–3.29 | 0.42–0.46 | 0.158–0.162 | 1–3 |
| s0.15 e300 | 1.23–1.26 | 3.2–3.4 | 0.41–0.45 | 0.158–0.161 | 1–2 |
| rad0.5 | 1.75–1.79 | 8.0–8.2 | 0.55–0.56 | 0.157–0.160 | 2–3 |
| rad0.25 | 1.47–1.51 | 6.7–6.8 | 0.55 | 0.154–0.160 | 2–3 |
| rad0.1 | 1.30–1.35 | 5.9–6.0 | 0.54 | 0.157–0.159 | 2–3 |
| rad0.25 s0.5 | 1.26–1.31 | 3.5 | 0.46–0.49 | 0.155–0.156 | 3 |
| rad0.25 s0.35 | 1.22–1.28 | 2.8–2.9 | 0.37–0.45 | 0.154–0.157 | 1–2 |
| rad0.1 s0.5 | 1.22–1.26 | 3.2 | 0.44–0.47 | 0.155–0.157 | 3 |

pbmc_cross:

| variant | reach | rho | knn | islands |
|---|---|---|---|---|
| 0.5 layout | 1.43–1.50 | 0.40–0.43 | | |
| eca-umap (s1) | 2.14–2.35 | 0.48–0.52 | 0.033 | 5–6 |
| s0.5 | 1.51–1.61 | 0.24–0.36 | 0.032–0.033 | 5 |
| s0.25 | 1.35–1.42 | 0.24–0.32 | 0.032–0.033 | 4–5 |
| s0.2 | 1.34–1.43 | 0.22–0.32 | 0.032–0.033 | 4–5 |
| s0.15 | 1.34–1.44 | 0.15–0.31 | 0.032–0.033 | 3–5 |
| s0.1 | 1.35–1.44 | 0.17–0.30 | 0.032–0.033 | 4–5 |
| ng | 2.0–2.2 | 0.46–0.51 | 0.033–0.034 | 5–6 |
| e800 | 1.95–1.96 | 0.42–0.51 | 0.033–0.034 | 5 |
| s0.25 ng | 1.30–1.34 | 0.21–0.33 | 0.033–0.034 | 5 |
| s0.1 ng | 1.23–1.33 | 0.22–0.29 | 0.033–0.034 | 5 |
| s0.1 e300 | 1.35–1.50 | 0.25–0.36 | 0.032–0.034 | 5 |
| s0.1 e400 | 1.38–1.52 | 0.29–0.40 | 0.032–0.034 | 5 |
| s0.1 ng e400 | 1.24–1.39 | 0.28–0.35 | 0.033 | 5 |
| s0.15 e300 | 1.31–1.46 | 0.24–0.37 | 0.032–0.034 | 5 |
| rad0.5 | 1.62–1.80 | 0.36–0.42 | 0.033–0.034 | 5 |
| rad0.25 | 1.47–1.62 | 0.30–0.39 | 0.033–0.034 | 5 |
| rad0.1 | 1.38–1.44 | 0.26–0.35 | 0.033 | 5 |
| rad0.25 s0.5 | 1.33–1.38 | 0.15–0.33 | 0.032–0.033 | 4–5 |
| rad0.25 s0.35 | 1.27–1.35 | 0.14–0.32 | 0.032–0.033 | 4–5 |
| rad0.1 s0.5 | 1.20–1.37 | 0.11–0.29 | 0.032–0.033 | 4–5 |

umap-learn 0.6 with the same start sizes (job 54706926) gives the same as eca-umap. For example, on the lymph
node `init_scale_factor` 0.25 gives reach 1.99–2.07 and myeloid 1.57–1.71, and 0.1 gives 1.42–1.48 and
1.26–1.41.

**Placing the coarsest level differently** changes the start too (umap-learn 0.6 patched, `basepatch.py`):

- the coarsest level pulled in radially (beyond r90 into 1.5 r90): lymph reach 1.63–1.84, myeloid 1.24–1.31, but 7
  islands and 79 % of the myeloid cells in their largest; lung_zoom reach 1.66–1.84, cluster 14 at 8.0–8.8;
- the coarsest level from its graph's spectral layout: lymph reach 1.10, myeloid 0.39–0.40, rho 0.08–0.12, so the
  groups are pulled into the middle of the rest; lung_zoom reach 1.20–1.38, cluster 14 at 4.2–5.8, rho 0.37–0.39.

What the variants show:

- **The start size alone** gives the compact look from about 0.2 down, with the myeloid cells in one piece (97 to
  100 % in one island). It costs knn: 0.044–0.045 on the lymph node, below umap-learn's new-layout range of
  0.0458–0.0477 (20 seeds).
- **More epochs from the small start** bring knn back (s0.15 e300: 0.046) and raise rho a little. At the full
  start size more epochs change nothing.
- **ng** brings knn back as well, but rho becomes erratic (lymph s0.1 ng: 0.08–0.33).
- **Pulling far cells in** alone puts the group in one piece and keeps knn. But the group still starts outside the
  rest, and a gap stays between them in the pictures. pbmc3k looks the same under every variant.
- **Pull-in plus a moderate shrink** (rad0.25 s0.5) looks compact without extra epochs, but knn is again at or
  below the bottom of the range (0.045–0.046).

Review figures in the run directory: `figs/umap-compact.png` (s1, s0.5, s0.25, s0.1), `umap-compact2.png` (rad0.25,
rad0.5, s0.15 e300) and `umap-compact3.png` (the combinations), each next to the 0.5 layout. By eye, s0.15 e300
looks most like the 0.5 layout: on the lymph node the myeloid, NK/ILC and plasma cells lie against the body, and
lung_zoom's cluster 14 touches it.

### The choice

The default becomes **init_scale 0.15 with 300 epochs above 10,000 cells**:

- Both are umap-learn 0.6 options (`init_scale_factor`, `n_epochs`), so the algorithm stays umap-learn's.
- 0.15 is about the size the 0.5 layout starts from (0.143 and 0.174 times above), which is the cause of its
  compactness.
- The pull-in is dropped: at 0.15 nothing starts far out anyway.
- Up to 10,000 cells the epochs stay at 500. pbmc3k at 0.15 looked as before even with 300.
- The graph is pruned for 300 epochs, as umap-learn does when given `n_epochs=300`.
- `init_scale` is a new keyword: `init_scale=1, n_epochs=200` are umap-learn 0.6's settings.

**The 300 epochs were hand-picked** (enough to bring knn back into umap-learn's range at one dataset); the owner
rejected that, see "Epochs by convergence", which also has the evaluation of the defaults as released.

Two candidates evaluated before that decision, 10 seeds each (job 54718989 and 54719055, `eval/radlong.json`,
`eval/ul_pbmc3k.json`):

- **rad0.25 s0.5 with more epochs** ("long"): knn back in range (lymph 0.046–0.048, lung_zoom 0.154–0.162), reach
  1.20–1.46 on all six datasets, but rho as low as the small start's (lymph 0.23–0.38) and 3–6 islands on the lymph
  node. No gain over the plain small start, and it needs the pull-in, which is not umap-learn's; dropped.
- **umap-learn 0.6 at init_scale_factor 0.15 on pbmc3k**: knn 0.0947–0.1003, purity 0.962–0.967, 2–3 islands, as
  eca-umap at the same settings: the small start is umap-learn's own behaviour, not ours.

## Epochs by convergence (2026-12-04)

The owner: the number of epochs should not be set by hand but by where the layout stops changing, measured on
more datasets; speed does not matter for this.

**Setup.** Run directory `sweep/` (`sweep.py`, `make_release.py`, `sweep_table.py`, `convsum.py`; jobs
54735006–54735172, one per dataset, 8 CPUs, any CPU family). 19 datasets: the six benchmark sets and 13 released
eca-rsi results from the display zone, chosen across size, species and technology (Tabula Sapiens, HCL, Tabula Muris,
3CA tumours, the Fu meniscus atlas, Parse, PanSci). For a release: X = `X_pca_harmony`, the graph, Leiden r1.0 and
brisc's UMAP from `cellgraph.graph(X, 15)` as msp integrate builds them, knn's reference table from brisc's search.
Per dataset: `eca_umap.umap` (min_dist 0.5) at init_scale 0.15 and 1, n_epochs 100, 200, 300, 500, 800, 1200 and
2000, seeds 0–2, the graph pruned for each E as umap-learn does when given n_epochs (as the product would run).

**Criterion.** A measure has converged at E when its seed mean at E and at every larger E up to 1200 is within two
seed standard deviations (pooled over E) of its mean at 2000.

| | |
|---|---|
| knn short of 2000, worst dataset per size class, start 0.15 | 200 / 300 / 500 / 800 / 1200 epochs |
| up to 10,000 cells (5 sets) | −2.6 / −1.7 / −1.4 / −0.6 / −0.7 % |
| 10,000–100,000 (9 sets) | −11.3 / −7.3 / −3.2 / −2.1 / −1.1 % |
| over 100,000 (5 sets) | −18.4 / −11.2 / −6.2 / −3.1 / −1.3 % |

| data | cells | source | knn at 2000 (0.15) | knn short of 2000 at 200 / 300 / 500 / 800 / 1200, start 0.15 | converged from (0.15 / 1) | islands at 300 / 1200 / 2000 (0.15) |
|---|---|---|---|---|---|---|
| ts_kidney | 1,593 | tabula-sapiens-clean/Kidney/gen1 | 0.3172 | -0.5 % / +0.5 % / +0.1 % / -0.2 % / +0.4 % | 200 / 200 | 2.0 / 2.0 / 2.0 |
| pbmc3k | 2,638 | benchmark | 0.0976 | +1.2 % / +0.9 % / +0.6 % / -0.2 % / -0.7 % | 100 / 100 | 3.0 / 3.0 / 3.0 |
| hcl_marrow | 5,004 | hcl/AdultBoneMarrow/gen1 | 0.1296 | -1.3 % / -0.5 % / -1.4 % / -0.4 % / -0.3 % | 200 / 100 | 4.0 / 3.3 / 3.3 |
| tm_spleen | 7,163 | tabula-muris-drop/Spleen/gen1 | 0.1137 | -1.1 % / -0.7 % / -0.4 % / -0.6 % / +0.3 % | 200 / 100 | 6.0 / 6.0 / 6.0 |
| neftel_brain | 7,621 | 3ca/Neftel2019_brain/gen2-20260917 | 0.2873 | -2.6 % / -1.7 % / -1.1 % / -0.3 % / -0.1 % | 500 / 500 | 8.0 / 9.0 / 9.0 |
| lung_zoom | 17,756 | benchmark | 0.1624 | -3.9 % / -1.3 % / -1.4 % / -0.6 % / -0.1 % | 300 / 500 | 2.0 / 2.7 / 2.0 |
| ts_heart | 17,874 | tabula-sapiens-clean/Heart/Heart-ts-20261028 | 0.1929 | -6.1 % / -0.9 % / -0.3 % / -0.4 % / -0.1 % | 300 / 300 | 8.0 / 8.3 / 8.3 |
| fu_meniscus | 26,722 | chondroatlas/05_Fuetal/05_Fuetal-12lib-20261025 | 0.0995 | -2.2 % / -0.9 % / -0.3 % / +0.8 % / +0.3 % | 200 / 300 | 5.0 / 6.3 / 6.0 |
| bischoff_lung | 43,219 | 3ca/Bischoff2021_lung/gen2-20260917 | 0.1286 | -7.4 % / -3.4 % / -1.9 % / -1.6 % / -1.1 % | 800 / 1200 | 10.7 / 12.0 / 11.0 |
| pbmc_T | 57,592 | benchmark | 0.0184 | -0.4 % / -0.3 % / +2.0 % / +1.9 % / +0.8 % | 100 / 100 | 1.0 / 1.0 / 1.0 |
| ts_spleen | 57,654 | tabula-sapiens-clean/Spleen/Spleen-ts-20261028 | 0.1193 | -9.9 % / -6.1 % / -2.6 % / -2.1 % / -0.4 % | 1200 / 500 | 4.7 / 7.3 / 8.7 |
| lung_cross | 58,712 | benchmark | 0.1558 | -10.5 % / -7.3 % / -2.8 % / -1.1 % / +0.0 % | 800 / 500 | 2.3 / 5.0 / 6.0 |
| pbmc_cross | 67,573 | benchmark | 0.0330 | -2.2 % / -0.4 % / -0.8 % / -0.6 % / +0.6 % | 200 / 800 | 5.0 / 5.0 / 5.0 |
| parse_brain_f | 86,252 | parse-5M/brain_female/brain_female-b2-20261007 | 0.0980 | -11.3 % / -6.4 % / -3.2 % / -1.1 % / -0.1 % | 800 / 800 | 24.3 / 24.3 / 25.7 |
| lymph | 122,695 | benchmark | 0.0483 | -8.1 % / -5.1 % / -1.2 % / -0.5 % / -0.4 % | 500 / 300 | 4.3 / 5.0 / 6.0 |
| pansci_liver | 157,916 | mouse-pansci/liver_Prkdc/liver_Prkdc-b1-20261006 | 0.0184 | -2.3 % / -1.2 % / -0.6 % / -0.5 % / -0.5 % | 300 / 100 | 7.0 / 6.3 / 7.0 |
| parse_heart_f | 214,708 | parse-5M/heart_female/heart_female-b2-20261007 | 0.0420 | -14.0 % / -8.1 % / -5.6 % / -3.1 % / -1.3 % | 1200 / 500 | 14.0 / 15.0 / 15.3 |
| parse_kidney_f | 357,569 | parse-5M/kidney_female/kidney_female-b2-20261007 | 0.0306 | -18.4 % / -11.2 % / -6.2 % / -3.1 % / -1.3 % | 1200 / 2000 | 9.7 / 12.7 / 13.7 |
| pansci_kidney | 438,842 | mouse-pansci/kidney_Rag/kidney_Rag-b3-20261008 | 0.0204 | -9.4 % / -6.7 % / -2.7 % / -1.2 % / -0.1 % | 800 / 200 | 8.3 / 10.0 / 10.0 |

What the sweep shows:

- **The local structure converges, later than 300.** At start 0.15 knn has converged by 500 epochs on every set up
  to 10,000 cells, by 800 on 16 of the 19 and by 1200 on all. At start 1 too, except parse_kidney_f (−2.2 % at 1200,
  the seeds agree to 0.0003 there).
- **Need depends on the data, not only on its size.** pbmc_T (57,592 cells) is converged at 100 epochs, Bischoff's
  lung (43,219) at 800.
- **umap-learn's own 200 epochs are not converged either.** At start 1 the larger sets are 3–9 % short of 2000.
- **The small start costs nothing locally once converged.** At 2000 epochs knn at start 0.15 and 1 differ by less
  than 0.001 on every set.
- **The whole layout never stops changing.** The span grows with every step of E (parse_brain_f: 16.7 at 300, 25.2
  at 2000), the groups keep moving apart and the zoom-in islands increase (lymph 4.3 / 5.0 / 6.0 at 300 / 1200 /
  2000, ts_spleen 4.7 / 7.3 / 8.7, lung_cross 2.3 / 5.0 / 6.0); lymph's reach 1.53 / 1.70 / 1.86. More epochs: more
  accurate locally, less compact. Purity settles by about 500; rho moves within its seed noise.
- **Time** is proportional to E: lymph at 8 threads 1.4 s for 300 epochs, 5.0 s for 1200; pansci_kidney (438,842
  cells) 7.2 s and 26.6 s.

The 2D-neighbourhood overlap with the 2000-epoch layout (`sweep_table.py`, `same` against two seeds' `floor`) was
computed as a direct convergence measure but not used for the criterion: two seeds at 2000 epochs share 14–81 % of
their 15 nearest neighbours in 2D, and only 14–25 % on pbmc_T, pbmc_cross, lymph, pansci_liver and parse_heart_f,
where cells inside a dense cluster are placed arbitrarily, so it separates little.

**Continuing a run ("increment until enough"),** the owner's question: not equivalent to a longer run under
umap-learn's schedule. Adam's learning rate (good initialisation) falls from 0.5 to 0.1 over min(100, E/8) warm-up
epochs, then linearly from 0.2 to 0.05 over the rest, so every epoch's step depends on E. (Adam ends at 0.05, not
at 0 as the 0.5 SGD does.) A run that can continue would need another schedule (a constant-rate trunk with
checkpoints and a short decay from the chosen one); not tried, worth it only if one E cannot serve all data.

**Decision** (owner, 2026-12-04): 500 epochs up to 10,000 cells (unchanged), 1200 above, the least E at which knn
has converged on all 19 sets; the price is a less compact layout than at 300 (about one or two more islands), to be
checked with the review figures at 1200. The default is on dev (`src/api.cpp`); suite 21 passed, 1 skipped.

Review figure (run dir `figs/umap-e1200.png`, seed 0 of the sweep's layouts, against the 0.5 layout and 300 epochs):
pbmc3k (500 epochs) looks as at 300. Lung zoom-in at 1200 looks as at 300 (far cluster beside the body, islands
seed 0: 2 at 300, 3 at 1200). Lymph node is where 1200 costs: the B cells' lower lobe comes off as its own piece
(at 300 and in the 0.5 layout it touches the rest), the stromal strands move further out (islands seed 0: 3 at 300,
5 at 1200; span 14.9 -> 17.3, seed means). Owner to judge.

### The defaults as released (0.1.0)

init_scale 0.15, 500 epochs up to 10,000 cells and 1200 above; the owner accepted the look of the review figure.

**Against umap-learn 0.6's defaults** (start 1; 500 epochs up to 10,000 cells, 200 above), from the sweep (seed
means of 3; same graphs):

| data | cells | knn new / umap-learn | purity | rho | span | islands |
|---|---|---|---|---|---|---|
| ts_kidney | 1,593 | 0.3175 / 0.3151 | 0.791 / 0.784 | 0.705 / 0.926 | 10.7 / 16.7 | 2.0 / 2.0 |
| pbmc3k | 2,638 | 0.0982 / 0.0988 | 0.967 / 0.967 | 0.407 / 0.390 | 10.4 / 11.1 | 3.0 / 3.0 |
| hcl_marrow | 5,004 | 0.1278 / 0.1284 | 0.968 / 0.967 | 0.440 / 0.403 | 12.1 / 12.7 | 3.7 / 3.7 |
| tm_spleen | 7,163 | 0.1132 / 0.1128 | 0.936 / 0.936 | 0.510 / 0.638 | 13.2 / 15.6 | 6.0 / 6.0 |
| neftel_brain | 7,621 | 0.2841 / 0.2857 | 0.990 / 0.990 | 0.626 / 0.705 | 18.3 / 20.5 | 9.0 / 9.0 |
| lung_zoom | 17,756 | 0.1622 / 0.1593 | 0.827 / 0.822 | 0.513 / 0.556 | 16.1 / 16.4 | 2.7 / 3.7 |
| ts_heart | 17,874 | 0.1927 / 0.1856 | 0.888 / 0.855 | 0.599 / 0.541 | 20.4 / 17.5 | 8.3 / 8.0 |
| fu_meniscus | 26,722 | 0.0998 / 0.0981 | 0.888 / 0.885 | 0.682 / 0.683 | 17.0 / 15.3 | 6.3 / 5.0 |
| bischoff_lung | 43,219 | 0.1272 / 0.1240 | 0.986 / 0.983 | 0.346 / 0.598 | 23.1 / 18.8 | 12.0 / 10.7 |
| pbmc_T | 57,592 | 0.0185 / 0.0184 | 0.944 / 0.939 | 0.825 / 0.919 | 9.8 / 14.0 | 1.0 / 2.0 |
| ts_spleen | 57,654 | 0.1189 / 0.1146 | 0.961 / 0.958 | 0.377 / 0.546 | 21.6 / 20.3 | 7.3 / 7.3 |
| lung_cross | 58,712 | 0.1559 / 0.1468 | 0.930 / 0.924 | 0.352 / 0.421 | 21.8 / 19.2 | 5.0 / 2.7 |
| pbmc_cross | 67,573 | 0.0332 / 0.0331 | 0.937 / 0.932 | 0.358 / 0.497 | 15.2 / 16.5 | 5.0 / 5.3 |
| parse_brain_f | 86,252 | 0.0980 / 0.0922 | 0.964 / 0.961 | 0.339 / 0.420 | 22.7 / 19.0 | 24.3 / 23.7 |
| lymph | 122,695 | 0.0482 / 0.0477 | 0.855 / 0.857 | 0.351 / 0.496 | 17.3 / 19.8 | 5.0 / 7.0 |
| pansci_liver | 157,916 | 0.0183 / 0.0186 | 0.978 / 0.977 | 0.497 / 0.705 | 13.8 / 16.3 | 6.3 / 7.3 |
| parse_heart_f | 214,708 | 0.0415 / 0.0392 | 0.935 / 0.935 | 0.351 / 0.358 | 20.7 / 19.1 | 15.0 / 13.3 |
| parse_kidney_f | 357,569 | 0.0302 / 0.0280 | 0.980 / 0.978 | 0.117 / 0.020 | 20.5 / 19.2 | 12.7 / 11.7 |
| pansci_kidney | 438,842 | 0.0204 / 0.0203 | 0.888 / 0.859 | 0.277 / 0.505 | 17.8 / 19.6 | 10.0 / 9.3 |

- **knn** above 10,000 cells is higher on 13 of 14 sets (up to +7.9 %, parse_kidney_f; pansci_liver −1.6 %); up to
  10,000 cells within −0.6 % to +0.8 %. umap-learn's 200 epochs are where it stops short (above).
- **rho** (distances between cluster centres) is lower on 15 of 19: the compact start pulls loosely tied groups
  in, which is the point; the owner accepted that the true distances are compressed.
- **Purity** is the same within 0.002 or higher (ts_heart +0.033, pansci_kidney +0.029). The span and the islands
  go either way.
- Lymph node, 1200 epochs (seeds 0–2): the myeloid cells 92 % in one island, as at 300; mast cells a little further
  out (1.80–1.95 against 1.68–1.78 at 300).

**eca-rsi's steps that read the layout** (`downstream2.py`, job 54755722, seed 0; eca-rsi unchanged): zoom-in
islands and standissect fragments ("minor siblings") on the pipeline's Leiden r1.0:

| data | islands brisc / 300 / 1200 | fragments brisc / 300 / 1200 |
|---|---|---|
| lung_zoom | 4 / 2 / 3 | 24 / 20 / 23 |
| pbmc_T | 1 / 1 / 1 | 13 / 16 / 13 |
| lung_cross | 5 / 3 / 6 | 26 / 38 / 28 |
| pbmc_cross | 5 / 5 / 5 | 21 / 21 / 14 |
| lymph | 4 / 3 / 5 | 47 / 48 / 49 |

At 1200 both stay near brisc's, the layout production makes now.

**Speed** (Rome, EPYC 7502, from Python, one process per run, job 54755723; 1 / 16 threads): lung_zoom 4.90 /
0.45 s, pbmc_cross 19.9 / 1.49 s, lymph 36.9 / 2.63 s. Lymph with all 8 CPUs of a job: Siena (EPYC 8224P) 4.49 s,
Skylake-SP (Gold 5118) 8.53 s (jobs 54755749, 54755751); at one thread 33.0 s and 54.2 s. Time grows with the
epochs: against 200 epochs about 5 times (lymph 16 threads 0.62 s at 48c1ccd). At one thread on the lymph node it
is now about brisc's 37.5 s; with 8 or 16 threads 4 to 14 times faster. Making it faster again means fewer epochs:
stopping each run where its own layout has converged (a schedule that does not depend on E) is the open lead.

The kernels did not change (only the default epochs), so the per-CPU suite runs before it (jobs 54723734,
54723739, 54723744: every kernel each CPU can run, 21 passed, 1 skipped) still hold; the suite on dev after the
change: 21 passed, 1 skipped.

## 0.1.1: input checks, 64-bit offsets, buffers allocated once (2026-12-04)

The fixes from the review of 0.1.0, approved by the owner. None may change a valid result.

**What changed**

- Python checks every input before C++ sees it. `num_threads` must be an integer of at least 1 (not a bool or a
  float). A graph gets scipy's full CSR check (`check_format(full_check=True)`), then contiguous arrays. A kNN table
  must have an integer dtype, indices in [-1, n), k ≥ 1, and finite, non-negative distances. The data must be finite
  in every row (checked in chunks of 65,536 rows, not only the rows the PCA samples); the anchor must be finite.
  Float parameters must be finite and in range; `negative_sample_rate` ≥ 0, `negative_selection_range` ≥ 1.
  `n_epochs=None` is the default, `0` returns the initialization without optimizing, negative values are rejected.
- In C++, a row of the kNN table that names one neighbour twice is rejected (the check runs inside the parallel
  region, records the first bad row and throws after it). `-1` slots count nowhere: not in rho, not in the
  bandwidth sum, not in the mean distance. The Cython layer checks shapes and CSR ends again.
- Offsets into the coordinate arrays are 64-bit (`2 * (i64)j`), so n above 2^30 does not wrap. `max_neg` and the
  buffer sizes are computed in 64-bit; a degree or degree × negative_sample_rate too large for the kernel's
  32-bit counters throws `OverflowError`.
- The per-thread epoch buffers are allocated once per `optimize_layout` (`EpochScratch`), not once per epoch.
  Allocations inside OpenMP regions (initialization) catch the exception, let the other threads finish and rethrow
  after the region (`OmpError`), so a failed allocation is a `MemoryError` and not a terminated process.
- Packaging: `setuptools>=77` (for the SPDX licence string), `setup.py` stops on anything but x86-64 Linux,
  `__version__` from the installed metadata, version 0.1.1, a changes section in the README. The README now says
  that runs of 10 epochs or fewer prune the graph at the default epochs, as umap-learn does at its 200.

**Bit identity.** The 0.1.0 wheel and the dev worktree, one after the other in the science image 20261203-1, on a
dev node (sh04-18n31, job 54768034, 4 CPUs; `runs/eca-umap-20261203/fix011/`): lung_zoom and pbmc_cross, from the
production graph and from the comparison's kNN table, at 1 and 4 threads (200 epochs, min_dist 0.5), and the
fuzzy graph's CSR arrays from the kNN table: 10 of 10 files identical.

**Tests.** Six new tests (each rejection, NaN in a row the PCA does not sample, `n_epochs=0`, strided CSR arrays,
missing neighbours, coordinates at 1e40 and at 2^±140). Suite: 27 passed, 1 skipped (the instruction-set check needs
objdump; run on the host with it: 10 functions of the newer kernels use newer instructions, 0 others).

**Where it differs from the brief, and why**

- The anchor is not computed in float64 throughout: that changes every anchor's bits. Data of extreme magnitude
  (largest |x| above 1e30 or below 1e-30) is scaled by a power of 2 first, which is exact, and the anchor is checked
  finite.
- `repulsion_strength` must be above 0, not at least 0: at 0 the start size is 0 and every node sits at the origin.
- The serial sum of every distance in the kNN table (`mean_all`) is gone: with non-negative distances a row whose
  rho is 0 has every membership 1, so the value was never used. Results are identical.
- Negative distances are now rejected; 0.1.0 did not check them.
- n = 0 returns an empty (0, 2) array.
- The scratch blocks are allocated for the larger of the thread count and the pinned team, each at the full size,
  not per thread on demand.
- `__version__` comes from importlib.metadata, so a stale dist-info earlier on `sys.path` would report its version.

## GPU (CUDA), branch `gpu` (2026-12-04)

The owner asked for the fastest GPU UMAP there is, with hand-written CUDA. Everything below is on branch `gpu`,
which is not merged or released; run directory `$RUNS/eca-umap-20261203/gpu`.

**Design.** `device="cuda"` keeps the algorithm and only changes where it runs.

- **Layout.** Adam against a snapshot of the coordinates, as on the CPU: an epoch reads one buffer and writes the
  other, with no atomics.
  - A node's forces are summed in an order fixed by its data alone, so the result is the same at every launch.
  - The negatives use the CPU's hash and numbering, so a node draws the same negatives on both.
  - The per-epoch scalars and the adaptive scale of the hard negatives live on the device. The epoch loop has no
    host synchronization.
- **Graph and coarsening.** Both give the CPU's result.
  - The coarsening is exactly equal to the CPU's: labels, summed weights and transition graph, compared on
    lung_zoom, lymph and pansci_kidney, levels 1 and 2.
  - The graph differs in at most 1 ulp of a weight, in 262 of 378k weights on lung_zoom. The cause is CUDA's
    float64 `exp`, which is not glibc's. This is a measurement, not a bound: the Codex review of 2026-12-05
    reported a constructed four-node table with a 2 ulp difference.
- **Not bit-equal to the CPU.** Only the summation order within a node differs, so the statistics are the same.
  The GPU layout is bit-identical from run to run.
- **Build.** nvcc 12.8 fails on trixie's glibc 2.41 headers, so `src/cuda/all.cu` is compiled on the host with
  gcc 12.4 and `setup.py` links the object (`ECA_UMAP_CUDA_OBJ`).
  - The CUDA runtime is linked statically, so the module imports without a driver and needs one only on the GPU.
  - Architectures: sm 60 to 90, plus PTX 90.

**Harness.** `gpu/dev_test.py`, run by `gpu/devjob.sh` through `gpu/submit.sh`, which copies the package to
`snap/<tag>` first.

- Each run is one `umap()` from the comparison's kNN table: graph, pruning, initialization and layout, with
  `min_dist` 0.5.
- Best of 3 after a warm-up. The node's 8 CPU threads are used.
- Quality is measured by `bench/quality.py`.
- cuML is measured by `gpu/prof_cuml.py`: `UMAP(precomputed_knn=...)`, default (hogwild) mode, on the same node.

### Steps

| step | what changed | lymph 1200 epochs | kidney 1200 | where |
|---|---|---|---|---|
| v1 | one thread per node, graph and initialization on the CPU | 1.47 s | 8.34 s | 2080 Ti |
| v2 | one warp (32 lanes) per node: the row read coalesced, a fixed butterfly sum | 0.69 s (nsys run) | | 2080 Ti |
| v4 | graph and coarsening on the GPU; lanes per node 4/8/16/32 | 0.27 s | 1.00 s | L40S |
| v5 | negatives counted first, then each round's attraction partner and negative fetched together | 0.47 s | 2.19 s | 2080 Ti |
| v6 | coarsening: parallel leftovers, a warp per vote, one thread per entry for pair keys and transition weights | 0.42 s | 2.13 s | 2080 Ti |
| v7 | the whole `umap()` on the device from the kNN table (graph, pruning, every level, layout); same bits as v6 | 0.364 s | 1.838 s | 2080 Ti |
| v7, 16 lanes | the same, 16 lanes per node | 0.317 s | 1.827 s | 2080 Ti |

- **v1 → v2.** The epoch kernel on lymph went from about 1 ms to 0.29 ms per epoch (nsys, 2080 Ti).
  - One thread per node reads its row alone: uncoalesced, and a warp waits for its longest row.
  - With a warp per node the row is read in one go.
- **Lanes per node (v4, L40S).** The differences are small: lymph 1200 took 0.296 / 0.274 / 0.265 / 0.266 s
  with 4 / 8 / 16 / 32 lanes, kidney 1.042 / 1.018 / 0.995 / 1.001 s. Eight lanes were slightly better than 32
  on the 2080 Ti for lymph after v5 (0.472 against 0.521 s) and worse for kidney at 200 epochs (1.08 against
  0.92 s). The default stays 32 until the ncu analysis.
- **v4, where kidney's time goes (L40S, 8 lanes).**
  - Initialization: 0.382 s. Of that, level 1 coarsening takes 0.100 s and level 2 0.104 s.
  - Final upload: 0.052 s.
  - Epochs: 0.426 s (0.355 ms each, hard negatives).
- **v5 (2080 Ti, kidney, nsys).** The epoch kernel takes 1.14 ms per epoch, 74 % of the GPU time.
  - Per epoch, kidney makes 3.1M attractions and about 10M repulsions: about 11.7G position fetches per second.
  - lymph is at 12.6G per second (3.7M fetches in 0.29 ms).
  - Both are far below the L2 bandwidth. The kernel waits on chains of dependent loads.
- **v6 (2080 Ti, 32 lanes; 8 lanes in parentheses), seconds from the kNN table.** lung_zoom 0.050 / 0.074 at 200 /
  1200 epochs, pbmc_cross 0.143 (0.147) / 0.261 (0.266), lymph 0.189 / 0.420 (0.383), kidney 0.835 (0.859) /
  2.125 (2.208). Coarsening level 1, CPU 8 threads against GPU: kidney 0.32 against 0.12 s, lymph 0.053 against
  0.025 s.
- **v7: nothing changes in the results.** `init.cpp`'s `level()` was split into steps that both paths share, and
  `src/cuda/umap.cu` runs the levels with the graph on the device. Checked on an A30 slice at 200 epochs, lung_zoom
  and pbmc_cross: the CPU layouts are bit-identical to 0.1.1, the GPU layouts to v6's, run twice, and the same with
  `fuzzy_graph(device="cuda")` given as `graph`. What stays on the host: each level's part anchors, the base case
  (at most 1024 nodes), the centring and rotation (from the expanded n x 2) and the start's rescale.
- **The epoch kernel is limited by instruction issue, not by memory** (Nsight Compute on a V100, one mid-run epoch,
  v6, 32 lanes).
  - lymph: 230 us, SM throughput 69.8 %, memory 31.8 %. kidney: 962 us, SM 61 %, DRAM 31.6 %.
  - Issued warps per scheduler per cycle: 0.72 (lymph), 0.62 (kidney).
  - On average 15.4 of a warp's 32 threads are not predicated off; ncu estimates 36 % from that alone. A round
    computes the attraction (on the lanes whose edge fires) and then the repulsion (on the lanes with a negative):
    each branch is issued for the whole warp.
  - 44 registers per thread: theoretical occupancy 62.5 %, achieved about 50 %. Scoreboard (memory) stalls are
    33 % of the cycles.
  - 8 lanes per node is worse on both counts (issue 0.60 / 0.45, more stalls).
- **v7 on a 2080 Ti** (sh03-12n04, job 54773876, seconds from the kNN table, 200 / 1200 epochs; 32 lanes, 16 in
  parentheses): lung_zoom 0.038 / 0.074 (0.035 / 0.054), pbmc_cross 0.098 / 0.228 (0.096 / 0.209), lymph 0.134 /
  0.364 (0.129 / 0.317), kidney 0.553 / 1.838 (0.581 / 1.827). Against v6 the fixed part shrank most: kidney at 200
  epochs 0.835 -> 0.553 s. 8 lanes: kidney 0.659 / 2.014, lymph 0.135 / 0.328. Quality metrics as v6's.
- **Rejected: the node's terms packed into its lanes** (`epoch_pack_kernel`, commit df0399f, removed after). One
  loop over the row, G entries a round; the round's firing edges go to the first lanes through a shared-memory
  slot (ballot + popcount), the next negatives to the lanes left, counted as the row goes; every lane computes one
  term with the same instructions for both kinds (one power, one division, the clip by selection). Each term is
  computed as before, only the order of the sums changes.
  - 2080 Ti, 1200 epochs: kidney 1.888 s (32 lanes) / 1.985 s (16) against 1.838 / 1.827; lymph 0.373 / 0.367
    against 0.364 / 0.317. No gain anywhere.
  - V100 ncu: active threads per warp up from 15.4 to 18.9 (lymph), the lymph epoch 227 against 230 us. On kidney
    the issue rate fell from 0.62 to 0.56, and waits on L1TEX (gathers) took half the cycles (5.9 -> 7.0 cycles per
    issued instruction): each lane now fetches one position per round, behind a ballot and a shared-memory slot,
    so the latency the saved instructions were hiding is exposed.
  - The lesson: the kernel is bound by issue and by gather latency together. Fewer instructions help only if the
    gathers in flight do not drop.
- **v9: two knobs on the warp kernel, swept on three GPUs** (jobs 54780588 / 54780590 / 54780594: 2080 Ti
  sh03-12n04, V100 sh02-16n05, L40S sh04-07n11).
  - **U**: rounds per step. A lane fetches every position of U rounds before computing any term, so it has up to
    2U gathers in flight.
  - **MINB**: the blocks per SM that `__launch_bounds__` must allow. MINB 6 caps registers at 40, MINB 8 at 32.
    Turing allows only 1024 threads per SM, so MINB does nothing there (already full occupancy at 44 registers).

  Seconds at 1200 epochs (G-U-MINB):

  | GPU | config | lung_zoom | pbmc_cross | lymph | kidney |
  |---|---|---|---|---|---|
  | 2080 Ti | 16-1-1 | 0.057 | 0.208 | 0.315 | 1.831 |
  | 2080 Ti | 16-2-1 | 0.071 | 0.203 | 0.310 | 1.788 |
  | 2080 Ti | 16-4-1 | 0.056 | 0.211 | 0.321 | 1.770 |
  | 2080 Ti | 32-1-1 | 0.064 | 0.225 | 0.364 | 1.840 |
  | 2080 Ti | 8-2-1 | 0.059 | 0.218 | 0.310 | 1.960 |
  | V100 | 16-1-1 | 0.062 | 0.211 | 0.306 | 1.497 |
  | V100 | 16-2-1 | 0.062 | 0.203 | 0.301 | 1.452 |
  | V100 | 16-1-6 | 0.061 | 0.197 | 0.289 | 1.577 |
  | V100 | 16-1-8 | 0.086 | 0.267 | 0.433 | 2.692 |
  | V100 | 32-1-1 | 0.064 | 0.219 | 0.345 | 1.565 |
  | L40S | 16-1-1 | 0.039 | 0.103 | 0.143 | 0.666 |
  | L40S | 16-2-1 | 0.040 | 0.102 | 0.143 | 0.659 |
  | L40S | 32-1-1 | 0.038 | 0.099 | 0.151 | 0.694 |
  | L40S | 8-2-1 | 0.042 | 0.124 | 0.154 | 0.708 |

  - U = 2 gains 2 to 3 %. U = 4 helps kidney on the 2080 Ti a little more and hurts elsewhere (56 registers).
  - MINB 6 helps the smaller sets on the V100 (lymph -6 %) and slows kidney (+5 %). MINB 8 (32 registers, no
    spills) is far slower: the compiler keeps fewer loads in flight.
  - **Same bits on every GPU.** For each configuration the three GPUs give bit-identical layouts (lymph, kidney;
    16-1-1 on all four sets). MINB keeps the bits. U changes them: the compiler fuses multiplies and adds
    differently in the unrolled loop. Each U has its own bits, the same on all three GPUs.
  - **Chosen:** 16 lanes, U = 2, no MINB: the fastest or within 3 % of it everywhere except lung_zoom on the
    2080 Ti, where 0.071 s against 0.056 is one noisy best-of-3. The thread-per-node kernel, G = 4 and MINB are
    removed (kept in git history).
- **Why the kernel is slow (V100, ncu full set, kidney, 16 lanes, 844 us per epoch).**
  - No pipe is near its limit: FMA 38.5 %, XU (special functions) 31.9 %, ALU 31 %, branch 28.5 %, LSU 10.5 %.
    DRAM is at 38.6 %.
  - Issue slots are busy 51 % of the time. Each instruction waits about 15 cycles: 7.9 on global loads (long
    scoreboard), 2.4 on fixed-latency dependencies.
  - Occupancy is 46 % of peak, about 29 warps per SM (44 registers allow 62.5 %).
  - 168M warp instructions, 766 per warp, about 380 per node. 16.6 of 32 threads are active per instruction.
  - So the kernel is latency-bound. Each node is a chain of dependent loads: its row pointer, then its firing
    ratios, then the neighbour index, then the position. Not enough warps are resident to cover it.
  - Rough floor from traffic alone: 13M random 32-byte sectors (416 MB) per epoch through L2, about 30 % of them
    from DRAM, plus the 41 MB row stream: 250 to 300 us. The measured epoch is about 3 times that.
- **v10: each entry's neighbour index and firing ratio in one 8-byte load** (`er`, built by `ratio_kernel`). A
  firing edge's neighbour index was a load that waited on the ratio's load; now both come in one load. The
  layouts are bit-identical to v9's (U = 1 and 2, all four sets). 2080 Ti, 16 lanes, U = 2, 1200 epochs: kidney
  1.788 -> 1.690 s, lymph 0.310 -> 0.298, pbmc_cross 0.203 -> 0.194, lung_zoom 0.055 (job 54787664).
- **v11: rows above 256 entries get a block of 256 threads each** (`epoch_heavy_kernel`; the warp kernel skips
  them), and the adaptive scale's 128 sources run as 128 one-thread blocks (`fr_sample_kernel`, then
  `fr_update_kernel` sorts by rank in shared memory; each source's float64 code is unchanged, so the scale is
  the same to the bit).
  - The kNN graph's top level has no such rows. Kidney's coarse levels have 141 (level 1), 233 (2), 33 (3) and 2
    (4). Level 2's 70 epochs took 50 ms, now 12 ms; level 3's 19 ms, now 8 ms. Kidney's initialization: 0.192 ->
    0.140 s (2080 Ti).
  - The heavy rows' sums are taken in another order, so pbmc_cross, lymph and kidney get new bits (lung_zoom has no
    heavy row and keeps them).
- **v12: the negative count's division by r uses `__fdividef`** (2 ulp) instead of CUDA's IEEE division, on the GPU
  only. The estimate of the previous firing epoch can move by one where km / r lies within rounding of an integer;
  the two corrections that follow bring it back. Bit-identical to v11 on all four sets and three GPUs.

  | 1200 epochs, seconds | lung_zoom | pbmc_cross | lymph | kidney |
  |---|---|---|---|---|
  | 2080 Ti v9 (16 lanes, U 2) | 0.071 | 0.203 | 0.310 | 1.788 |
  | 2080 Ti v10 | 0.055 | 0.194 | 0.298 | 1.690 |
  | 2080 Ti v11 | 0.053 | 0.191 | 0.293 | 1.645 |
  | 2080 Ti v12 | 0.052 | 0.185 | 0.287 | 1.574 |
  | V100 v9 | 0.062 | 0.203 | 0.301 | 1.452 |
  | V100 v12 | 0.062 | 0.189 | 0.278 | 1.283 |
  | L40S v9 | 0.040 | 0.102 | 0.143 | 0.659 |
  | L40S v10 | 0.039 | 0.101 | 0.142 | 0.624 |
  | L40S v11 | 0.037 | 0.096 | 0.137 | 0.599 |
  | L40S v12 | 0.037 | 0.098 | 0.137 | 0.557 |

  Jobs: 2080 Ti 54787664 / 54788285 / 54788501, V100 54780590 / 54788507, L40S 54780594 / 54787669 / 54788298 /
  54788511. At 200 epochs kidney is now 0.479 s on the 2080 Ti and 0.245 s on the L40S.
- **v13: each node's negative count one epoch ahead** (`Args.q`). The count needs only the row's ratios, so the
  epoch before takes it on its pass over the row (`k2 = floor((ep + 1) r)`), and epoch ep reads it with the node's
  first loads instead of a coalesced pass over the row plus a reduction before any gather. Epoch 1 counts as before.
  Bit-identical to v12 (2080 Ti, V100). 1200 epochs: kidney 1.574 -> 1.557 s (2080 Ti), 1.283 -> 1.262 s (V100);
  lymph 0.287 -> 0.282 / 0.278 -> 0.275. Smaller than hoped: the chain it removes was mostly hidden already.
- **v14: device memory from a stream-ordered pool** (`cudaMallocFromPoolAsync` / `cudaFreeAsync` on the legacy
  stream, one pool per device, trimmed when an entry point returns). Each `cudaFree` had stopped the host until
  the device was idle, and a level allocates and frees 20 to 40 buffers, so the host could not queue the next
  kernels while the device ran. Bit-identical to v12 / v13 on all three GPUs.

  | 1200 epochs, seconds | lung_zoom | pbmc_cross | lymph | kidney |
  |---|---|---|---|---|
  | 2080 Ti v13 | 0.051 | 0.183 | 0.282 | 1.557 |
  | 2080 Ti v14 | 0.045 | 0.171 | 0.267 | 1.546 |
  | V100 v13 | 0.058 | 0.184 | 0.275 | 1.262 |
  | V100 v14 | 0.052 | 0.174 | 0.262 | 1.239 |
  | L40S v12 | 0.037 | 0.098 | 0.137 | 0.557 |
  | L40S v14 | 0.032 | 0.084 | 0.120 | 0.552 |

  The smaller the set, the more of its time was these stalls: at 200 epochs lung_zoom 0.034 -> 0.028 s (2080 Ti),
  0.024 -> 0.019 s (L40S); lymph 0.076 -> 0.059 s (L40S). Jobs 54790884 / 54790891 (v13), 54791117 / 54791118 /
  54791138 (v14).
- **Where kidney's time went after v14** (2080 Ti, nsys, job 54793254). The GPU is busy 98 % of the run:
  - the epoch kernel 79.5 %;
  - the hard negatives' per-epoch steps (projection keys, their minimum and maximum, buckets, radix sort, scatter)
    about 13 % with their launch gaps: 154 ms of kernels and 45 ms of gaps;
  - graph and coarsening about 7 %: the float64 bisection of the memberships 39 ms, the coarse levels' run sums
    13.6 + 11.8 ms, pruning 8.1 ms, the graph's keys 7.2 ms, the transition weights 8.8 ms.

  Outside the device, `umap()` spent about 52 ms of kidney's 0.55 s on the L40S in Python: 29 ms widening the
  int32 kNN table to int64 (allocation and page faults), and 10 ms in four scans of the table for its checks
  (measured on the session node).
- **v15: the keys' minimum and maximum from the key kernel.** Each block reduces its keys and makes one
  `atomicMax` on each of two words. The float is stored as an unsigned int that sorts like it, and the minimum is
  kept as the maximum of its complement. Two CUB reductions (four launches an epoch) are gone. The sort's index
  input is written once: `SortPairs` without a `DoubleBuffer` leaves its input alone. Bit-identical to v14 on all
  four sets and all three GPUs. Kidney 1200: 0.552 -> 0.523 s (L40S), 1.239 -> 1.214 s (V100),
  1.546 -> 1.538 s (2080 Ti). The other sets use no hard negatives and are unchanged.
- **v16: the kNN table as given, checked on the device; the bisection in float32 first.**
  - `device="cuda"` uploads int32 indices as they are and no longer scans the table on the host. The membership
    kernel checks the indices (in [-1, n)) and the distances (finite, >= 0), and the host raises the same
    `ValueError` with the same words as the CPU path.
  - Each bisection step first sums in float32. Its distance from the float64 sum is bounded by E: per term, the
    rounding of mid and of the quotient (x e^-x <= 1/e) plus expf's 2 ulp, 2.9e-7; per addition 2^-24 of the sum.
    E is four times that bound. A step whose float32 sum is further than 1e-5 + E from the target takes the
    float64 branch's decision without computing it. The steps within the band are summed in float64. So sigma
    stays the same, bit for bit; unlike the rejected float32 graph below, nothing changes.
  - Checks:
    - the graph differs from the CPU's in the same 6,308 weights as v6, with the same largest difference;
    - the coarsening is the same at levels 1 and 2;
    - layouts are bit-identical to v14 on all three GPUs;
    - the suite (37 tests with the new CUDA ones) passes on all three.

  | 1200 epochs, seconds | lung_zoom | pbmc_cross | lymph | kidney |
  |---|---|---|---|---|
  | 2080 Ti v14 | 0.045 | 0.171 | 0.267 | 1.546 |
  | 2080 Ti v16 | 0.045 | 0.167 | 0.261 | 1.487 |
  | V100 v14 | 0.052 | 0.174 | 0.262 | 1.239 |
  | V100 v16 | 0.047 | 0.165 | 0.245 | 1.165 |
  | L40S v14 | 0.032 | 0.084 | 0.120 | 0.552 |
  | L40S v16 | 0.028 | 0.082 | 0.117 | 0.515 |

  Jobs 54794775 / 54794777 / 54794780 (v15), 54795512 / 54795513 / 54795515 (v16).
- **Rejected: 4 rounds per step** (U = 4, with 16 or 8 lanes; v15 sweep). Up to 4U gathers in flight per lane did
  not pay: on the L40S kidney 0.523 (16/2) against 0.540 (16/4), 0.522 (8/2) and 0.531 s (8/4), and lymph
  0.120 against 0.122 / 0.129 / 0.129 s. On the V100 16/4 is 11 % slower on kidney. On the 2080 Ti 16/4 is 2 %
  faster on kidney, and 8/4 is faster on lung (0.048 against 0.058 s, a run with an outlier at 16/2). Nothing is
  better everywhere, so the default stays 16 lanes and 2 rounds.
- **Not done: one launch for all epochs of a small set.** On the L40S, nsys of lung_zoom (job 54795602): the main
  layout's epoch kernel takes 13.2 µs and the gap to the next one is 0.8 µs. A persistent kernel with a grid-wide
  barrier would save at most that gap. A small set's epoch is bound by the length of a node's chain of loads
  (row, ratios, positions), not by launches.
- **v17: the coarsening's long sums and three fills.**
  - **Long runs.** At kidney's levels 2 and 3 one part pair sums 265,611 and 229,349 entries. These are measured
    on the CPU's coarsening; the four longest at level 2 are 79,768 / 81,437 / 135,699 / 265,611 entries, at level
    1 at most 414. Each run is a chain of dependent float64 additions in one thread, kept in the CPU's order for its
    bits. The values now come 16 at a time, the next 16 loaded while these are added. On the L40S the two calls
    take 5.9 and 5.1 ms, about 22 ns an addition, which is the float64 addition's latency there. Shorter needs
    another order, and so other bits than the CPU's: not done.
  - **The pruning's fill, the graph's keys and the transition weights.** One warp per row, instead of a thread per
    row (stores 32 rows apart) or a thread per entry finding its row by binary search. The kept entries of a pruned
    row are placed by a ballot.
  - Layouts bit-identical to v14 on the L40S and the H100; the graph and coarsening checks are unchanged. Kidney
    1200 on the L40S: 0.515 -> 0.503 s.
- **Where kidney's time goes on the L40S after v17** (nsys, job 54803568; 0.519 s under nsys):
  - before the main layout, 90 ms: kernels 56 ms (run sums 12.4, sorts 11.3, the levels' epochs 8.7, voting 3.4,
    memberships 3.0, expansion 2.9) and 34 ms with the device idle;
  - of those 34 ms, 16.6 ms between the last level's expansion and the main layout: the host's rotation of the
    start and then `scale_start`, whose four `nth_element` passes over 438,842 doubles took 12 ms (timed on a dev
    A30 node);
  - the main layout, 389 ms: 1,199 epochs of 325 µs, the epoch kernel 248 µs of each. The hard negatives' steps
    take the other 77 µs: the radix sort's two passes 33 µs, its histogram and scan 7 µs, the scatter 21 µs, keys
    and buckets 10 µs, gaps about 6 µs.
- **v18: the start scale's order statistics from a sort on the device.** `scale_start` is split into its pieces in
  api.cpp: centring, quantile rank, linear quantile, factor. The CUDA path centres on the host, with the means summed
  in the host's order, then sorts each axis with CUB and reads the two order statistics each quantile needs. They
  are the values `nth_element` picks, so the factor is the same. Kidney: 12 ms -> 1 ms. Bit-identical to v14 on all
  four sets (dev A30 slice), and the suite passes there.
- **v19: the hard negatives' order by our own two-pass sort** (`whist_kernel`, `wpass_kernel`). One kernel counts
  both 7-bit digits of every bucket. Each pass ranks a tile of 4,096 nodes by its digit, in node order: a warp per
  512 nodes, peers found by 7 ballots. It finds the earlier tiles' counts by a decoupled look-back over integer
  counts, so the order does not depend on the order the tiles run in. Then it writes out through shared memory.
  The second pass writes the sorted coordinates and the ranks itself, so the scatter kernel is gone. The order is
  the same stable order by bucket, then index: layouts bit-identical to v14 (lung, pbmc, lymph, kidney) and to v17
  (kidney_x4), suite passing (dev A30 slice).
  - L40S, A/B in one allocation (job 54806330), main layout at 1200 epochs: kidney 0.384 -> 0.364 s, kidney_x4
    1.188 -> 1.170 s; lymph (no window) 0.075 s both.
  - Per kidney epoch (nsys, job 54806382, medians in µs):

    | | key | buckets, histogram, scan | pass 1 | pass 2 + scatter | sum | launches |
    |---|---|---|---|---|---|---|
    | CUB (v18) | 5.2 | 3.6 + 4.7 + 1.4 | 11.5 | 11.5 + 20.2 | 58 | 7 |
    | ours (v19) | 5.3 | 6.0 | 13.0 | 29.7 | 54 | 4 |

    The kernels save 4 µs, the three launches fewer about 13 µs. The second pass's random reads and writes (each node's
    position and its rank) are most of its time; the earlier estimate of 30 to 35 µs for the whole step assumed they
    would get cheaper, and they did not.
- **Where the epoch kernel's time goes now** (Nsight Compute, L40S, job 54811152, one mid-run epoch, v19, clocks
  at base as ncu sets them): issued warps per scheduler 0.70 (lymph) / 0.72 (kidney); 17.4 of 32 threads active per
  warp; 48 registers, theoretical occupancy 83 % (5 blocks of 256), achieved 63 %; L2 hit rate 81 %, L1 13-14 %.
  Sampled stalls: long scoreboard (gathers) 25 %, wait (fixed-latency dependencies) 24-27 %, not selected 14-15 %,
  selected 10 %, short scoreboard (MUFU) 7-8 %, branch resolving 6 %, math pipe throttle 5-6 %.
- **What a node's lanes do in an epoch** (CPU model of the pruned graph, `/tmp/lanesim.py`-style count, epochs 300,
  600, 900 alike): kidney rows of 23.6 entries (at most 252), 7.0 firing (30 %), 24.4 negatives; lymph 22.7, 6.9,
  23.9. With 16 lanes and 2 rounds a step a node steps through 32 slots per iteration, 1.26 iterations on average
  (a warp's two nodes take the larger count). Of those slots 15 % carry an attraction and 52 % a repulsion, and
  the attraction branch is issued for the whole warp whenever one lane's edge fires: the 17 of 32 active threads
  ncu reports.
- **v20: 64 threads per block for the epoch kernel** (was 256). A block's place on the SM is freed only when its
  slowest node is done; with 4 nodes a block instead of 16 the place comes back sooner. Same bits on every set and
  GPU tried (a node's sums do not depend on its block). Main layout at 1200 epochs, seconds:

  | GPU (job) | block | lung | pbmc | lymph | kidney |
  |---|---|---|---|---|---|
  | H100 (54834130) | 256 | 0.018 | 0.056 | 0.079 | 0.372 |
  | | 128 | 0.018 | 0.052 | 0.073 | 0.336 |
  | | 64 | 0.018 | 0.053 | 0.073 | 0.331 |
  | L40S (54811816) | 256 | 0.016 | 0.050 | 0.073 | 0.362 |
  | | 128 | 0.016 | 0.049 | 0.073 | 0.359 |
  | | 64 | 0.015 | 0.049 | 0.073 | 0.360 |
  | A30 MIG slice, dev (sm_80) | 256 | 0.115 | 0.547 | 0.922 | 4.17 |
  | | 128 | 0.107 | 0.484 | 0.820 | 3.76 |
  | | 64 | 0.107 | 0.475 | 0.807 | 3.69 |
  | RTX 2080 Ti (54835820) | 256 | 0.037 | 0.118 | 0.198 | 1.277 |
  | | 128 | 0.035 | 0.112 | 0.183 | 1.223 |
  | | 64 | 0.034 | 0.111 | 0.180 | 1.211 |
  | V100 (54835791) | 256 | 0.026 | 0.109 | 0.168 | 0.904 |
  | | 128 | 0.025 | 0.099 | 0.153 | 0.849 |
  | | 64 | 0.025 | 0.098 | 0.151 | 0.839 |
  | RTX 3090 (54835821) | 256 | 0.024 | 0.091 | 0.143 | 0.717 |
  | | 128 | 0.023 | 0.083 | 0.133 | 0.672 |
  | | 64 | 0.024 | 0.089 | 0.141 | 0.721 |

  The 3090 is the exception: 64 is no better than 256 there, 128 is 6 % faster. Its SM (sm_86) holds 1,536
  threads but at most 16 blocks, so blocks of 64 fill only 1,024 thread slots. The L40S (sm_89) allows 24 blocks
  of its 1,536 threads, the 2080 Ti (sm_75) 16 of 1,024, the others 32 of 2,048: there 64 fills every slot. The
  block size is therefore chosen at run
  time (`epoch_block`): the smallest of 64 and 128 with which the SM's block limit fills its threads, 128 on sm_86,
  64 elsewhere.

- **Rejected: one term per lane and slot** (`epoch_mix_kernel`, snapshot h12, removed). From the lane-use count
  above: a lane whose edge fires computes the attraction, the other lanes take the node's next negatives in lane
  order (a ballot and a popcount), so no lane idles while the warp runs the attraction branch. Attraction and
  repulsion share the distance, the power and a s^b + 1. The order of a node's sums changes, so the bits do too.
  Wall time of a call at 1200 epochs, seeds 0-2 (`qualmix.py`, jobs 54836696 H100 and 54836695 L40S):

  | data | H100 warp | H100 mix 16:2 | H100 mix 8:4 | L40S warp | L40S mix 16:2 |
  |---|---|---|---|---|---|
  | lung | 0.034 | 0.038 | 0.044 | 0.030 | 0.033 |
  | pbmc | 0.082 | 0.094 | 0.107 | 0.078 | 0.082 |
  | lymph | 0.109 | 0.127 | 0.137 | 0.111 | 0.116 |
  | kidney | 0.411 | 0.488 | 0.495 | 0.457 | 0.480 |

  Slower everywhere, 5 % (L40S) to 19 % (H100) on kidney: the ballot, the shared term's extra selects and the
  negatives' index arithmetic cost more than the idle lanes did. Quality was the same within the seeds' spread
  (kNN preservation, Leiden purity, centroid rho, span, edge length). The metrics were identical on the H100 and
  the L40S for every configuration and seed, one more check that the bits do not depend on the GPU.
- **Line by line** (Nsight Compute source counters, build with `-lineinfo`, L40S, job 54836304, kidney, one
  mid-run epoch, 64-thread blocks; 12,752 stall samples). The top lines:
  - 15.2 %: the first use of a row entry (`k = nf * x.y`), waiting for its load (long scoreboard). A node's work
    is a chain of three dependent loads: the row's offsets, its entries, the neighbours' positions. Both rounds'
    entry loads are already issued together, so the wait is the chain itself.
  - 4.3 %: the row salt, waiting for this epoch's `Step` (a global load every thread made); 3.8 % the row offsets.
  - Under 3.5 % each: the attraction branch, the two `__powf`, the Adam step's square roots, the negative count's
    division, the negatives' gather.
  - Follow-up v21, kept: this epoch's `Step` travels in the kernel's parameters (`Args::cur`, set by the host before
    each launch) instead of a load. Same bits. Main layout at 1200 epochs (jobs 54838232, 54838227, h13 against
    h16): H100 kidney 0.329 -> 0.326 s, kidney_x4 1.135 -> 1.120 s; L40S kidney 0.366 -> 0.365 s, kidney_x4 1.143
    -> 1.138 s. The 3090 (job 54838240) cannot tell 1-3 % apart: it slows as it warms up, kidney 0.672 s in the first
    round and 0.737-0.926 s in the second, whichever build runs.
- **Rejected: each row's first 32 entries in a padded table** (ELL, `ECA_UMAP_CUDA_ELL=1` in snapshot h15,
  removed). Slot c of node i at i * 32 + c, zeros past the row's end (a ratio of 0 never fires), so a node's
  first entry loads need not wait for its row offsets: the chain of three dependent loads above becomes two. Same
  bits. Main layout at 1200 epochs, seconds (jobs 54837467 L40S, 54837468 H100, 54837469 RTX 3090):

  | | L40S kidney | L40S kidney_x4 | H100 kidney | H100 kidney_x4 | 3090 kidney | 3090 kidney_x4 |
  |---|---|---|---|---|---|---|
  | h13 | 0.361 | 1.131 | 0.330 | 1.135 | 0.671 | 4.747 |
  | h15, table off | 0.363 | 1.149 | 0.337 | 1.152 | 0.704 | 4.806 |
  | h15, table on | 0.382 | 1.293 | 0.343 | 1.190 | 0.762 | 4.973 |

  (h13 on the 3090 equals the 128-thread build of the block-size table, 0.672: `epoch_block` picks 128 there.)

  Slower: rows hold 23.6 entries on average, so a third of the table's 256 bytes a node are padding read every
  epoch, and the table (112 MB for kidney, 450 MB for kidney_x4) competes with the positions for L2. The shorter
  chain did not make up for it. Even switched off, its branch cost 1-2 %.
- **The coarsening's long runs summed on the host** (v20, `LONG_RUN` = 4,096 in `coarsen.cu`): runs of 4,096
  entries or more go to the host, which adds them in the same order (about 1 ns an addition against 22 ns on the
  L40S's slow float64), while the device sums the rest. Same bits. Initialization on the L40S (job 54837546, h8e64
  against h13, two rounds): kidney 63-66 -> 55-59 ms, kidney_x4 279-296 -> 265-281 ms, lymph equal (25 ms).
- **The initialization's host steps visit only the sampled nodes** (h17; `Sampled::nodes` and `each` in
  `eca_umap.hpp`): the base case, the part anchors and the rotation's gather walked all n nodes to find the at most
  16,384 sampled ones; the long runs' host sums copy 32,768 values at a time instead of allocating and zero-filling
  one buffer as long as all of them. Same bits on both paths (CPU tests on the session node; GPU bits 6/6).
  Initialization, h16 against h17, two rounds of two calls (jobs 54839234 L40S, 54839235 H100):

  | | L40S lymph | L40S kidney | L40S kidney_x4 | H100 lymph | H100 kidney | H100 kidney_x4 |
  |---|---|---|---|---|---|---|
  | h16 | 25 ms | 55-59 ms | 264-282 ms | 29-32 ms | 59-69 ms | 288-299 ms |
  | h17 | 24-25 ms | 53-56 ms | 255-270 ms | 29-30 ms | 57-61 ms | 276-290 ms |

  About 4 % of the initialization, the main layout unchanged.
- **Two Python threads on one GPU** (h17, A30 slice, `dbg/two.py` in the run dir): two calls started together at a
  barrier, five fresh processes each from the kNN table and from a graph, gave what one call alone gives, bit for
  bit; so did a second call after a first in one process. compute-sanitizer's initcheck and memcheck on a
  2,000-node call: 0 errors. The first version of the test ran the threads in a new process and failed on the
  gpu partition: Slurm sets its GPUs to exclusive-process mode (`--gpu_cmode`, default exclusive), and the pytest
  process already held the GPU. On a 2080 Ti in that mode (job 54846569) the new process's first allocation
  failed with "CUDA-capable device(s) is/are busy or unavailable" while pytest held the device. (Dev's A30 slices
  stay in the default mode: MIG devices ignore `--gpu_cmode`.) The test now runs the threads in the pytest
  process.
- **A GPU the build has no code for.** The same job ran snapshot h17, built for sm_80 to sm_90 only, on the 2080 Ti
  (sm_75): `gpu_info()` said it was usable, the first kernel launch failed, and every later call in the process
  failed as "invalid device ordinal": CUB's first call caches the device count, and `cudaGetDeviceCount` returned
  the launch's error, so the count stayed -1 (`cub/util_device.cuh`). Now `pool()` asks each device once, before
  any launch, whether the build's kernels run there (`cudaFuncGetAttributes` on an empty kernel), and stops with
  CUDA's reason ("no kernel image is available for execution on the device", or "busy or unavailable");
  `gpu_info()` asks the same, so it is false on such a GPU. This matters more now that Pascal is not built.
- **The register cap per GPU** (`__launch_bounds__` minimum 6 blocks of 256: 40 registers instead of 48, no
  spills). Same bits. H100 (job 54807912): kidney 0.375 -> 0.346 s, lymph 0.080 -> 0.077, pbmc 0.057 -> 0.055, lung
  equal. L40S (job 54834634): slower, kidney 0.361 -> 0.371, lymph 0.073 -> 0.075, kidney_x4 equal. With 64-thread
  blocks the H100 is faster without the cap (0.331 against 0.346 s for the cap alone). Both together (job
  54835823, kidney, two rounds): 64-thread blocks 0.330-0.331 s; with the cap at 24 blocks of 64 0.328-0.329 s;
  128-thread blocks capped at 12 blocks 0.331-0.332 s, uncapped 0.336 s. Under 1 %: no per-GPU register cap.
- **Rejected: renumbering the nodes for locality.** Measured before writing it. `perm_test.py` (run dir) relabels
  the same kNN table three ways and times the main layout at 1200 epochs (L40S, job 54807856, seconds, second run):
  as given, a random order, and the Morton order of the finished layout. The last is the best order any
  renumbering could reach, since graph neighbours end up next to each other.

  | data | as given | random | Morton of the result |
  |---|---|---|---|
  | lymph | 0.074 | 0.077 | 0.069 |
  | kidney | 0.366 | 0.364 | 0.356 |
  | kidney_x4 | 1.161 | 1.183 | 1.194 |

  At most 7 % even with the order taken from the answer, and the 1.76M set gets slower. Most gathers are
  negatives, uniform over all nodes or over a 200,000-node window of the projection order, so no numbering gives
  them locality. Not worth the bits it would change.
- **Outside the computation** (L40S, job 54810022; `device memory given back` is a new verbose line). Of a call
  from the kNN table, besides `total (cuda)`:
  - giving the pool's memory back when the call returns (`TrimPool`): kidney 17-18 ms, lymph 4 ms, lung 0. A build
    that keeps the memory (as CuPy's and PyTorch's allocators do) saves exactly that and nothing else: the next
    call's `total (cuda)` is the same, so getting the memory again costs nothing measurable. Owner 2026-12-05:
    keep it; `TrimPool` removed after h18, so a process holds up to its largest call's peak until it exits. h21 against h18,
    whole calls from the kNN table, best of 3 in one process, two rounds (L40S, job 54858056): kidney 0.457-0.458
    -> 0.441-0.443 s at 1200 epochs, 0.154 -> 0.137 s at 200; lymph 0.113-0.114 -> 0.106-0.108 s, 0.051-0.052 ->
    0.045-0.047 s. Same bits; suite 38 passed, 1 skipped.
  - the Python side (checks, `_anchor`'s sample PCA): 13 ms for lymph and kidney (session node, GPU call stubbed),
    about half `_finite` over the data and half `_anchor`. Rejected: a sum instead of the blockwise `isfinite`
    (a finite sum means every value is finite). On a 438,842 x 50 float32 array (session node, best of 5): blockwise
    `isfinite` 10.5 ms, float32 sum 9.3-11.2 ms, float64 sum 17.8 ms, min and max 15.1 ms.
  - hoststeps.py's walls included reading the kNN table from its npz inside the timed call (about 30 ms for
    kidney): fixed in the script. The tables above come from dev_test.py, which reads before timing.
- **The window sort's share** (nsys of h15, L40S, kidney, main layout at 1200 epochs): 371 ms wall, 366 ms of
  kernels; the epoch kernel 295 ms, the two sort passes 52.7 ms (22 us each), the histogram 7.4 ms, the keys 6.7 ms;
  the gaps between launches 0.9 us each, 5.5 ms in all, so launching an epoch as one CUDA graph could save a few ms
  at most (not tried).
- **Rejected: other tile shapes for the sort passes** (`EU_WTPB` threads and `EU_WIPT` nodes a thread, snapshots
  h19 and h19a-f; h18's shape, kept, is 256 x 16, snapshot h19c). The bits do not depend on the shape (tiles hold consecutive nodes,
  warps consecutive ranges). Kidney / kidney_x4 main layout at 1200 epochs, seconds, best of two rounds (jobs
  54855143 L40S, 54855144 H100):

  | threads x nodes | tile | L40S kidney | L40S x4 | H100 kidney | H100 x4 |
  |---|---|---|---|---|---|
  | 128 x 16 | 2,048 | 0.357 | 1.129 | 0.329 | 1.132 |
  | 256 x 8 | 2,048 | 0.354 | 1.133 | 0.323 | 1.120 |
  | 512 x 4 | 2,048 | 0.357 | 1.132 | 0.324 | 1.117 |
  | 256 x 16 (kept) | 4,096 | 0.358 | 1.124 | 0.327 | 1.123 |
  | 512 x 8 | 4,096 | 0.357 | 1.129 | 0.322 | 1.121 |
  | 128 x 8 | 1,024 | 0.361 | 1.152 | 0.330 | 1.131 |
  | 256 x 4 | 1,024 | 0.362 | 1.149 | 0.329 | 1.128 |

  At most 2 % from the kept shape (H100 512 x 8 against 256 x 16 on kidney: 0.322 against 0.327 s): not worth a
  shape per GPU.
- **Rejected: a windowed look-back** (`EU_WLB`, snapshots h19w16 and h19w8). The reasoning was that the last tiles
  of a pass wait through a chain of single L2 round trips (one predecessor at a time). Instead the block read the
  words of 16 (or 8) earlier tiles at once, each digit's thread walked them in shared memory, and a word not yet
  written was waited for alone (with 128 x 16 tiles). Same bits (the counts are integers). Slower: L40S kidney
  0.375 / 0.371 s against 0.357, H100 0.357 / 0.346 against 0.329, kidney_x4 2-3 % slower; nsys (L40S): a pass
  28.1 us against 21.6. So the chain was not what the passes wait on.
- **Where the sort passes wait** (Nsight Compute source counters, h19L = h19 with `-lineinfo`, L40S, kidney, one
  mid-run pass of each kind, warm caches): the second pass (ranks, sorted coordinates) is the longer one, 29 us
  against 13 us in nsys (h19c). Its stall samples: 44.5 % on `sorted[pos] = xy[v]`, 11.8 % the look-back's wait,
  10.7 % the first use of the pass's input. The first pass: 20 % the first use of the keys, 20 % the look-back's
  wait. Both run 215 blocks with 12 % of the warps an SM can hold.
- **Rejected: a thread's gathers before its stores in the second pass** (h20). The idea: a store to `sorted` might
  change `xy` as far as the compiler knows, so each of a thread's 16 gathers would wait for the store before it.
  Issuing all 16 first changed nothing: L40S kidney 0.366 against 0.364 s, H100 0.328 against 0.326 s (jobs
  54857004, 54857006), nsys (job 54857007) the second pass 30.7 against 29.3 us. The gathers already overlapped;
  what the pass pays for is 438,842 random reads of positions and as many scattered writes of ranks, which the
  hard negatives need. With this, the sort passes are left as they are.
- **Rejected: 16-bit bucket keys for the hard negatives' sort** (2 + 4 bytes an element a pass instead of 4 + 4).
  On a dev A30 slice kidney's layout took 4.205 s against 4.188 s, both twice, with the same bits; CUB's 16-bit
  path is no faster there. Not measured on a full GPU.
- **H100 (first run, job 54803396).** The same bits as the other GPUs. No faster than the L40S on our layout:
  kidney 0.496 against 0.503 s, lung 0.031 against 0.028 s. Its clock is 1.98 GHz against 2.52, and the epoch
  kernel waits on latency, not bandwidth. Occupancy there is 40 of 64 warps (45 registers, five blocks of 256), so
  the register cap may be worth trying again on this GPU alone.
- **Rejected: graph terms in float32** (`ECA_UMAP_CUDA_GRAPH_F32=1`, removed after v10). The membership terms as
  `(double)expf(-d / sigma)` instead of float64 `exp`: 2,786 of 378k weights differ on lung_zoom (1,543 rows),
  11,215 rows on lymph, 40,390 on kidney, at most 6e-5 relative. On the 2080 Ti (float64 at 1/32 of float32) the
  graph took 0.056 s instead of 0.070 s on kidney and 17 instead of 20 ms on lymph (job 54787664): under 1 % of
  a run, not worth a graph that differs from the CPU's.

### Against cuML (2080 Ti, same node, seconds from the kNN table)

| data | cells | eca-umap 200 | cuML 25.12 200 | eca-umap 1200 | cuML 25.12 1200 | cuML 26.10 1200 |
|---|---|---|---|---|---|---|
| lung_zoom | 17,756 | 0.050 | 0.093 | 0.074 | 0.142 | 0.38 |
| pbmc_cross | 67,573 | 0.143 | 0.211 | 0.261 | 0.455 | 1.18 |
| lymph | 122,695 | 0.189 | 0.386 | 0.420 | 0.778 | 2.27 |
| pansci_kidney | 438,842 | 0.835 | 3.99 | 2.13 | 5.43 | 13.9 |

- The eca-umap column is v6 (sh03-12n07). The cuML 25.12 times are from the v5 job on the same node. cuML 25.12
  from a random initialization at 1200 epochs: lymph 0.467 s, kidney 1.98 s, close to our whole run on kidney. Its
  spectral initialization is what costs it; its graph and layout alone are a bar our layout has to clear too.
- **cuML 26.10 is 2.6 to 2.9 times slower than 25.12 at 1200 epochs on this GPU, and slower at 200 too.** Why has
  not been looked into.
  - Its bundled cupy cannot JIT-compile its CUB kernels here: NVRTC fails with "incomplete type
    `__nv_fp8_e8m0`" in cupy's CCCL headers. So only its total is measured, not its steps (`TOTAL_ONLY=1`).
- **cuML 25.12's steps** (2080 Ti, kidney): `fuzzy_simplicial_set` 0.30 s. Spectral initialization plus 200
  epochs: 3.25 s. Random initialization plus 200 epochs: 0.34 s. Its spectral initialization (Lanczos) is most of
  its time on large data.

### Against cuML on the H100 and the L40S (v17, same node each, seconds from the kNN table)

| data | cells | eca-umap 200 | cuML 25.12 200 | eca-umap 1200 | cuML 25.12 1200 | cuML 26.10 1200 |
|---|---|---|---|---|---|---|
| H100 lung_zoom | 17,756 | 0.017 | 0.074 | 0.031 | 0.079 | 0.349 |
| H100 pbmc_cross | 67,573 | 0.040 | 0.156 | 0.087 | 0.268 | 0.717 |
| H100 lymph | 122,695 | 0.054 | 0.283 | 0.120 | 0.445 | 0.984 |
| H100 pansci_kidney | 438,842 | 0.164 | 2.011 | 0.496 | 2.473 | 3.247 |
| L40S kidney_x4 | 1,755,368 | 0.671 | 9.92 | 1.667 | 11.90 | 17.71 |

- kidney_x4 is synthetic, made for timing at this size (`big/upsample.py`). Each of kidney's cells gets three
  copies, jittered by normal noise of 0.25 times its nearest-neighbour distance spread over the 30 dimensions. Then
  brisc's kNN with k = 15 (63 s on 4 CPUs). It has no reference graph, so there are no quality metrics.
- At 1200 epochs eca-umap is 2.6 to 5.0 times faster than cuML 25.12 on the H100, and 7.1 times on the L40S at
  1.76M cells. At 200 epochs it is 3.9 to 12.2 times faster on the H100, and 14.8 times on the L40S at 1.76M.
  cuML's spectral initialization is most of its time on large data: on kidney_x4, 8.5 of its 9.9 s at 200.
- Jobs 54803396 (H100: eca-umap, cuML 25.12 and 26.10), 54803741 (L40S, kidney_x4).

### Against cuML on the L40S and the H100 (h17, same node each, seconds from the kNN table)

Jobs 54847735 (L40S, sh04-11n09) and 54847740 (H100, sh04-01n01), `devjob.sh` with `SRC=snap/h17`: eca-umap's
whole call from the kNN table (`dev_test.py`, 8 CPU threads for the host steps), then cuML 26.10 (`TOTAL_ONLY=1`)
and cuML 25.12 (`prof_cuml.py`), best of 3 after warm-ups. eca-umap's layouts had the same bits on both GPUs.

| GPU, data | cells | eca-umap 200 | cuML 25.12 200 | cuML 26.10 200 | eca-umap 1200 | cuML 25.12 1200 | cuML 26.10 1200 |
|---|---|---|---|---|---|---|---|
| L40S lung_zoom | 17,756 | 0.019 | 0.054 | 0.079 | 0.031 | 0.100 | 0.291 |
| L40S pbmc_cross | 67,573 | 0.037 | 0.153 | 0.207 | 0.078 | 0.276 | 0.560 |
| L40S lymph | 122,695 | 0.049 | 0.249 | 0.336 | 0.110 | 0.404 | 0.811 |
| L40S pansci_kidney | 438,842 | 0.153 | 2.125 | 2.295 | 0.449 | 2.500 | 3.315 |
| L40S kidney_x4 | 1,755,368 | 0.603 | 9.769 | 9.567 | 1.542 | 12.22 | 17.97 |
| H100 lung_zoom | 17,756 | 0.020 | 0.080 | 0.105 | 0.034 | 0.096 | 0.328 |
| H100 pbmc_cross | 67,573 | 0.039 | 0.168 | 0.212 | 0.082 | 0.265 | 0.726 |
| H100 lymph | 122,695 | 0.050 | 0.273 | 0.365 | 0.109 | 0.439 | 0.983 |
| H100 pansci_kidney | 438,842 | 0.134 | 1.954 | 2.088 | 0.407 | 2.441 | 3.137 |
| H100 kidney_x4 | 1,755,368 | 0.538 | 7.015 | 7.394 | 1.476 | 12.96 | 10.84 |

- Against the faster cuML at the same epochs: 2.9-16 times at 200, 2.8-7.9 times at 1200. At its default 1200
  epochs eca-umap is faster than cuML at its default 200 on all five (kidney 0.449 against 2.125 s).
- cuML's own times scatter: on the H100 kidney_x4 its deterministic mode (`random_state=0`) took 7.38 s at 1200
  epochs against 12.96 s without it, and 26.10 beat 25.12 there only.
- Against v17 (table above): eca-umap's kidney at 1200 on the H100 0.496 -> 0.407 s.

### The coarsening on the GPU

Each step of the CPU's coarsening has a parallel form with exactly the CPU's result:

- **Hubs.** A stable radix sort of the float degrees' bits. Ties keep node order, as the CPU's
  (degree, node) order does.
- **Vote.** One warp per candidate, with its row in shared memory. Lane l takes the labels first met at
  positions l, l + 32, ...
  - Each label's sum is taken in row order in float32, as the CPU's `vote[l] +=`.
  - The warp then takes the maximum of (sum, first position) among sums at the threshold or above. That pair is
    unique, and it is the label the CPU's scan keeps: ties go to the later first occurrence.
  - The threshold of coarse levels (a share of the row's float64 total) is computed once per level.
- **Leftovers.** On the CPU a leftover sees the labels the earlier leftovers got, so the walk looks serial. The
  GPU version has three steps:
  1. Each leftover scans its own row for the first node labelled at its time: a non-leftover, or an earlier
     leftover.
  2. Rows with neither walk in one thread, in node order.
  3. The others follow their chain of earlier leftovers.

  Kidney level 1 has 49,178 leftovers. The single-thread walk took 52 ms on the 2080 Ti.
- **Summed weights.** Each part pair's sum is taken in the CPU's order: a stable sort keeps node order, then row
  order, and each run is summed in one thread. At the top level the weights are float32 and their float64 sum is
  exact, but below it they are float64 sums themselves.
  - With CUB's `ReduceByKey`, kidney level 2 differed from the CPU while lung, pbmc and lymph happened to match.
- **Pair keys and transition weights.** One thread per entry, each finding its row by binary search. With one
  thread per row, the warps waited on the longest rows (level-2 degrees go up to 11,686).

| kidney, levels 1 + 2, 3 repeats, A30 MIG 1g slice | before | after |
|---|---|---|
| vote | 407 ms | 90 ms |
| transition weights | 182 ms | 48 ms |
| pair keys | 66 ms | 13 ms |

**Bug found on the way.** A launch of zero blocks fails with "invalid configuration argument". That error stays
pending, and the next CUB call returned it as "invalid device ordinal". The label propagation's last
candidate list is often empty. `blocks()` now launches at least one block, and every kernel checks its bound.

## Against other UMAP implementations

### On the CPU (2026-12-04, 0.1.0)

Jobs 54763746 (16 threads) and 54763748 (1 thread) on one Rome node (sh03-01n06, EPYC 7502), run dir `vs/`. Every
tool gets the same kNN table (15 neighbours, the cell itself first), `min_dist` 0.5, its own default initialization
and its own parallel mode; the time is the call that turns the table into a layout, after an untimed warm-up, one
process per run, threads pinned:

- eca-umap: the 0.1.0 wheel.
- umap-learn 0.6.0 (`compatibility_layout=False`: the new pipeline) and 0.5.12, `random_state=None` (its parallel
  mode; a seed makes it serial), numba warmed up on the same data.
- brisc (a Cython port of umap-learn 0.5's layout), `hogwild` above one thread (it takes threads only then).
- umappp 3.3.2 from our own C++ driver (scranpy 0.3.1 never parallelizes the optimization), its own time.
- uwot 0.2.5 (R 4.4.2), `fast_sgd = TRUE` (its parallel SGD).

Seconds, 16 threads:

| data | cells | epochs | eca-umap | brisc | umap-learn 0.6 | umap-learn 0.5 | umappp | uwot |
|---|---|---|---|---|---|---|---|---|
| lung_zoom | 17,756 | 200 | 0.163 | 0.500 | 1.005 | 1.320 | 4.745 | 1.619 |
| lung_zoom | 17,756 | 1200 | 0.453 | 2.134 | 4.928 | 5.368 | 27.22 | 5.149 |
| pbmc_cross | 67,573 | 200 | 0.421 | 2.671 | 3.964 | 5.760 | 18.40 | 8.425 |
| pbmc_cross | 67,573 | 1200 | 1.544 | 9.356 | 20.21 | 20.48 | 105.4 | 21.95 |
| lymph | 122,695 | 200 | 0.698 | 5.174 | 7.260 | 18.82 | 32.19 | 15.85 |
| lymph | 122,695 | 1200 | 2.672 | 20.17 | 37.61 | 45.31 | 188.1 | 38.30 |
| pansci_kidney | 438,842 | 200 | 5.020 | 37.30 | 41.59 | 93.19 | 146.6 | crashed |
| pansci_kidney | 438,842 | 1200 | 26.42 | 72.50 | 217.3 | 188.0 | 684.1 | crashed |

One thread, 200 epochs: eca-umap 0.93 / 3.92 / 7.16 / 29.9 s on the four sets; brisc 4.89 / 20.4 / 36.3 / 153 s;
umap-learn 0.6 8.44 / 40.5 / 74.0 / 303 s; umap-learn 0.5 7.94 / 34.2 / 77.3 / 340 s; umappp 6.22 / 25.6 / 47.5 /
242 s; uwot 5.09 / 23.0 / 42.4 s, crashed on the kidney.

- uwot crashed on the kidney in its spectral initialization (a segmentation fault in RSpectra's shifted
  eigensolver, after the unshifted one failed). Its dependencies came from a personal R library; see the clean
  library below.
- Quality at the same epochs (`quality.py`): the 15-neighbour preservation of eca-umap's layouts is a little below
  the others' at its compact start (lung_zoom 0.161 against 0.164-0.171 at 1200 epochs; kidney 0.020 against
  0.021), cluster purity the same. The correlation of the distances between cluster centres, at 1200 epochs, is
  lower than the others' on lung_zoom (0.44 against 0.56-0.60) and the kidney (0.30 against 0.32-0.44) and inside
  their range on pbmc_cross and lymph. At 200 epochs eca-umap's kidney is not finished (purity 0.856 against
  0.867-0.901, centre correlation 0.13); its default above 10,000 cells is 1200 epochs.

### uwot in a clean library, and TorchDR, on the CPU (2026-12-05, 0.1.1)

Owner 2026-12-05: "uwot 你再想办法比一下，环境调好。torchDR也要比比". Jobs 54877529 (16 threads, sh03-01n43) and
54877534 (1 thread, sh03-01n05), Rome, same protocol as above (`vs/plan2-16.txt`, `plan2-1.txt`). eca-umap is
snap/h21 (= the release's code, built with the GPU path, on nodes without a GPU).

- **uwot** 0.2.5 with its dependencies from CRAN in a library of its own (`vs/rlib2`, R 4.4.2, gcc 12.4, CRAN's
  flags; `Rscript --vanilla`), three ways (`uwot_one2.R`):
  - its default, the spectral initialization through RSpectra 0.16.2: crashes on pansci_kidney here too (the same
    segmentation fault in the shifted eigensolver), so it is RSpectra on this graph, not the old library;
  - the same through irlba (uwot's path when RSpectra is not installed): had not finished pansci_kidney's
    initialization after 25 minutes on 4 CPUs (job 54873824, Broadwell);
  - `init = "spca", init_sdev = 1` from the 30 coordinates the table was built from: uwot's own fallback when a
    spectral start is not possible (a disconnected graph). Fastest of the three on every set, and its quality is
    the default's or better (15-neighbour preservation 0.167-0.171 on lung_zoom, centre correlation on lymph 0.46
    against 0.21).
- **TorchDR** 0.5 (torch 2.14.1) with its kNN search replaced by the table (below), 16 torch threads, eager.

Seconds, 16 threads, 200 / 1200 epochs; uwot is the fastest of its three:

| data | cells | eca-umap 0.1.1 | uwot | TorchDR |
|---|---|---|---|---|
| lung_zoom | 17,756 | 0.161 / 0.433 | 1.33 / 4.77 | 3.21 / 18.1 |
| pbmc_cross | 67,573 | 0.408 / 1.50 | 4.16 / 17.6 | 12.6 / 72.6 |
| lymph | 122,695 | 0.673 / 2.61 | 6.87 / 29.5 | 23.8 / 177 |
| pansci_kidney | 438,842 | 5.34 / 25.3 | 21.8 / 94.0 | 126 / 748 |

One thread, 200 epochs: eca-umap 0.88 / 3.80 / 7.05 / 29.1 s, uwot 4.75 / 18.6 / 33.2 / 123 s. eca-umap's times
are within 6 % of 0.1.0's on the other node (above).

### Against cuML and TorchDR on the L40S (2026-12-05)

Job 54874207 (sh04-07n11), one node for all three, each the whole call from the kNN table, best of 3 after
warm-ups (`vs/tdrjob.sh`):

- eca-umap snap/h21 (`dev_test.py`, 8 host threads); every layout the same bits twice.
- cuML 25.12 (`prof_cuml.py`), its default (non-deterministic) mode.
- TorchDR 0.5 (`vs/prof_torchdr.py`): `torchdr.UMAP(n_neighbors=15, min_dist=0.5, max_iter=E)` with its defaults
  otherwise (start from the PCA of X, SGD with a linear decay, 5 negatives per sampled edge). It takes no kNN
  table, so the table goes in where it would search (`affinity_in._distance_matrix` returns the 14 neighbours after
  the cell itself, squared: its metric), copied to the GPU inside the timed call. One of its iterations is one
  epoch of umap-learn's edge schedule; it ran all E of them.

| data | cells | eca-umap 200 | cuML 200 | TorchDR 200 | eca-umap 1200 | cuML 1200 | TorchDR 1200 |
|---|---|---|---|---|---|---|---|
| lung_zoom | 17,756 | 0.017 | 0.067 | 0.251 | 0.030 | 0.080 | 1.28 |
| pbmc_cross | 67,573 | 0.034 | 0.124 | 0.410 | 0.076 | 0.279 | 1.82 |
| lymph | 122,695 | 0.044 | 0.242 | 0.679 | 0.105 | 0.372 | 3.01 |
| pansci_kidney | 438,842 | 0.135 | 2.089 | 3.167 | 0.443 | 2.481 | 14.63 |
| kidney_x4 | 1,755,368 | 0.529 | 12.25 | 12.41 | 1.470 | 13.29 | 55.54 |

- TorchDR's layouts are of the same quality as cuML's and eca-umap's at 1200 epochs (15-neighbour preservation
  0.173 / 0.036 / 0.051 / 0.021 on the four sets with references, cuML 0.172 / 0.035 / 0.052 / 0.021, eca-umap 0.162
  / 0.033 / 0.049 / 0.020; purity alike; the centre correlation lower than eca-umap's on all four).
- **TorchDR's `compile=True`** (owner: compile it, and time it compiled) never reaches compiled steady state, so its
  eager times above are its best:
  - In the science image it fell back to eager at once (no C compiler, which triton needs).
  - In python:3.12-trixie (gcc 14, `vs/tdrjob2.sh`, job 54878290) it compiled, but had not finished lung_zoom after
    30 minutes and was cancelled.
  - Why (job 54882028, `vs/tdr_diag.py`, `TORCH_LOGS=recompiles`, lung_zoom, 30 iterations per fit, one object): the
    repulsive step resumes after a graph break (`Tensor.item()` in `pack_to_rowwise`) on a tensor whose length is
    the number of negatives drawn that iteration, which changes every iteration, so dynamo recompiles that frame for
    almost every iteration (116 times in 4 fits; marking the size dynamic does not happen for a resumed frame's stack
    tensor). Each fit also makes a new optimizer, which the training step guards on. The first fit took 67 s, 54 s
    of them compiling; later ones 5.1-5.6 s, 4.9-5.4 s compiling; the rest, 0.19 s for 30 iterations, is slower per
    iteration than eager (0.25 s for 200).
  - At torch's default limit of 8 recompiles per frame it gives up after them and runs eager, which is what a user
    gets.
- kidney_x4 is synthetic: pansci_kidney's cells and three copies jittered by a quarter of each cell's
  nearest-neighbour distance, its kNN table by brisc (63 s; `big/upsample.py`).

### What their code does that we could take (2026-12-06)

Owner: "learn from what others do well, whether they are faster than us or not". Six readers, one per code base,
read as text only (nothing of theirs built or run): uwot 0.2.5, cuML 25.12 with NVIDIA's out-of-core paper (MLSys
2026), TorchDR 0.5, umappp 3.3.2, umap-learn 0.6 with brisc, ibUMAP 0.2.0 (arXiv 2610.01445). 47 techniques; each
checked against this code and this file, merged to 7 candidates, the top 5 checked by a skeptic each.

- **Taken: the hard negatives' order ranked in parallel** (below, 0.1.2). Not from their code: the readers found
  that above 200,000 cells the CPU scaled 6x at 16 threads against 10x on lymph, and the skeptic traced it to the
  per-epoch serial part of `project()`. Huge pages and page placement (brisc's madvise) were refuted for us.
- **Taken: Ctrl-C between epochs** (brisc checks signals every epoch, uwot has an epoch callback).
- **Not needed: disconnected components.** umap-learn 0.6, and so eca-umap, give a coarse node that no label reaches
  a random part. A small component can then start inside an unrelated cluster (uwot and brisc start such graphs from
  PCA instead). On the 19 sweep sets only ts_heart (a 91-cell component) and parse_brain_f (109 cells) are small
  enough to lose their part; in all their saved layouts (start 0.15 and 1, three seeds, 1200 epochs) the component is
  one island of its own, 4.5-8 away from any other cell against island cutoffs of 0.33-0.84. Only its neighbour
  changes with the seed, which the graph does not decide anyway.
- **Not worth it:** a caller's start (`init=`) and transform (no eca-rsi use; a warm start carries the previous
  round's artefacts on, and saves at most the initialization, 5 % on lymph); a frozen table of a and b (scanpy has
  already imported scipy.optimize in eca-rsi; the values are the same bits across SciPy 1.16 and 1.18); accepting
  round-off negative distances (0.1.1 rejects them on purpose; eca-rsi passes a graph); a stream per host thread on
  the GPU (only for many small concurrent calls, none in eca-rsi).
- **Already done, or done better here:** fast powers (uwot's approx_pow; ours one log2 for both forces), per-node
  random streams and deterministic parallel schemes (uwot's batch mode, umappp's conflict-checking dispatcher, which
  scales 1.3-1.65x at 16 threads; ours hashes and a snapshot), per-edge schedule counters (cuML, TorchDR, umappp,
  brisc; ours closed form), the attraction once per edge with pre-rounded atomics (cuML; a kernel bound by latency
  would gain nothing, "Considered but not tried"), Newton or float32 bandwidth searches (would break scanpy's graph
  bits, which Leiden needs; the whole graph takes 0.08 s on lymph).
- **ibUMAP's FFT field** cannot express the hard-negative window (its expectation depends on the projection rank, not
  on distance alone), needs a cap of the force coefficient for its accuracy, and changes bits with FFTW's thread
  count. On the GPU their field alone is 0.9 ms per epoch at 1.14M cells (A5000), where our whole epoch is 0.94 ms at
  1.76M (L40S).
- Why the others are slower, from their code: cuML launches a thread per edge every epoch although about 30 % fire,
  and keeps three floats per edge; TorchDR launches a dozen kernels per epoch over all edges and masks the ones that
  do not fire, and its `torch.compile` never settles (above); umappp's parallel mode is one thread drawing every
  random number.

## 0.1.2: the hard negatives' order ranked in parallel, Ctrl-C (2026-12-06)

**Ranking.** Above `negative_selection_range` nodes every epoch sorts the nodes by a random projection (`project()`,
a stable counting sort of B = 16,384 buckets in chunks of the nodes). 0.1.1 zeroed the nch x B counters (nch = 2 x
threads chunks, 4 MB at 16 threads) and turned them into ranks on the main thread alone, bucket by bucket across the
chunks: 524,288 steps 128 KB apart at 16 threads, each a new page. Now each chunk zeroes its own counters while
counting, blocks of 512 buckets are ranked in parallel (each walking the chunks' rows over its own buckets), the
16,384 bucket totals are summed in order, and the scatter adds the two. The counters are int32 (2 MB). The ranks are
the same integers, so the layouts are the same bits.

Rome (EPYC 7502, sh03-01n43, job 54886430, `prof012/`), pinned, from the kNN table, best of two (one at 1 thread);
the ranking = the timed serial part of 0.1.1, the parallel ranking of the change:

| pansci_kidney (438,842) | 0.1.1 | its ranking | change | its ranking |
|---|---|---|---|---|
| 1 thread, 200 epochs | 29.37 s | 0.51 s | 28.20 s | 0.011 s |
| 4 threads, 200 | 8.41 | 0.51 | 7.68 | 0.004 |
| 8 threads, 200 | 5.23 | 0.75 | 4.44 | 0.009 |
| 16 threads, 200 | 5.05 | 2.27 | 2.70 | 0.017 |
| 16 threads, 1200 (the default) | 27.00 | 13.47 | 11.37 | 0.105 |

- At 16 threads and 1200 epochs 0.1.1 spent 11.2 ms of each 21.7 ms epoch ranking; the whole `project()` went from
  14.85 to 1.06 s, the epoch kernel from 11.12 to 9.30 s (not analysed; it no longer shares the caches with the
  ranking's 4 MB walk). 16 threads are now 10.4 times one thread at 200 epochs, against 5.8.
- lymph (122,695; no window in the main layout) unchanged: 0.68 / 0.70 s at 200 epochs, 2.64 / 2.63 s at 1200.
- Same bits as 0.1.1: the 10 layouts of the job (both sets, 1-16 threads, 200 and 1200 epochs), and locally 9 more
  with the window on 6,000 nodes (nsel 500, 700, 3,000; 1, 4, 8 threads; graph and kNN input) against the 0.1.1 wheel.
- The readers' and skeptic's estimate before measuring was 1-6 ms per epoch; it was 11.

**Ctrl-C.** `umap()` on the CPU asks Python's signal handlers between epochs (main layout and every coarse level),
at most every 0.2 s, when called from Python's main thread: the C++ core gets a check from the Cython wrapper that
takes the GIL and calls `PyErr_CheckSignals`; when a handler raises (Ctrl-C: KeyboardInterrupt) the call unwinds and
Cython keeps the handler's exception over the C++ one (`__Pyx_CppExn2PyErr` lets a set Python error pass). Before, a
kidney layout at one thread (minutes) could not be interrupted. Other threads never take the GIL for it. Not on the
GPU (its calls take seconds at most). Tests: a SIGALRM handler's exception ends a 300,000-epoch layout within 5 s
and the next call gives the same bits as before.

**Review** (three readers, a skeptic per finding). Two findings held and are fixed:
- While the team is pinned the caller runs on one CPU, and the check now runs Python code there (signal handlers,
  the garbage collector); a thread or process a handler starts would inherit that one CPU for life. The check now
  runs with the caller's own CPU set and the caller is pinned again after it; a call made from a handler during the
  check keeps the outer pinning (`Pin` does not pin while `caller_set` is held).
- The signal test could pass without reaching the check: the 0.3 s alarm could land in the first `find_ab_params`
  call, which imports scipy.optimize (0.4 s cold). The test now calls it before arming, asserts that the exception
  came through `_core.pyx`, and runs with one thread per CPU (pinned) and asserts that the handler saw, and the
  caller got back, the whole CPU set.
- And: the thread test at 6,000 nodes never changed the chunking (CH stays 4,096 up to 8,192 x threads nodes), so
  `_core._projection_order` (a test hook) is now compared with numpy's stable argsort of the buckets at 5,000,
  40,000 and 200,003 nodes and 1, 2, 3, 8 threads (2 to 17 chunks); `optimize_layout` rejects more than 2^31 - 1
  nodes, which the int32 counters assume. Not changed: the GIL taken every 0.2 s on the main thread (a thread
  holding it delays the epoch by at most a switch interval), and the scatter of `project()`, still about 10 % of
  the 16-thread layout on kidney and flat from 4 to 8 threads (not this change; measure its parts before touching
  it). Suite: 32 passed, 12 skipped (no GPU); 9 window cases against the 0.1.1 wheel: same bits.

## Outside the epochs: the graph, the projection's scatter, the wrapper (2026-12-06)

The owner's order after 0.1.2: the speed items that keep the bits first, epochs by convergence last (fewer epochs make
everything outside the epochs a larger share). Run directory `prof013/`: `prof_patch.py` adds part timers to a stage
copy (never committed): every region of the initialization per level, the main layout's `project()` parts, the
force ratio and the kernel, the fuzzy graph's parts, and the Python wrapper's steps; `summ.py` and `comp.py` tabulate
them. Rome (EPYC 7502), the first T CPUs of a 16-CPU job, pinned, from the kNN table, 200 epochs unless said.

**Where the time goes**, 0.1.2 at 16 threads (job 54921669; seconds; in brackets one thread):

| | pansci_kidney (438,842) | lymph (122,695) |
|---|---|---|
| wall | 2.87 (28.3) | 0.70 (7.0) |
| main layout's epoch kernel | 1.64 (22.1) | 0.39 (5.8) |
| fuzzy graph from the kNN table (`fuzzy_graph_csr`) | 0.36 (1.62) | 0.08 (0.42) |
| initialization | 0.47 (3.56) | 0.17 (0.76) |
| ... coarse levels' layouts | 0.18 (1.47) | 0.05 (0.37) |
| ... summed weights between parts (`summed`) | 0.10 (0.70) | 0.05 (0.16) |
| ... layout weights (`transition`) | 0.08 (0.76) | 0.02 (0.11) |
| ... label propagation's votes | 0.05 (0.49) | 0.03 (0.09) |
| ... hub selection (serial) | 0.025 | 0.006 |
| main layout's `project()` (window) | 0.19 (0.80) | - |
| ... of it the scatter | 0.14 (0.57) | - |
| wrapper's checks, anchor PCA, conversions | 0.1 | 0.03 |

At the default 1200 epochs the kernel is 80-90 % of the wall; with fewer epochs the rest grows to 40-45 %.

**Kept** (same bits: the layouts of every run against the build before, lymph and kidney at 1, 4, 8, 16 threads and
200 and 1200 epochs; the graphs at 1, 2, 3, 16 threads; the 9 window cases against the 0.1.1 wheel; suite 33 passed):
- **The fuzzy graph's transpose by column ranges.** Each thread owns a range of columns and reads every row in order,
  keeping that range's entries: each column is filled in row order, as by one thread. Kidney at 16 threads 0.127 ->
  0.051 s (8 threads 0.057, 4 threads 0.079), lymph 0.019 -> 0.014 s; one thread 0.131 -> 0.168 s (the extra
  compare per entry; 0.1 % of that run). Every thread reads the whole table, sequentially.
- **The union's row counts in parallel** (then a serial running sum): kidney 0.060 -> 0.005 s, lymph 0.018 -> 0.001 s.
  The graph from the kNN table: kidney 0.350 -> 0.220 s, lymph 0.080 -> 0.060 s at 16 threads (job 54923071).
- **`P.order` written only in the epochs that estimate the force ratio** (every 10th epoch up to E/2: the only reader
  besides the test hook). One random write per node fewer in the other epochs: the scatter at 200 epochs 0.130 ->
  0.088 s at 16 threads, 0.196 -> 0.144 at 8, 0.569 -> 0.353 at one thread.
- **No format checks on a graph `umap()` builds itself** (from the kNN table: valid CSR by construction): the full
  `check_format`, the canonical-format scan and the weight scan, 0.023 s on kidney, 0.005 on lymph. A graph the caller
  gives is still checked.

Clean builds without timers (job 54924043, sh03-01n02; wall seconds, each build twice):

| | 0.1.2 | now | wall minus the main layout: 0.1.2 / now |
|---|---|---|---|
| kidney, 16 threads, 200 epochs | 2.67, 2.98 | 2.50, 2.77 | 0.956 / 0.796 |
| kidney, 16 threads, 1200 | 11.27, 13.44 | 12.76, 13.13 | 0.954-0.966 / 0.803-0.956 |
| lymph, 16 threads, 200 | 0.686, 0.707 | 0.655, 0.657 | 0.300-0.321 / 0.269-0.272 |
| lymph, 16 threads, 1200 | 2.617, 2.622 | 2.623, 2.624 | 0.287 / 0.296 |
| kidney, 1 thread, 200 | 28.47 | 28.28 | |

The main layout itself varied by 2 s between two runs of the same build on that node (kidney 1200: 10.32 and 12.47 s;
on sh03-01n43 the day before 10.41 and 10.39), which hides the scatter's expected 0.25 s at 1200 epochs in the wall;
the timers above measure it per part.

**Rejected:**
- **Transpose by atomic places and a per-column sort** (`g1`): kidney at 16 threads 0.126 -> 0.073 s, but lymph not
  faster (0.019) and one thread 0.131 -> 0.336 s (job 54922439).
- **Pinning the fuzzy graph's team** as `umap()` does (`g2`): no change (its bandwidth rows 0.0959 / 0.0957 s).

**Measured, not changed** (each under 0.03 s on kidney at 16 threads): hub selection (serial `nth_element` + sort,
0.020 s at kidney's top level); the votes (0.02-0.03 s per level; 15-36 iterations a level; the largest part 47 nodes
at lymph's top level, 65 at kidney's, so no part dominates: why lymph's top-level `summed` is only 3 times faster at
16 threads is not known); `transition`'s binary search for S_QP (0.061 s at kidney's top level); the zeroed
allocation of the graph's arrays (0.024 s, serial); the int32 kNN table widened to int64 by the wrapper (part of its
0.03 s of checks).

## Skylake-SP: which kernel (2026-12-06)

The open item was that n1 (the negatives counted in the vector scan) gained nothing on Skylake-SP (lymph, one
thread, 12.12 -> 12.39 s, job 54652615) while it gained on Zen 2 and Zen 4. Builds of 50f5eec: `sk0` as is, `sk0x`
with the AVX2 scan off (the scalar scan and the `omp simd` count, i.e. the code before n1; `skx/noscan/`), `sk16`
with 16-lane force blocks in the AVX-512 kernels (`-DEU_W16 -mprefer-vector-width=512`; `skx/w16/`). The kernel is
forced by `ECA_UMAP_ARCH`. Job 54925565 (sh02-08n53, Xeon Gold 5118, 8 CPUs; `skx/skxjob.sh`), kbench, 200 epochs,
best of 3, layout seconds:

| kernel | lymph, 1 thread | lymph, 8 pinned | pbmc_cross, 1 | pbmc_cross, 8 |
|---|---|---|---|---|
| skx (Skylake-tuned), n1 | 9.42 | 1.427 | 4.19 | 0.638 |
| skx without n1 | 8.57 | 1.352 | 4.51 | 0.698 |
| avx512 (generic tuning), n1 | 8.72 | **1.296** | **4.09** | **0.634** |
| avx2 (generic tuning), n1 | 8.75 | 1.337 | 4.35 | 0.636 |
| avx2 without n1 | 8.86 | 1.392 | 4.64 | 0.712 |
| sse2 | 15.38 | 2.325 | 8.15 | 1.232 |
| avx512, 16 lanes | 11.59 | 1.829 | 5.31 | 0.921 |
| skx, 16 lanes | 11.80 | 1.912 | 5.72 | 0.922 |

Whole runs (prune, initialization, layout) on lymph: avx512 9.67 s at one thread and 1.657 s at 8, skx 10.39 and
1.793 s. Checksums: skx, avx512 and avx2, with and without n1, give the same layout bit for bit on lymph,
pbmc_cross and lung_zoom (16 lanes another, as their sums run in another order).

Counters, lymph, one thread (`perf stat`; the clock is cycles / ref-cycles x 2.3 GHz; licence levels are
CORE_POWER.LVL0/1/2_TURBO_LICENSE, r0728, r1828, r2028):

| kernel | cycles | instructions | IPC | clock | cycles at licence 1 / 2 |
|---|---|---|---|---|---|
| skx | 3.03e10 | 3.69e10 | 1.22 | 2.84 GHz | 90 % / 0 |
| skx without n1 | 2.78e10 | 4.44e10 | 1.60 | 2.80 GHz | 89 % / 0 |
| avx2 | 2.81e10 | 3.77e10 | 1.34 | 2.80 GHz | 92 % / 0 |
| sse2 | 4.72e10 | 7.58e10 | 1.61 | 2.91 GHz | 42 % / 0 |
| skx, 16 lanes | 2.83e10 | 3.49e10 | 1.23 | 1.98 GHz | 4 % / 88 % |

- **The Skylake-tuned build was the slow one, not n1.** It runs the same source as the generic AVX-512 build and gives
  the same bits, but on lymph it needs 8 % more cycles than the AVX2 build with 2 % fewer instructions: GCC's
  scheduling for `-march=skylake-avx512`, not the instruction set. With generic tuning, n1 gains on Skylake-SP as
  elsewhere (avx2: lymph 8.86 -> 8.75 s at one thread, 1.392 -> 1.337 s at 8; pbmc_cross 4.64 -> 4.35 s and
  0.712 -> 0.636 s). Only in the skx build does it cost on lymph (8.57 -> 9.42 s), which is what job 54652615 saw.
  Which of the tuning's choices does it was not looked into: the generic build is the faster one anyway.
- **Kept: Skylake-SP takes the generic AVX-512 kernel; the skx kernel is gone** (one kernel fewer in every build).
  lymph: 9.42 -> 8.72 s at one thread (-7 %), 1.427 -> 1.296 s at 8 (-9 %); pbmc_cross -2 % and -1 %. Same bits.
  Suite: 33 passed, 12 skipped, both with the chosen kernel (avx512 on the Gold 5118 of the session node) and with
  `ECA_UMAP_ARCH=avx2`; `bench/isa_check.py`: only the 8 functions of the newer kernels use newer instructions.
- **Rejected: 16 lanes (512-bit vectors).** 25 to 45 % slower: the core drops to licence 2 and runs at 1.98 instead of
  2.8 GHz for about the same cycles. The Gold 5118 has one 512-bit FMA unit, so 512-bit vectors bring no more
  arithmetic per cycle to pay for the clock. This answers "might pay on Skylake-SP" (16 lanes on Zen 4, above);
  Sapphire Rapids is still not measured.
- AVX2's licence 1 costs the 256-bit kernels about 3 % of the clock against SSE2 (2.80 against 2.91 GHz).
- **The Zen-tuned kernels do pay, a little, so they stay** (same builds and script, jobs 54926815 on Rome sh03-01n44
  with 16 CPUs and 54926819 on Siena sh04-17n32 with 8, best of 3, layout seconds, same bits everywhere):

  | CPU | kernel | lymph, 1 | lymph, all pinned | pbmc_cross, 1 | pbmc_cross, all pinned |
  |---|---|---|---|---|---|
  | Rome 7502 | znver2 | **5.651** | **0.379** | **3.083** | **0.212** |
  | Rome 7502 | avx2 | 5.832 | 0.386 | 3.132 | 0.213 |
  | Siena 8224P | znver4 | 5.236 | **0.704** | 2.751 | **0.382** |
  | Siena 8224P | avx512 | **5.225** | 0.716 | **2.750** | 0.384 |
  | Siena 8224P | avx2 | 5.239 | 0.717 | 2.768 | 0.385 |

  znver2 is 2-3 % faster than the generic AVX2 build on Rome at one thread (the repeats spread 0.5 %) and 2 % on lymph
  at 16; znver4 is level with the generic builds at one thread and 1-2 % faster at 8.
- Timing pitfall: since 0.1.1, kbench's epochs argument 0 means the initialization alone; it defaulted to 0, so a job
  without it timed no epochs (cancelled before it ran). Its default is now the library's (-1).

## Wheels for glibc 2.17 (CentOS 7, manylinux2014; 2026-12-06)

A user on CentOS 7 (glibc 2.17) could not install the wheels (owner 2026-12-06). Of the released 0.1.3 wheels' needs,
only `expf@GLIBC_2.27` (the fuzzy graph's weights) is newer than glibc 2.17; the rest is libstdc++ (GLIBCXX_3.4.21,
CentOS 7 has 3.4.19). The manylinux2014 image's GCC is 10.2, which knows neither `x86-64-v3/v4` nor `znver4`: built
with it, three of the five CPU kernels would go. `tools/build-wheels.sh manylinux2014` builds in that image with a
GCC 14 built for glibc 2.17 (Sherlock's gcc/14.2.0 module: its libgomp needs glibc 2.17, it has libstdc++.a), nvcc
12.8 with that g++ as host compiler, libstdc++ and libgcc linked in. Scripts and outputs:
`runs/manylinux2014-20261206/` (umap-2014.sh, cpu_cmp.py, cmpjob.sh, cmp-*.out).

- **A crash, fixed**: the first build exported 2,317 libstdc++ symbols, GNU-unique ones among them (locale facet ids),
  which the dynamic loader merges process-wide whatever RTLD_LOCAL says. In the manylinux2014 image (numpy 2.2.6,
  scipy 1.16.3), `import eca_umap` then `from scipy.spatial import cKDTree` (which loads CentOS 7's libstdc++) died
  with `free(): invalid pointer` in `std::locale::_Impl`; scipy first was fine. `-Wl,--exclude-libs,ALL`: 0 unique
  symbols, 26 exported (PyInit and header template instances), both orders fine. On CentOS 7's own host Python it
  did not crash (the leiden session saw the same): test in the image. eca-deg and eca-leiden had the same leak
  (106 unique symbols in their GPU libraries) and took the same fix.
- **Tests on glibc 2.17** (the image; CPython 3.9 with numpy 2.0.2 / scipy 1.13.1, 3.12 and 3.13 with numpy 2.2.6
  / scipy 1.16.3): 33 passed, 11 skipped (GPU), 1 failed: `test_fuzzy_graph_matches_umap_learn`, 10 of 9,478
  weights 1 ulp off (max relative 1.1e-7). glibc 2.17's `expf` differs from 2.27's; the same wheel on glibc 2.41
  matches the stored weights exactly and passes the whole suite (33 passed, 12 skipped). Built from source on
  CentOS 7 it would differ the same way.
- **Against the released manylinux_2_28 wheel**, same node, alternating, umap() end to end, 200 epochs, 4 threads:
  every CPU layout the same bits (lymph, pbmc_cross, lung_zoom, pansci_kidney), every GPU layout too (A30 MIG slice;
  3 datasets x 200 / 1200 epochs x default / 700 hard negatives, the same times). Time: EPYC 8224P (znver4 kernel),
  4 rounds, median ratio 0.996-1.004 (kidney 7.53 vs 7.57 s); EPYC 7543P (znver2 kernel), 2 rounds, +0.4 to +0.8 %
  (kidney 6.36-6.43 vs 6.40-6.47 s). The release uses Red Hat's GCC 14.2.1, this GCC 14.2.0: the epoch kernels'
  code differs a little (znver2 602 vs 632 instructions, znver4 597 vs 598), the results do not.
- pip ranks manylinux_2_28 above manylinux2014 wherever glibc is 2.28 or newer, so those systems keep the general
  wheels. numpy 2.3 and later have no wheel for glibc 2.17: there `pip install --prefer-binary eca-umap` (or numpy <
  2.3 first) avoids building numpy from source.

## 0.1.2 against the gpu branch, as eca-rsi calls it (2026-12-06)

Owner: are the local changes (50f5eec, 319c13e) faster than 0.1.2? `prof013/cmp_one.py`: the kNN table without
the self column, int64 / float64 as `eca_neighbors.knn` returns it, `fuzzy_graph(fix_self_nn=True)`, then
`umap(rep, graph=csr_matrix(G), min_dist=0.5, seed=0)` with the default epochs (1200), as eca-rsi dev's
`cellgraph.graph` (7faaf7c) does; one process per run after an untimed warm-up, 0.1.2 (`snap/v012`, its wheel) and
243f64c (`snap/h243`) interleaved, best of 3, pinned. Jobs 54933824 (Rome sh03-01n39, 16 CPUs) and 54933835
(Skylake-SP sh02-07n02, 8 CPUs); `prof013/cmpjob.sh`, `cmpsumm.py`. Graph + umap seconds:

| CPU | data | threads | 0.1.2 | 243f64c | change | graph alone |
|---|---|---|---|---|---|---|
| Rome 7502 | pbmc_cross | 4 / 16 | 4.998 / 1.510 | 5.007 / 1.509 | +0.2 / −0.1 % | 0.080 → 0.074 / 0.044 → 0.040 |
| Rome 7502 | lymph | 4 / 16 | 9.293 / 2.682 | 9.306 / 2.689 | +0.1 / +0.3 % | 0.148 → 0.131 / 0.081 → 0.077 |
| Rome 7502 | pansci_kidney | 4 / 16 | 37.17 / 11.98 | 37.06 / 11.73 | −0.3 / −2.1 % | 0.587 → 0.507 / 0.352 → 0.223 |
| Skylake-SP 5118 | pbmc_cross | 4 / 8 | 7.642 / 4.143 | 7.177 / 4.104 | −6.1 / −0.9 % | 0.123 → 0.103 / 0.095 → 0.078 |
| Skylake-SP 5118 | lymph | 4 / 8 | 15.78 / 8.573 | 14.33 / 7.940 | −9.2 / −7.4 % | 0.242 → 0.185 / 0.189 → 0.121 |
| Skylake-SP 5118 | pansci_kidney | 4 / 8 | 69.14 / 37.42 | 58.41 / 31.46 | −15.5 / −15.9 % | 1.275 → 0.758 / 1.041 → 0.496 |

Layouts identical bit for bit to 0.1.2's in all 12 cases (Skylake: 0.1.2 ran skx, 243f64c avx512). On Rome at the
default epochs the gain is the graph only, inside the noise except kidney at 16 threads (−2 %); on Skylake-SP the
generic AVX-512 kernel gives 6 to 16 % (kidney's epochs 36.4 → 31.0 s at 8 threads), pbmc_cross at 8 threads −1 %.

## 0.1.4: 1e7 to 1e8 cells on the GPU, steps 1-3 (2026-12-06)

Owner 2026-12-06: tens of millions to a hundred million cells, several GPUs of one machine in the next version
(plan: steps 1-6). 0.1.3 held at most ~7.67e7 cells at k 15 (entry counts in int), wrapped a prefix sum at 2^32
entries (graph.cu wrote out of bounds), and needed ~136 GB of device memory at 1e8. Every step must keep 0.1.3's
layouts bit for bit; the oracle (`runs/eca-umap-20261203/big/oracle.py`) hashes lung_zoom, pbmc_cross, lymph,
pansci_kidney and kidney_x4 x 200/1200 epochs x default/700 hard negatives, plus one run with chunks of 1e6 entries
forced (`ECA_UMAP_CUDA_CHUNK`), on an A30 MIG 1g.6gb slice of the dev partition (job 54948742 and the next).

- **Step 1, 64 bits** (5e38c72): prefix sums over entry counts in 64 bits (`InclusiveScanInit` with an i64 initial
  value; `InclusiveSum` accumulates in the input type), the `(int)` casts gone from the CUB calls that take 64-bit
  counts, verbose prints each stage's device memory high-water (`cudaMemPoolAttrUsedMemHigh`).
- **Step 2, memory** (5e38c72): the symmetric union as a transpose (A's entries sorted stably by column with 32-bit
  keys, each row merged with its column: no sort of 2m 64-bit keys, no int-only `Flagged`); the kNN table uploaded
  in blocks of 2^20 rows; `DoubleBuffer` radix sorts; the between-part sums of coarsening in chunks of whole parts
  (the per-part order of entries is the old one, so the sums are too), the level's weights freed once summed; the
  pool trims and retries once when an allocation fails. The graph got faster on the way (kidney_x4 0.139 -> 0.089 s).
- **Step 3, coarsening's serial parts**: the leftover walks run a warp per walk, many walks at a time (stacks
  sized from the maximum degree, `ECA_UMAP_CUDA_WALKS` bounds the batch), each walk's result the CPU's; the maximum
  degree computed on the device instead of copying the row pointers back.

| set, E 200 | 0.1.3 total | steps 1-2 | steps 1-3 | level 1 coarsening 0.1.3 / 1-3 | peak (steps 1-3) |
|---|---|---|---|---|---|
| pansci_kidney (438,842) | 0.853 s | 0.860 s | 0.859 s | | 0.63 GB |
| kidney_x4 (1,755,368, 38.7M edges) | 5.015 s | 5.052 s | 4.873 s | 0.315 / 0.149 s | 2.05 GB |

All 25 hashes the same as 0.1.3 after steps 1-2 and after step 3, chunked run included; tests 46 passed, 1 skipped
(the two new ones: chunks of 7 entries and one walk at a time against the CPU's coarsening on 300 components with
random parts, two levels; a layout with chunks of 1000 and two walks per batch the same). One chunked pbmc_cross run
of steps 1-2 spent 2.46 s of wall time in the initialization with 0.22 s of CPU time (0.04 s normally; not seen
in the same run of step 3): a stall of the shared slice, not counted.

- **Step 4, several GPUs of one machine**: `umap(..., device="cuda", devices=k | [ids])`. The layout's rows are split
  by entry count; every GPU holds all coordinates and its own rows' entries, Adam moments and sampling state, repeats
  the window sort and the force-ratio sample (same input, same result), moves its own rows, then sends its slice of
  the new coordinates to the others (`cudaMemcpyPeerAsync`, an event per GPU; the next epoch waits on the others'
  events). No sum crosses GPUs, so the result is one GPU's. Peers enabled pairwise, the pools' access granted
  (`cudaMemPoolSetAccess`); buffers free on the device that holds them; the caller's current device restored. Only
  layouts of 2^20 nodes or more are split (`ECA_UMAP_CUDA_MULTI_MIN`, 0 in the tests). Ctrl-C reaches the GPU path
  (checked every 50 epochs).

Job 54953332 (asked for 4 RTX 2080 Ti, got 2 nodes of 2: sbatch needs `-N 1`) on the node's 2: the 20 oracle runs on
1 GPU, on 2 with every layout split and on 2 with the default split all 0.1.3's hashes; tests 53 passed, 1 skipped
(new: 1025 / 3000 / 20000 nodes x uniform / window negatives, None = [0] = 2 = [1, 0], the graph path, bad
`devices` raise). Two 2080 Ti are slower than one (kidney_x4, E 1200, 200000 hard negatives: 11.4 -> 15.8 s): GeForce
cards have no peer access, so every epoch's exchange goes through host memory. Speed is measured on V100 (NVLink),
L40S and H100.

Job 54954795, 4 x L40S (sh04-01n12, every pair `SYS`: PCIe across the CPUs' interconnect), the same build: the 20
oracle hashes 0.1.3's on 1 GPU, on 4 with every layout split and on 2 (60 of 60); tests 53 passed, 1 skipped. The
lifted kidney m23 (`bench/lift.py`: 10,093,366 nodes, 237.6M entries after pruning, 1200 epochs):

| GPUs | total | epochs | sha256 |
|---|---|---|---|
| 1 | 40.56 s | 38.16 s | 558fee49... |
| 2 | 48.76 s | 46.36 s | the same |
| 4 | 65.30 s | 62.75 s | the same |

More GPUs were slower: each GPU waited on the others' "rows sent" events of the *current* epoch, which the GPUs
before it in the host's loop had already recorded, so GPU d started an epoch only after GPUs 0 .. d-1 had finished it
and sent their rows: the GPUs ran one after another, plus the copies. Fixed (s4): two events per GPU by epoch parity,
each GPU waits on the others' events of the last epoch (their rows have arrived, and their last epoch no longer reads
the buffer its own rows go to). Same data dependencies, so the same bits.

Device memory high-water by stage on m23 (1 GPU, the pool's `UsedMemHigh`, reset after each stage): graph 3.88 GB,
pruning 4.06, coarsening level 1 9.41, level 2 11.59 (the peak), level 3 6.97, levels 4-7 4.3-4.7, layout 4.60. The
coarse levels shrink slowly in entries (level 1: 2,523,341 parts, 217.6M entries; level 2: 630,835, 49.9M), and the
summed weights' chunks take up to 4 GB whatever n is. At level 2's coarsening the device holds the pruned graph
(1.98 GB, not read until level 1's expansion), level 1's transition graph (1.76 GB) and summed weights (2.63 GB, in
double), the chunk buffers and level 2's sums: about 8 GB that grow with n, so ~80 GB at 1e8, an 80 GB card's
whole memory. Step 5 starts from these numbers and the H100 job's at 1e8.

- **Step 5, a level's graph on the host** (s6): when a level's graph takes more than an eighth of the device, it goes
  to the host as soon as its coarsening stops reading it (at the top after the summed weights, which read its
  weights; below the top before them, since they read the level above's sums) and comes back for its expansion; the
  parts' graph is freed after their layout. Estimated from m23 x 10 at 1e8: level 1's merge of the sums' chunks
  ~72 -> ~53 GB, level 2's coarsening ~80 -> ~60 GB (measured at 1e8 by the H100 job). `ECA_UMAP_CUDA_PARK=1 / 0`
  forces every level / none. On the dev A30 slice (MIG 1g.6gb, jobs 55020754 and 55020938) the oracle's 25 runs
  (chunked included) and the 20 with every level parked are 0.1.3's hashes; tests 47 passed, 7 skipped (one GPU);
  kidney_x4 parked: level 2's coarsening 1.40 -> 0.95 GB, level 3 0.92 -> 0.42 GB, level 1 the same 2.05 GB (its
  peak is the chunk phase, the graph still read), 1200 epochs 25.42 -> 25.66 s.
- **48 GB cards and 1e8: not done.** The final layout alone holds the graph and its per-entry state: 4.60 GB on m23,
  ~46 GB at 1e8, an L40S's whole memory; fitting it would mean a layout whose first GPU holds only its rows'
  entries, and the coarsening's sums streamed to the host. 48 GB cards take about 6-7e7 nodes; V100 32 GB about
  4e7.

- **Still one GPU after another (s7, job 55022258, the same 4 x L40S node).** s4 (the event fix) left the times as
  they were (m23: 40.58 / 48.75 / 62.05 s on 1 / 2 / 4 GPUs). s7 added the epoch phases timed by events on each GPU
  (`ECA_UMAP_CUDA_PHASES=1`, every tenth epoch) and an exchange through pinned host memory for GPUs without peer
  access (`ECA_UMAP_CUDA_STAGE`): each GPU copies its new rows to the host, the others copy them from there next
  epoch. The node has peer access after all (`SYS` in `nvidia-smi topo` is the path, not its absence), so the
  default was the peer copies and both runs measured them. Oracle 60 of 60 hashes 0.1.3's, tests 53 passed, 1 skipped
  (both exchanges). m23, the top level's 1200 epochs, ms per epoch:

  | GPUs | window sort | move | send | epoch, measured | wall |
  |---|---|---|---|---|---|
  | 1 | 2.96 | 28.83 | - | 31.80 | 40.53 s |
  | 2 | 3.0 | 14.5 | 1.8 | 38.65 | 48.73 s |
  | 4 | 3.0 | 7.3 | 2.7 | 49.56 | 62.04 s |

  The moves split as they should and the sends run at ~22 GB/s (20 MB a GPU), but an epoch took the sum of every
  GPU's phases (2 x 19.3, about 4 x 13.0): the GPUs still ran in turn. The CUDA programming guide (3.4.2.1): a copy
  between two devices in the legacy NULL stream does not start until all commands issued to either device before it
  have completed, and runs to completion before any later command on either device starts. So GPU 0's copy to GPU 1
  waited for GPU 1's epoch and held up GPU 1's next one, and back. Fix (s8): with several GPUs each runs its epochs
  on a stream of its own created non-blocking (the set-up on stream 0 synchronized first), the last copies waited on
  that stream; the order of work on each GPU and the events between them are the same, so the bits are too.
- **s8 on 4 x H100 SXM5** (job 54954798, sh04-01n01, NVLink between every pair): the 20 oracle hashes 0.1.3's on 1
  GPU, on 4 with every layout split and on 2 (60 of 60); tests 53 passed, 1 skipped. Top level, 1200 epochs, ms per
  epoch (window sort, move, send; the epoch as measured), wall s from the kNN table:

  | input | GPUs | sort | move | send | epoch | initialization | layout | wall |
  |---|---|---|---|---|---|---|---|---|
  | m23 (10.1M nodes, 237.6M edges) | 1 | 1.38 | 8.84 | - | 10.23 | | | 14.32 |
  | | 2 | 1.39 | 4.43 | 0.11 | 5.95 | | | 9.11 |
  | | 4 | 1.39 | 2.22 | 0.17-0.31 | 3.94 | | | 6.82 |
  | m228 (100,055,976 nodes, 2.36e9 edges) | 1 | 14.57 | 106.81 | - | 121.46 | 61.6 s | 145.8 s | 210.93 |
  | | 2 | 14.6 | 53.4 | 1.1-1.2 | 69.31 | 58.7 s | 83.4 s | 146.73 |
  | | 4 | 14.6 | 26.7 | 1.6-3.1 | 44.53 | 63.6 s | 53.8 s | 122.07 |

  Every GPU count gives the same layout (m23 558fee49..., m228 f1efc627...). The epochs now take the sum of one GPU's
  phases: the GPUs run side by side. 1e8 on one 80 GB card: device peak 57.4 GB (level 2's coarsening; graph 38.5,
  pruning 40.2, level 1 55.8, the final layout 45.5), the step 5 estimate was ~60. Every level from 1 to 4 parked
  its graph (more than 10 GB each), and bringing them back took 9.2 s of the 61.6 s initialization (pageable host
  memory, 5-9 GB/s); the coarsening itself 43.3 s, of it 8.5 s at level 5, where 97,710 parts still have 979M
  edges: the lift's copies are wired at random, so its coarse levels keep most of their edges (level 3: 1.56M parts,
  1.43e9 edges). A real atlas shrinks faster; Tahoe-100M's own kNN table is the next run.

  The plan's two measured choices: **sending while computing, not done** (the sends are 3-7 % of an epoch on NVLink,
  under the 15 % mark); **the window sort split across GPUs**: each GPU's repeated sort is 33-35 % of a 4-GPU epoch
  on the H100s (over the 25 % mark), but **not done** either: what a split could save is much less than the sort.
  Every GPU needs the whole sorted array (a row's negatives come from a window around its rank anywhere in it), and
  its rows' ranks. The cheapest split found: each GPU computes all keys and a histogram per GPU's rows (whole passes,
  kept), builds the sorted positions of its share of the buckets and copies that range to the others (8 bytes a node,
  600 MB out and in per GPU per epoch at 1e8 x 4, ~2 ms on NVLink), and ranks its own rows from the histograms and a
  sort of its rows. About 8-10 ms of passes and copies against 14.6: ~5 s of the 122 s at 1e8 x 4 (4-5 %), a sort
  with two orders to keep equal to the single GPU's, and slower than now over PCIe (the L40S node's 22 GB/s moves the
  same bytes in ~27 ms). The initialization is the larger share at 4 GPUs (52 % of the m228 wall, on one GPU).
- **s8 on 4 x L40S** (job 55034015, 2026-12-08, sh04-01n12, PCIe, the GPUs on two sockets: `SYS` between every
  pair): the 20 oracle hashes 0.1.3's on 1, 2 and 4 GPUs (60 of 60); tests 53 passed, 1 skipped; m23 the same layout
  on every count and both exchanges (558fee49...). Top level, 1200 epochs, ms per epoch (slowest GPU), wall s:

  | exchange | GPUs | pull | sort | move | send | epoch | layout | wall |
  |---|---|---|---|---|---|---|---|---|
  | - | 1 | - | 2.96 | 28.83 | - | 31.80 | 38.15 s | 40.55 |
  | peer (default) | 2 | - | 3.0 | 14.5 | 2.0 | 19.50 | 23.45 s | 25.69 |
  | | 4 | - | 2.9-3.0 | 7.3 | 3.1-5.8 | 16.13 | 19.44 s | 21.64 |
  | through the host (`ECA_UMAP_CUDA_STAGE=1`) | 2 | 1.6 | 3.0 | 14.5 | 1.5 | 20.70 | | 27.47 |
  | | 4 | 2.4 | 3.0 | 7.3 | 1.2-1.8 | 14.54 | 17.59 s | 20.00 |

  s7 on the same node took 40.53 / 48.73 / 62.04 s: the GPUs now run side by side over PCIe too (1.87x on 4, the
  layout's epochs 1.96x). On 4 GPUs the peer copies of GPUs 2 and 3 (5.8 ms, across the sockets) set the epoch; going
  through pinned host memory is 1.6 ms an epoch faster there (20.00 against 21.64 s, 8 %) and 1.2 ms slower on 2.
  The default stays the peer copies: one node type, 8 % at 4 GPUs; a rule (through the host from 4 GPUs without
  NVLink) would need the V100 (NVLink) and other PCIe nodes measured first.
- **Quality at 1e7** (plan: the lift against kidney itself; `big/q1e7.py`, dev A30 slice, job 55033204): kidney's
  layout by s7 (4.1 s) and m23's by s4 on the L40S (s7's the same hash), metrics on 100,000 sampled nodes
  each. purity 0.902 / 0.897 (kidney / m23), centroid rho 0.380 / 0.492, knn 0.0224 / 0.0010 (m23: exact node; the
  copies are alike, so no layout can tell them apart), knn with each node taken as its original cell 0.0224 / 0.0160
  (a node's 14 nearest in 2D include copies of itself and of its neighbours' copies, which this misses), span
  15.1 / 7.4 (23 times the nodes in about a quarter of the area at the same forces), far 0 / 0. The clusters are as
  pure; nothing is lost at 1e7 beyond what the copies make unmeasurable.
- **Tahoe-100M, its own kNN table, one H100** (job 55205911, 2026-12-08, s8; owner: one card is enough, the GPU
  counts were measured on the lift; the 4 x H100 and 4 x V100 jobs were cancelled, Volta is not measured for 0.1.4).
  The table: eca-neighbors 0.0.3's approximate search on 24 EPYC 8224P cores (recall 0.95, k 15; 0.0.4 on a GPU
  gives the same table) of the 95,624,334 cells x 50 PCs (`big/tahoe_knn.py`, job 55048204). 2.42e9 graph entries; 178 s from the kNN table (wall 180.5 s): graph and
  pruning 2.8 s, initialization 29.8 s, the layout's 1200 epochs 144.5 s. Device peak 52.4 GB (level 1's
  coarsening; graph 38.1, pruning 41.1, level 2 42.2, the layout 46.2). Against the lift m228 on one H100 (211 s,
  initialization 61.6 s): the real atlas's levels shrink as expected, level 3 has 5.98M parts with 552M edges (the
  lift: 1.56M parts with 1.43e9), so the initialization takes half as long; the epochs the same. Layout sha
  3289f2c9...; all coordinates finite, none far (`far` 0), span 5.4. Quality without labels (`big/qtahoe.py`,
  `qtahoe2.py`, 100,000 sampled cells): a cell's kNN-table neighbours lie at a median 0.039 from it in 2D, random
  cells at 2.81 (73x); 0.08 % of them among its 14 nearest in 2D, 0.5 % among 100, 3.7 % among 1000 (among
  95.6M cells; kidney's 14-in-14 is 2.2 % at 439k). The log-density picture (`big/q/tahoe.png`) shows about 50
  separate lobes, as many as Tahoe's cell lines.

## 0.1.5: a C interface (2026-12-08)

eca-olap (the G front, session `eca-olap-fc`) calls eca-umap from Rust through a C interface: `libeca_umap.so` and
`eca_umap/eca_umap.h` in the wheel, `eca_umap_fuzzy_graph` and `eca_umap_layout` (contract in the board's
`fronts/G.txt`). The layout needs a, b (umap-learn: scipy's `curve_fit`) and the anchor (16,384 rows drawn by numpy,
their PCA by numpy's `eigh`), which 0.1.4 computed in Python. Owner 2026-12-08 (G-1, choice 甲): move both into C++
and have the package call the same code, so the C interface gives the package's bits; the layouts then differ from
0.1.4's.

- **What changed in the layout, measured.** With 0.1.5's a, b, anchor and sample handed to 0.1.4's `_core.layout`,
  0.1.4 gives 0.1.5's layout bit for bit (`runs/eca-umap-capi-20261208/samecore.py`, lung_zoom, pbmc_cross, lymph,
  4 threads): nothing else moved. a, b at min_dist 0.5: (0.583029805, 1.334167383) against scipy's (0.583030020,
  1.334166993), about 4e-7 apart (`curve_fit` stops at its tolerance; the Levenberg-Marquardt here runs until a step
  no longer changes a or b, with the exact Jacobian). Six (spread, min_dist) pairs within 1e-5 of scipy
  (`tests/test_capi.py`). The anchor: up to 16,384 rows it is 0.1.4's bit for bit (pbmc3k, float32 data: the
  projection's last-bit differences vanish in the cast to float32); above, the rows are drawn by Floyd's algorithm
  on splitmix64 instead of numpy's generator, so they are other rows.
- **The eigenvectors.** First cyclic Jacobi (rejected): 16,384 rows, one thread, d = 50 0.06 s, d = 100 0.28 s,
  d = 300 5.7 s, d = 1000 328 s (numpy's `eigh` with BLAS: under a second); the rotations walk A by columns.
  Kept: Householder reduction to tridiagonal form, the two largest eigenvalues by bisection on Sturm counts, their
  vectors by inverse iteration (Gaussian elimination with partial pivoting, 4 steps, the second kept orthogonal to
  the first), back through the reflectors; the covariance from the data by columns with four running sums. One /
  four threads: d = 50 0.014 / 0.014 s, d = 300 0.29 / 0.15 s, d = 1000 4.1 / 1.5 s. Within 1.1e-6 of numpy's
  `eigh` on the anchor's [0, 10] scale at d = 2, 3, 30, 300. Every value is computed by one thread in a fixed
  order, compiled for the baseline without FMA contraction: the same bits for any number of threads.
- **One bug on the way**: the second vector was first orthogonalised against the first after the first had been
  taken back to A's basis (wrong vectors at d >= 3, up to 9 on the [0, 10] scale); now both stay in T's basis
  until the end. The test compares with numpy's `eigh`.
- **Python's own steps.** float64 data whose sampled rows lie beyond float32's range are first scaled by a power
  of 2 (as the C++ scales the centred rows; neither changes the PCA's result), then cast to float32: the C interface
  takes float32.
- **The C interface against the package** (`tests/test_capi.py`, through ctypes): graphs from int32 tables, with
  and without `fix_self_nn`, a missing neighbour, at 1, 3, 4 threads, equal to `fuzzy_graph` of the int64 table;
  layouts of 3,000 rows (all rows anchor) and 20,000 rows (sampled anchor, 5 epochs) at 1 and 3 threads equal to
  `umap()` at 2; the cap protocol (`-(needed)` below it, the count at it); argument errors.
- **The five epoch kernels** (job 55222767, EPYC 8224P, each forced by `ECA_UMAP_ARCH`, `kern.py`): avx2, znver2,
  avx512 and znver4 give the same layouts bit for bit (lymph 306d65c9..., pbmc_cross f295bfef..., lung_zoom
  79b111f3..., at 1 and 4 threads); sse2, which has no FMA, gives others (6af2ca30..., 94b58e8a..., d32419d7...)
  and takes 1.8 times as long. sse2 is chosen only on CPUs without AVX2. The suite passes with each kernel.
- **Quality against 0.1.4** (job 55222771, 4 CPUs, `qcmp.py`, `bench/quality.py`'s metrics, min_dist 0.5,
  seeds 0 to 9 each, the five data sets of the comparison with umap-learn): 24 of the 25 means of 0.1.5 (knn,
  purity, rho, span, edge) fall inside 0.1.4's range over its 10 seeds; no cell far out in either (`far` 0). The
  exception is pbmc_cross's rho, higher: 0.464 [0.388, 0.540] against 0.381 [0.342, 0.448] (Mann-Whitney p < 0.01).
  The anchor's rows are a different random draw, and rho (the order of cluster-centre distances) is the noisiest
  measure. The rest, Mann-Whitney p >= 0.05; lymph: knn 0.0480 [0.0473, 0.0484] against 0.0484 [0.0480, 0.0490]
  (p 0.05), rho 0.402 against 0.367.
- **Build.** `setup.py` links `libeca_umap.so` from the extension's own objects (graph, init, layout, api,
  dispatch, prep, the five kernels, the CUDA object or its stub) plus `src/capi.cpp`; `-fvisibility=hidden` leaves
  only the five `eca_umap_*` functions exported.
- **Release check** (wheels of ef9c510, `wheels/build-015.sh` job 55224389; `rel015/job.sh` job 55230572 on an
  RTX 2080 Ti). Suite on every wheel: 42 passed without a GPU, 56 with one (the CUDA tests); the manylinux2014 wheel
  fails only `test_fuzzy_graph_matches_umap_learn` (glibc 2.17's `expf`, 1 ulp, as since 0.1.2). On the GPU too,
  0.1.4's core given 0.1.5's anchor and a, b gives 0.1.5's layouts bit for bit, from a graph and from a kNN table
  (lung_zoom, pbmc_cross, lymph). `libeca_umap.so` of the general wheels loads where glibc is 2.28 or newer (in the
  compute image: ABI 1, version 0.1.5, init ok); the manylinux2014 one, with libstdc++ linked in, also on CentOS 7.

## Open

- **Epochs by convergence per run: not done** (owner 2026-12-06). There is no criterion a run can check as it goes
  (the sweep's is offline: knn against 2000 epochs and the seeds' spread), and the nominal loss is no help: it is
  never computed (the repulsion sums over all non-edges), negative sampling does not minimise it (Damrich and
  Hamprecht, NeurIPS 2021), and it keeps falling as groups drift apart. Building one (knn of a sample every few
  epochs, a schedule that does not depend on E) would at best bring the epochs of the 14 sets above 10,000 cells to
  68 % of 1200, weighted by cells; in eca-rsi the layout is 126.6 s of a 527.9 s cross-sample compute at 411,827 cells
  on 1 CPU (`runs/speed-20261205/out/g-big/big-1.folded`) and about 5 % of it on 8, so 5 to 8 % of a task at most,
  for a new schedule, changed layouts and the sweep again. `n_epochs` stays a parameter of `umap()` for a caller
  who wants fewer (800: knn converged on 16 of 19 sets, at most 3.1 % short of 2000 on the largest).

- **STLI.** Mostly gone with n1 (4.7e7 left on lymph at one thread). The rest is probably the last blocks of the
  force loop, loaded 8 at a time right after the scalar copies and the padding wrote them. p2 suggests that moving
  them away is worth about 1.4e7 STLI and costs more than it saves.
- **The initialization at many threads.** Measured part by part ("Outside the epochs"): no one part dominates; lymph's
  top-level `summed` (3 times faster at 16 threads, no large part) is not understood.
- **One slow initialization.** In job 54886430 (Rome sh03-01n43, 36 runs) one call of the change on lymph at 8
  pinned threads spent 9.15 s in the initialization (cpu 7.8 s) against 0.21 s in its other runs, all of it outside
  the coarse levels' layouts (0.22 s), i.e. in coarsening, propagation or expansion, which the change does not touch.
  Not reproduced: job 54886997 (`prof012/stalljob.sh`, sh03-01n44) ran the initialization alone 576 times (0.1.1 and
  the change, 8 and 16 pinned threads, lymph and kidney, fresh processes): slowest call 1.33 x its median. The cpu
  time near the wall time fits one busy thread (or kernel time, e.g. page compaction: THP defrag is `always` on
  these nodes) rather than waiting; the next such run should record user and system time apart.
- **Unpinned teams** with one thread per CPU (`pin_threads=False`): initialization 2 to 36 times slower, from
  spinning threads (see "Threads and NUMA nodes"). Left as it is.
