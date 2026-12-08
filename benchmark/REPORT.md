# Performance of the VI/Bellman algorithms — Phase 0 report

Spec: `harness/specs/perf-vi-bellman/` (Phase 0, sub-phases `0a`–`0h`). Base ref: **`20fc03b`** (`main` = `origin/main`).
The measurements were taken in a checkout of `91bc0c8`, whose `src/` and `ext/` trees are identical to those of
`20fc03b` (`git rev-parse HEAD:src` = `290f675a…`, `HEAD:ext` = `5a4cf216…`; every result file records both
hashes, the `base_ref` and `src_ext_equal_to_base_ref = true`). `src/` and `ext/` were not modified.

How to run and read the suite: [`README.md`](README.md). Raw data: `results/*.json`. Profiles: `profiles/*.md`.

## 1. Environment

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 7 255H, 16 logical CPUs, no SMT: CPUs 0–5 P-cores (max 5.1 GHz), 6–13 E-cores (4.4 GHz), 14–15 low-power E-cores (2.5 GHz); 24 MiB L3, one NUMA node |
| Memory | 15 GiB (≈ 4–5 GiB free during the runs; a desktop session with Firefox/VS Code was active) |
| OS / governor | Linux 7.1.8 (Fedora 44); `intel_pstate`, governor `powersave`, EPP `balance_performance`, ACPI platform profile `balanced`, turbo on. No root access, so the governor could not be set to `performance` |
| Power | AC online, battery reported `Not charging` throughout |
| Julia | 1.13.1 (`-O2`, bounds checks default); 1 interactive thread is started by Julia ≥ 1.12 for `--threads=N>1` — the main thread lives in that pool and runs the serial parts |
| Pinning | ThreadPinning.jl: default-pool thread *i* → CPU *i−1*, interactive/main thread → CPU 0 (recorded per run as `thread_to_cpu` with core types). t ≤ 6: P-cores only; t = 8: 6 P + 2 E; t = 14: all P + E; t = 16: + 2 LP-E |
| BLAS | OpenBLAS (recorded per run); `dot` on dense columns is a BLAS level-1 call, below OpenBLAS' threading threshold |
| GPU | NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU. `harness/tools/harness/gpu_check.py probe` → `GPU_PROBE=FUNCTIONAL device=NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU` (exit 0). `nvidia-smi` still fails with "Failed to initialize NVML: Driver/library version mismatch (NVML library version: 615.71)", so CUDA.jl works but NVML (clock/power queries) does not. CUDA runtime/driver versions and the `CUDA.versioninfo()` digest are in `results/baseline-20fc03b-cuda*.json` |

### 1.1 The clock is not stable on this host (main noise source)

The first full baseline pass (without a clock guard) showed **bimodal** run-to-run differences: 69 of 131 entries at
1 thread differed by more than 5% between two runs, almost all by a factor ≈ 2.1 (e.g. `imdp-sparse-n10000-nnz10-a1/bellman`
2.89 ms vs 6.21 ms) while the memory-latency-bound dense cases did not move (0.1%). `scaling_cur_freq` showed CPU 0 pinned at
2.3 GHz under full single-thread load for hours, with no thermal reason (package 45 °C, PL1 62 W). The P-cores switch, for
minutes to hours at a time, between ≈ 5.1 GHz and a firmware cap of ≈ 2.3 GHz (likely power-adapter related; "Not charging").
A dependent integer chain (`lib/clock.jl`) measures it directly: ≈ 197 µs at 5.1 GHz, ≈ 436 µs at the 2.3 GHz cap, and
≈ 557 µs (≈ 1.8 GHz) when most cores are busy (t ≥ 12).

Consequences and mitigation:

* The first pass was discarded (summary kept here: t=1 spread median 7.5%, 90th percentile 106%, 69/131 > 5%).
* Every entry is now bracketed by clock probes; entries whose pre-trial probe deviates by > 5% from the run's reference are
  re-measured after a pause (up to 3×) and otherwise flagged `clock_state = "deviating"`. `compare.jl` refuses to call a
  difference a speedup/regression when the clock probes of the two sides differ (`CLOCK (not evidence)`).
* **The baseline was measured almost entirely in the capped state** (probe ≈ 436 µs at t ≤ 8, ≈ 557 µs at t = 16, see
  `clock_probe_before_ns`). Absolute numbers are therefore ≈ 2× slower than the CPU can do uncapped for compute-bound cases.
  The relative comparisons that matter for Phases 1–4 (interleaved A/B in the same clock state) are not affected, but
  **the operator should fix the power situation** (adapter, `performance` platform profile) before Phase 1, or
  candidates and baseline must be re-measured interleaved in the same state.
* At t = 16 almost every entry is flagged "deviating" because the reference probe is taken before the worker threads
  load the package (436 → 557 µs). These t = 16 results are internally consistent (both runs at 557 µs) but must not be
  compared with lower thread counts at face value.

## 2. Suite

Case matrix (stable names, seeded `StableRNG`), timed entries, timing protocol, output format and correctness check:
see `README.md`. `run.jl --list` prints all 53 registered cases: `full` 40 cases (131 CPU entries per run), `quick` 16 cases
(smoke test at 1 and 4 threads), 156 CUDA entries (Float64 + Float32), 4 strong-scaling and 13
size-scaling cases. Deviations from the spec's matrix (memory, run time, missing CUDA implementations) are listed in
`README.md` → "Case sizing and deviations".

Reference values (local only, gitignored): `reference/cpu-Float64/` holds 106 outcomes (93 of the 131 `full` CPU entries
plus 13 size-scaling entries; the other 38 `full` entries are `workspace` timings without an outcome, `not-applicable`),
written from the base ref sources (`src`/`ext` equal to `20fc03b`) with `run.jl --suite full,sizes --write-reference
--reference-only` (record: `results/reference-run-20fc03b-cpu-t1.json`). `--write-reference` refuses to run (exit 3) when
`src/` or `ext/` differ from the base ref, committed or uncommitted. Check of the stored reference on 2026-10-07 (`run.jl
--suite full --reference-only`, 1 thread): 131 entries, 93 pass with ‖ΔV‖∞ = 0 and identical iteration counts and
strategies, 38 not-applicable, 0 invalid. `--suite quick` at 1 thread (`results/quick-0b-cpu-t1.json`): 54 entries, all
`valid = true` (39 pass, 15 not-applicable). A reference value perturbed by 1e-9 was reported `fail` / `valid = false`
(‖ΔV‖∞ = 1.0e-9 > 1e-12; demonstration only, reference restored). `reference/cuda-Float64/`, `reference/cuda-Float32/`
(156 entries) belong to § 6.3. Size: `reference/cpu-Float64/` ≈ 16 MB, `reference/` ≈ 31 MB (vectors of length > 2¹⁷ are stored as a stride subsample;
only the n = 10⁶ size case).

## 3. Baseline files

> **Note (0r):** the timings in this section were recorded under platform profile `balanced` / EPP `balance_performance` at `20fc03b`; they are superseded by § 11 (re-baseline under the Performance profile at `bcbf0df`).

| File | Content |
|---|---|
| `results/baseline-20fc03b-cpu-t{1,4,8,16}.json` | full suite, CPU, Float64 |
| `results/baseline-20fc03b-cpu-t{1,4,8,16}-rerun1.json` | separate-process re-run (noise bound) |
| `benchmark/baseline.sh rounds` | the driver that produced the eight CPU files above (one Julia process per file, rounds interleaved over t = 1, 4, 8, 16) |
| `results/noisefix/*.json` | re-measurement of the noisy entries with the raised budgets (two rounds `a`, `b`) |
| `results/baseline-20fc03b-cuda.json`, `-cuda-rerun{1,2}.json` | CUDA, Float64 and Float32 |
| `results/baseline-20fc03b-cuda-run0-unchecked.json` | first CUDA run (2026-10-06 09:50–11:36 UTC), made before the CUDA reference existed: 180 entries of an older registry that still had the sparse-marginal fIMDP cases (B-3), 103 invalid ("no-reference"), contains the B-3 hang. **Excluded** from every number in this report |
| `results/baseline-20fc03b-cuda-check-c0d6114.json` | 0g re-check of 6 CUDA `bellman` entries with the committed harness (see the CUDA paragraph below) |
| `results/reference-run-20fc03b-{cpu-t1,cuda}.json` | the runs that wrote the reference values |
| `results/scaling-20fc03b-cpu-t{1,2,4,6,8,10,12,14,16}.json` | strong scaling |
| `results/sizes-20fc03b-cpu-t{1,6,16}.json` | size scaling |
| `results/stream-t*.json` | machine roofs |
| `results/scaling-roofline-20fc03b.md` | tables generated by `analyze.jl` |

CPU baseline validation (all eight files): complete environment block; checked-out commit `91bc0c8` with
`src_ext_equal_to_base_ref = true` (src tree `290f675`, ext tree `5a4cf21`, identical to `20fc03b`) and no uncommitted
changes under `src/`/`ext/`; `--suite full`, no filter, budget scale 1.0, `Threads.nthreads()` = 1/4/8/16 as named, pinning
compact (ThreadPinning.jl), governor `powersave` with EPP `balance_performance` (intel_pstate; no `performance` governor
used); 131 entries each (the same case/entry set as the current `run.jl --suite full --list`), **0 invalid** (93 pass, 38
workspace entries not applicable). Wall time per file: t=1 4904/4870 s, t=4 2127/2360 s, t=8 5014/5321 s, t=16 9893/9915 s
(baseline/re-run; 2026-10-05 19:31 to 2026-10-06 07:53 UTC, each run started after the previous one finished).

Clock flags: at t=1 and t=4, ≤ 9 of 131 entries are clock-deviating; at t=8 54/59; at t=16 128/129 (baseline/re-run). The
t=16 deviation is systematic, not random: the probe taken before each trial is ≈1.28× slower than the run-start reference in
both runs (all-core load lowers the clock), so t=16 medians are internally consistent but marked †.

Selected medians (baseline file; full table: generate with `analyze.jl`/`compare.jl`; † = clock deviating):

| case | entry | t=1 | t=4 | t=8 | t=16 | allocs/call (t=1) |
|---|---|---:|---:|---:|---:|---:|
| imdp-dense-n100-a4 | bellman | 138.1 µs | 33.2 µs† | 19.4 µs† | 36.2 µs† | 0 |
| imdp-dense-n4000-a4 | bellman | 312.53 ms | 93.68 ms | 66.68 ms | 41.18 ms† | 0 |
| imdp-sparse-n10000-nnz10-a4 | bellman | 25.22 ms | 8.30 ms | 2.29 ms | 3.16 ms† | 80 000 |
| imdp-sparse-n100000-nnz100-a1 | bellman | 432.05 ms | 112.19 ms | 81.63 ms | 49.57 ms | 200 000 |
| fimdp-dense-v2-d50-a1-omax | bellman | 151.41 ms | 44.34 ms | 31.99 ms | 19.64 ms† | 255 000 |
| fimdp-sparse-v2-d10-k4-a1-mccormick | bellman | 95.45 ms | 28.27 ms | 19.96 ms | 18.01 ms† | 411 000 |
| fimdp-sparse-v3-d10-k3-a1-vertex | bellman | 314.36 ms | 83.58 ms | 89.48 ms | 66.90 ms† | 223 609 |
| product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 88.89 ms | 31.15 ms | 19.16 ms | 10.41 ms† | 320 000 |
| real-multiObj_robotIMDP | bellman | 304.9 µs | 198.4 µs | 46.1 µs | 61.4 µs† | 1 656 |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi (67 it.) | 109.09 s | 28.10 s | 21.12 s | 12.71 s† | 53.6 M |

Re-run vs baseline for these cells: within ±3% except imdp-sparse-n10000-nnz10-a4 (t=4 −16%, t=8 +118%, t=16 −17%),
fimdp-sparse-v3-d10-k3-a1-vertex (t=1 +8%, t=4 +6%, t=16 +121%), product-imdp-sparse-n10000-nnz10-a4-dfa4 (t=4 −6%,
t=8 −44%, t=16 +7%), fimdp-dense-v2-d50-a1-omax (t=16 +9%), real-multiObj_robotIMDP (t=8 −7%) and imdp-dense-n4000-a4
(t=16 +5%); the spread over all entries is analysed in § 4.

**Steady-state allocations per `bellman!`** (pre-built workspace and strategy cache, BenchmarkTools count / bytes per call,
t=1 baseline): zero only for the dense IMDP (6 cases) and dense product (2 cases) entries; 30 of the 38 `bellman!` entries
allocate. Sparse IMDP and sparse product: 2 allocations (32 B each) per state–action column, independent of nnz/column
(e.g. imdp-sparse-n100000-*-a4: 800 000 / 25.6 MB; product-imdp-sparse-n10000-nnz10-a4-dfa4: 320 000 / 10.2 MB). fIMDP
O-max: 2 × (1 + Σ inner marginal sizes) per column (v2-d10: 22, v2-d50: 102, v3-d10: 222 per column; e.g.
fimdp-dense-v2-d50-a4-omax 1 020 000 / 32.6 MB). McCormick allocates most (fimdp-sparse-v3-d10-k3-a1-mccormick 8 609 000 /
471 MB per call), vertex enumeration less (fimdp-sparse-v3-d10-k3-a1-vertex 223 609 / 7.7 MB). Real model: 1 656 / 53 KB.
Threaded calls add a constant per call on top (t=16: +82 allocations / ≈7–13 KB for IMDP/fIMDP, +328 / ≈30–35 KB for
product), so dense IMDP is not allocation-free at t > 1.

**VI-loop overhead** (t = 1, solve median / (iterations × `bellman!` median × `bellman!` calls per iteration), baseline
[re-run]): RVI 0.94–1.03 [0.95–1.03] for all O-max IMDP/fIMDP cases, 1.03–1.12 [1.03–1.07] for McCormick/vertex
enumeration (GC from their allocations); IVI (2 calls per iteration) 0.89–1.01 [0.90–1.02] at a = 1 and 0.56–0.64
[0.56–0.65] at a = 4 (its second `bellman!` evaluates only the fixed action, so a = 4 gives the expected (1 + ¼)/2);
product DFA reachability 0.73–0.77 [0.73–0.77] (the accepting DFA state is skipped); real model 0.98 [0.97] (RVI) and 0.98
[0.97] (stationary control synthesis). The VI loop itself (residual, copies, termination check, strategy cache) costs ≤ 3%
at 1 thread.

**CUDA baseline** (0g). `results/baseline-20fc03b-cuda.json` (baseline), `results/baseline-20fc03b-cuda-rerun1.json`,
`results/baseline-20fc03b-cuda-rerun2.json` (separate-process re-runs) and `results/reference-run-20fc03b-cuda.json` (the
run that wrote `reference/cuda-Float64/`, 53 files, and `reference/cuda-Float32/`, 41 files). Validation of all four files:
`--suite full --backend cuda --eltype all`, no filter, budget scale 1.0, one host thread; 156 entries each — Float64 82
(47 pass, 21 `workspace` not applicable, 14 `solve_ivi` unsupported), Float32 74 (40 pass, 20 not applicable, 14
unsupported); Float32 covers the IMDP and fIMDP cases, control synthesis and the real model are Float64 only. **0 invalid,
0 no-reference** in each file; every passing entry has its reference file, and all 87 pass records of each file have max |ΔV| = 0.
Environment block: NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU (compute capability 12.0, 5.58 GiB), CUDA driver
13.4, runtime 13.4 (CUDA.jl artifact), `CUDA.versioninfo()` digest stored; NVML is unusable (`nvidia-smi`: "Driver/library
version mismatch", kernel module 610.57.04 vs NVML 615.71, re-checked 2026-10-08), so GPU clocks and power are not recorded.
The CLOCK flag of CUDA entries refers to the host CPU probe only. Checked-out commit `91bc0c8` (branch `lean/phase0-models`)
with an **uncommitted** benchmark harness (29–30 dirty files, none under `src/`/`ext/`), `src_ext_equal_to_base_ref = true`
(src tree `290f675`, ext tree `5a4cf21`). Started 2026-10-06 12:51 / 14:30 / 14:42 UTC (baseline / rerun1 / rerun2), wall
time 725 / 701 / 743 s; clock-deviating 36 / 46 / 91 of 156. Because the files were recorded with an uncommitted harness,
0g re-checked six entries with the committed harness (`c0d6114`, clean tree, 2026-10-08):
`julia --project=benchmark benchmark/run.jl --suite full --backend cuda --eltype all --filter '^(imdp-dense-n4000-a1|imdp-sparse-n100000-nnz100-a4|fimdp-dense-v2-d50-a1-omax)$' --entries bellman`
→ `results/baseline-20fc03b-cuda-check-c0d6114.json`, 0 invalid; `compare.jl` against `results/baseline-20fc03b-cuda.json`:
5 no change (ratio 0.984–1.019), 1 CLOCK (sparse n = 10⁵ k = 100 a = 4 Float32, ×1.067). The other CUDA entries were not
re-checked.

Selected CUDA medians (`results/baseline-20fc03b-cuda.json`, minimum in parentheses, re-run medians in brackets from
`-cuda-rerun1.json` / `-cuda-rerun2.json`; † = host clock deviating; CPU columns from `results/baseline-20fc03b-cpu-t1.json`
and `-cpu-t16.json`):

| case | entry | CUDA Float64 median (min) [rerun1 / rerun2] | CUDA Float32 median (min) [rerun1 / rerun2] | allocs/call F64 | CPU t=1 / t=16 (F64) |
|---|---|---:|---:|---:|---:|
| imdp-dense-n100-a4 | bellman | 46.8 µs† (43.1 µs) [48.1 µs / 47.9 µs] | 19.1 µs† (16.4 µs) [21.8 µs / 18.9 µs] | 24 | 138.1 µs / 36.2 µs |
| imdp-dense-n1000-a1 | bellman | 5.94 ms† (290.8 µs) [6.02 ms / 6.02 ms] | 60.4 µs (57.5 µs) [59.9 µs / 57.2 µs] | 35 | 3.51 ms / 764.8 µs |
| imdp-dense-n4000-a4 | bellman | 12.11 ms† (9.91 ms) [11.74 ms / 12.01 ms] | 7.70 ms† (4.86 ms) [7.70 ms / 7.70 ms] | 35 | 312.53 ms / 41.18 ms |
| imdp-sparse-n10000-nnz10-a4 | bellman | 6.04 ms† (1.14 ms) [6.04 ms / 6.03 ms] | 6.02 ms (308.1 µs) [6.03 ms / 6.02 ms] | 143 | 25.22 ms / 3.16 ms |
| imdp-sparse-n100000-nnz100-a1 | bellman | 9.36 ms (6.49 ms) [9.35 ms / 9.36 ms] | 6.15 ms (3.27 ms) [6.16 ms / 6.19 ms] | 182 | 432.05 ms / 49.57 ms |
| imdp-sparse-n100000-nnz100-a4 | bellman | 27.29 ms (25.03 ms) [27.21 ms / 37.35 ms] | 16.27 ms (12.49 ms) [16.24 ms / 18.08 ms] | 182 | 1.74 s / 192.83 ms |
| fimdp-dense-v2-d50-a1-omax | bellman | 6.13 ms (3.29 ms) [6.14 ms / 6.16 ms] | 6.03 ms (1.59 ms) [5.93 ms / 5.95 ms] | 153 | 151.41 ms / 19.64 ms |
| real-multiObj_robotIMDP | bellman | 43.9 µs† (41.0 µs) [43.5 µs / 43.7 µs] | — | 129 | 304.9 µs / 61.4 µs |
| imdp-dense-n1000-a1 | solve_rvi | 469.98 ms (18.56 ms) [466.72 ms / 469.14 ms] | 7.27 ms (7.21 ms) [7.14 ms / 6.64 ms] | 12537 | 284.40 ms / 69.79 ms |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi | 1.88 s (1.86 s) [1.89 s / 1.92 s] | 1.11 s (1.08 s) [1.18 s / 1.71 s] | 20993 | 109.09 s / 12.71 s |
| fimdp-dense-v2-d50-a1-omax | solve_rvi | 534.84 ms (527.48 ms) [535.74 ms / 550.29 ms] | 521.81 ms (513.73 ms) [518.29 ms / 522.98 ms] | 25776 | 13.26 s / 1.70 s |
| real-multiObj_robotIMDP | solve_rvi | 6.37 ms (4.93 ms) [5.69 ms / 6.27 ms] | — | 17603 | 24.74 ms / 9.26 ms |
| cs-imdp-sparse-n10000-nnz100-a4 | solve_cs_stationary | 396.80 ms† (393.64 ms) [400.86 ms / 400.55 ms] | — | 21077 | 10.38 s / 1.16 s |

Read with § 6.3: the ≈ 6 ms medians (dense n = 1000 a = 1 Float64, sparse n = 10⁴, fIMDP d = 50) are the host
synchronisation floor, not kernel time (minimum 0.29–3.3 ms). In the three stored runs dense n = 1000 a = 1 Float32 runs at
kernel speed (60 µs) and Float64 at the floor (5.94 / 6.02 / 6.02 ms, single samples down to 0.195 ms), but this is not a
property of the entry: whether an entry runs at kernel speed or at the floor is **bimodal across processes**. In the stored
files `fimdp-dense-v2-d10-a4-omax` Float32 `bellman` gives 0.112 / 0.112 / 5.934 ms and the `workspace` entries of
`imdp-sparse-n100000-nnz{10,100}-a4` Float64 flip between ≈ 0.09 ms and ≈ 6 ms (baseline / rerun1 / rerun2), and a 0g QE
spot-check process (scratch run, not stored) ran dense n = 1000 a = 1 Float64 `bellman` at 0.193 ms against 6.05 ms in the
next process. A single CUDA run is therefore not evidence (§ 9). With the floor, CUDA
`solve_rvi` on dense n = 1000 a = 1 Float64 (470 ms) is slower than 1 CPU thread (284 ms). Steady-state `bellman!` on CUDA
allocates on the host in every case (24–182 allocations per call; kernel launch configuration and argument conversion).

## 4. Noise

> **Note (0r):** the timings in this section were recorded under platform profile `balanced` / EPP `balance_performance` at `20fc03b`; they are superseded by § 11 (re-baseline under the Performance profile at `bcbf0df`).

Spread = (max − min)/min of the per-run medians, separate processes, `compare.jl --spread`.

| threads | entries | spread > 5% (before fix) | median spread | 90th pct |
|---:|---:|---:|---:|---:|
| 1 | 131 | 9 | 0.82% | 3.5% |
| 4 | 131 | 22 | 1.59% | 8.7% |
| 8 | 131 | 36 | 1.48% | 65.0% |
| 16 | 131 | 45 | 2.06% | 17.2% |
| CUDA (3 runs) | 128 | 47 | 2.33% | 97.5% |

(First pass without clock guard, for comparison: t=1 69/131 > 5%, median 7.5%.)

CUDA row (0g): `julia --project=benchmark benchmark/compare.jl --spread results/baseline-20fc03b-cuda.json
results/baseline-20fc03b-cuda-rerun1.json results/baseline-20fc03b-cuda-rerun2.json`, Float64 and Float32 together, 128
entries = 156 − 28 unsupported; max spread 6880%. Pairwise (`--spread` with two files): baseline/rerun1 29 > 5%, median
1.22%, 90th pct 35.6%; baseline/rerun2 39, 1.54%, 39.2%; rerun1/rerun2 37, 1.32%, 39.5%. The value previously in this row
(26 > 5%, median 0.92%, 90th pct 28.8%) is not reproduced by the committed `compare.jl` with any pair of these files and is
replaced. The 47 entries > 5% are `workspace` 26, `bellman` 8, `solve_rvi` 10, control synthesis 3; 5 of them have a
median at the ≈ 6 ms floor in one or two runs and > 20% lower in another (e.g. `fimdp-dense-v2-d10-a4-omax/bellman` Float32 0.112 / 0.112 / 5.93 ms). CUDA was not part of the noise fix (no budget change, no
re-measurement), so CUDA single-pair comparisons need ≥ 3 interleaved rounds as for the CPU.

Causes of the remaining > 5% entries (every entry with its values, clock probes and cause code:
`results/noise-before-fix.md`, section "Causes of the > 5% entries and re-measurement"). The cause is assigned from the
`clock_probe_before_ns` of the entry in the two runs:

1. **CLK — clock-state change between the two runs** (probes differ by > 5%: ≈ 197 µs at 5.1 GHz, ≈ 436 µs in the 2.3 GHz
   cap, ≈ 557 µs under all-core load; § 1.1). Before the fix: t=1 0, t=4 4, t=8 16, t=16 3 entries. (At t = 16 both
   baseline runs sat at ≈ 557 µs, so the systematic `deviating` flag there is not counted as a cause.)
2. **WS — `workspace` entries** with equal clocks (µs-scale allocation of fresh arrays; first-touch page faults and GC
   state vary between processes): t=1 8, t=4 7, t=8 12, t=16 11.
3. **THR — threaded kernels/solves at t ≥ 4** with equal clock probes (e.g. `imdp-sparse-n10000-nnz10-a4/bellman` 118%
   at t = 8, `imdp-dense-n100-a1/bellman` 85% at t = 8): static equal chunking makes the slowest pinned core (E/LP-E, or a core
   shared with desktop work) determine the time, and that differs from process to process: t=4 11, t=8 8, t=16 31.
4. **ST — single-threaded compute entry** with equal clocks: t=1 1 (`fimdp-sparse-v3-d10-k3-a1-vertex/bellman`, 8.1%).
5. **CUDA**: `workspace` entries are at timer resolution for dense IMDP (2–26 ns) and 0.6–87 µs otherwise (26 of the 47
   entries > 5%), and host-synchronisation quantisation (§ 6.3) makes entries bimodal: e.g.
   `imdp-sparse-n100000-nnz100-a4/workspace` Float64 86.8 µs / 5.97 ms / 5.93 ms, `imdp-sparse-n100000-nnz100-a4/solve_rvi`
   Float32 1.11 / 1.18 / 1.71 s (baseline / rerun1 / rerun2).

Fix applied: budgets for `workspace` (1 s/≥10 → 3 s/≥50 samples) and `bellman` (2 s/≥20 → 4 s/≥40) were raised in
`cases/registry.jl` (`E_ws`, `E_bellman`; committed with 0a, `333f674` — the baseline files of § 3 record the old budgets
in `parameters.default_budgets`), solves were sampled with `--budget-scale 2`, and every noisy entry was re-measured twice
in separate processes with the clock guard (`results/noisefix/`). Sizes were not changed. Result:

Re-measured: every entry that was > 5% at its thread count (112 entries in 19 a/b file pairs
`results/noisefix/noisefix-20fc03b-cpu-t<T>-<entry>-{a,b}.json`; 0 invalid; src/ext trees equal to `20fc03b`; AC power,
EPP `balance_performance`, compact pinning). Run a: 2026-10-06 13:03–13:41 UTC, run b: 13:41–14:24 UTC, one process
per file, no overlap. Spread = run a vs run b, `julia --project=benchmark benchmark/compare.jl --spread <…-a.json> <…-b.json>`.

| threads | > 5% before | ≤ 5% after | still > 5% | of which CLK | WS | THR | ST | median spread after (re-measured entries) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 2 | 7 | 1 | 6 | 0 | 0 | 11.3% |
| 4 | 22 | 5 | 17 | 17 | 0 | 0 | 0 | 17.7% |
| 8 | 36 | 15 | 21 | 18 | 3 | 0 | 0 | 5.4% |
| 16 | 45 | 18 | 27 | 13 | 2 | 12 | 0 | 6.5% |
| **total** | 112 | 40 | 72 | 49 | 11 | 12 | 0 | |

Reading: the larger budgets fixed 40 of 112 entries. Of the 72 that are still > 5%, **49 (CLK) are not sampling noise**:
the CPU switched between the 5.1 GHz state and the 2.3 GHz cap between run a and run b (§ 1.1), so their spread is the
clock ratio; more samples cannot remove it, only measuring both sides in the same clock state can. The **11 WS** entries
(sub-µs to ms allocations, ≥ 50 samples each) and the **12 THR** entries at t = 16 differ between processes with equal
clocks; their per-process medians are stable within a run, so more samples per run do not help either, and larger sizes
would change the suite (out of scope for 0d). A re-measurement of the CLK entries in a clock-stable session was not
possible in 0d: the host was on battery (`online` 0, EPP `balance_power`) when 0d ran (2026-10-07).

**Entries still > 5% — not usable as evidence from a single pair of runs.** Any later claim on them needs ≥ 3 interleaved
A/B rounds in one session with matching clock probes (`common.md` § Evidence Protocol; `compare.jl` marks clock mismatches
`CLOCK (not evidence)`), and the `Na` noise re-check of each phase must re-measure them on AC in one clock state first.

| threads | case | entry | before | after | medians a / b | clock probes a / b (µs) | cause |
|---:|---|---|---:|---:|---|---|---|
| 1 | fimdp-sparse-v2-d10-k4-a1-vertex | workspace | 6.9% | 32.6% | 161 ns / 214 ns | 200 / 197 | WS |
| 1 | fimdp-sparse-v3-d10-k3-a1-vertex | bellman | 8.1% | 13.7% | 195.03 ms / 171.53 ms | 557 / 197 | CLK |
| 1 | fimdp-sparse-v3-d10-k3-a1-vertex | workspace | 27.1% | 11.3% | 256 ns / 230 ns | 197 / 197 | WS |
| 1 | fimdp-sparse-v3-d20-k5-a1-omax | workspace | 22.1% | 81.1% | 197.1 µs / 108.8 µs | 197 / 197 | WS |
| 1 | imdp-dense-n100-a1 | workspace | 32.3% | 41.1% | 3.7 µs / 5.2 µs | 197 / 197 | WS |
| 1 | imdp-sparse-n10000-nnz10-a1 | workspace | 31.8% | 9.1% | 88.9 µs / 97.1 µs | 197 / 197 | WS |
| 1 | product-imdp-sparse-n1000-nnz10-a1-dfa4 | workspace | 12.8% | 7.0% | 15.4 µs / 14.4 µs | 203 / 197 | WS |
| 4 | fimdp-dense-v2-d10-a1-omax | workspace | 6.1% | 70.8% | 5.4 µs / 3.2 µs | 436 / 209 | CLK |
| 4 | fimdp-dense-v3-d10-a1-omax | bellman | 10.4% | 72.0% | 17.08 ms / 9.93 ms | 559 / 199 | CLK |
| 4 | fimdp-sparse-v2-d10-k4-a1-vertex | bellman | 42.7% | 44.8% | 2.55 ms / 1.76 ms | 436 / 197 | CLK |
| 4 | fimdp-sparse-v2-d10-k4-a1-vertex | workspace | 5.9% | 96.1% | 372 ns / 190 ns | 436 / 197 | CLK |
| 4 | fimdp-sparse-v2-d10-k4-a4-vertex | workspace | 20.5% | 38.0% | 382 ns / 277 ns | 436 / 197 | CLK |
| 4 | fimdp-sparse-v3-d10-k3-a1-vertex | workspace | 17.0% | 9.4% | 576 ns / 527 ns | 437 / 197 | CLK |
| 4 | imdp-dense-n100-a1 | bellman | 118.8% | 5.7% | 11.4 µs / 10.8 µs | 436 / 197 | CLK |
| 4 | imdp-dense-n100-a1 | workspace | 12.2% | 12.8% | 2.6 µs / 2.3 µs | 436 / 197 | CLK |
| 4 | imdp-sparse-n10000-nnz10-a4 | bellman | 18.4% | 13.9% | 6.78 ms / 5.95 ms | 559 / 197 | CLK |
| 4 | imdp-sparse-n10000-nnz100-a1 | bellman | 22.4% | 90.5% | 10.93 ms / 5.74 ms | 559 / 197 | CLK |
| 4 | imdp-sparse-n10000-nnz100-a1 | solve_ivi | 5.1% | 83.7% | 1.53 s / 831.66 ms | 436 / 197 | CLK |
| 4 | imdp-sparse-n100000-nnz100-a1 | workspace | 7.7% | 34.0% | 32.86 ms / 24.53 ms | 436 / 197 | CLK |
| 4 | imdp-sparse-n100000-nnz100-a4 | bellman | 8.7% | 16.9% | 441.63 ms / 377.63 ms | 436 / 197 | CLK |
| 4 | product-imdp-sparse-n1000-nnz10-a1-dfa4 | bellman | 7.1% | 18.4% | 2.01 ms / 1.70 ms | 436 / 197 | CLK |
| 4 | product-imdp-sparse-n10000-nnz10-a1-dfa4 | bellman | 8.4% | 65.2% | 12.89 ms / 7.80 ms | 436 / 197 | CLK |
| 4 | product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 5.9% | 58.4% | 31.87 ms / 20.11 ms | 436 / 197 | CLK |
| 4 | product-imdp-sparse-n10000-nnz10-a4-dfa4 | solve_dfa | 10.4% | 6.1% | 1.07 s / 1.13 s | 436 / 197 | CLK |
| 8 | cs-imdp-dense-n1000-a4 | solve_cs_stationary | 7.2% | 52.7% | 305.30 ms / 199.90 ms | 436 / 557 | CLK |
| 8 | fimdp-dense-v2-d10-a1-mccormick | workspace | 114.7% | 5.4% | 1.51 ms / 1.59 ms | 559 / 559 | WS |
| 8 | fimdp-dense-v2-d10-a1-omax | bellman | 123.7% | 14.5% | 68.4 µs / 78.4 µs | 436 / 197 | CLK |
| 8 | fimdp-dense-v2-d10-a4-omax | workspace | 12.8% | 5.4% | 20.7 µs / 21.8 µs | 209 / 560 | CLK |
| 8 | fimdp-dense-v3-d10-a1-omax | bellman | 142.0% | 139.7% | 11.93 ms / 4.98 ms | 436 / 209 | CLK |
| 8 | fimdp-sparse-v2-d10-k4-a1-vertex | bellman | 14.0% | 6.5% | 1.15 ms / 1.08 ms | 438 / 197 | CLK |
| 8 | fimdp-sparse-v2-d50-k10-a1-omax | bellman | 95.0% | 96.3% | 3.81 ms / 1.94 ms | 436 / 559 | CLK |
| 8 | fimdp-sparse-v2-d50-k10-a4-omax | workspace | 65.0% | 6.0% | 586.9 µs / 553.7 µs | 560 / 197 | CLK |
| 8 | fimdp-sparse-v3-d10-k3-a1-vertex | workspace | 16.4% | 10.5% | 1.1 µs / 1.0 µs | 436 / 197 | CLK |
| 8 | fimdp-sparse-v3-d20-k5-a1-omax | workspace | 75.9% | 81.8% | 1.05 ms / 578.4 µs | 436 / 197 | CLK |
| 8 | imdp-dense-n100-a1 | bellman | 85.2% | 14.1% | 8.0 µs / 9.1 µs | 436 / 209 | CLK |
| 8 | imdp-dense-n100-a4 | workspace | 5.4% | 64.8% | 5.3 µs / 8.8 µs | 540 / 559 | WS |
| 8 | imdp-dense-n1000-a1 | bellman | 5.1% | 7.7% | 862.2 µs / 800.2 µs | 436 / 197 | CLK |
| 8 | imdp-sparse-n10000-nnz10-a4 | bellman | 118.0% | 5.2% | 2.29 ms / 2.41 ms | 436 / 197 | CLK |
| 8 | imdp-sparse-n100000-nnz10-a1 | workspace | 37.6% | 7.6% | 3.41 ms / 3.66 ms | 197 / 558 | CLK |
| 8 | imdp-sparse-n100000-nnz10-a4 | workspace | 18.2% | 31.0% | 33.49 ms / 43.88 ms | 559 / 560 | WS |
| 8 | product-imdp-sparse-n10000-nnz10-a1-dfa4 | bellman | 7.4% | 21.0% | 5.90 ms / 4.88 ms | 436 / 197 | CLK |
| 8 | product-imdp-sparse-n10000-nnz10-a1-dfa4 | workspace | 56.6% | 43.9% | 295.7 µs / 425.6 µs | 456 / 559 | CLK |
| 8 | product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 79.6% | 5.1% | 11.42 ms / 10.87 ms | 559 / 197 | CLK |
| 8 | product-imdp-sparse-n10000-nnz10-a4-dfa4 | workspace | 69.0% | 71.0% | 2.17 ms / 1.27 ms | 299 / 557 | CLK |
| 8 | real-multiObj_robotIMDP | bellman | 7.2% | 14.6% | 49.0 µs / 56.2 µs | 557 / 199 | CLK |
| 16 | fimdp-dense-v2-d50-a1-omax | bellman | 9.2% | 7.8% | 21.88 ms / 20.30 ms | 197 / 197 | THR |
| 16 | fimdp-dense-v2-d50-a1-omax | solve_rvi | 7.4% | 11.0% | 1.93 s / 1.74 s | 197 / 560 | CLK |
| 16 | fimdp-sparse-v2-d10-k4-a1-vertex | bellman | 8.7% | 6.6% | 1.94 ms / 1.82 ms | 201 / 197 | THR |
| 16 | fimdp-sparse-v2-d10-k4-a1-vertex | workspace | 15.1% | 20.2% | 1.5 µs / 1.2 µs | 197 / 559 | CLK |
| 16 | fimdp-sparse-v2-d10-k4-a4-vertex | solve_rvi | 5.8% | 10.7% | 449.32 ms / 497.19 ms | 197 / 559 | CLK |
| 16 | fimdp-sparse-v2-d10-k4-a4-vertex | workspace | 11.0% | 12.1% | 1.7 µs / 1.9 µs | 557 / 209 | CLK |
| 16 | fimdp-sparse-v2-d50-k10-a4-omax | solve_rvi | 6.0% | 5.6% | 599.86 ms / 568.19 ms | 197 / 559 | CLK |
| 16 | fimdp-sparse-v3-d10-k3-a1-vertex | bellman | 120.9% | 41.2% | 90.15 ms / 63.85 ms | 209 / 197 | CLK |
| 16 | fimdp-sparse-v3-d10-k3-a1-vertex | workspace | 38.8% | 15.4% | 2.0 µs / 2.3 µs | 563 / 557 | WS |
| 16 | fimdp-sparse-v3-d20-k5-a1-omax | bellman | 10.8% | 6.5% | 18.05 ms / 16.96 ms | 197 / 197 | THR |
| 16 | fimdp-sparse-v3-d20-k5-a4-omax | bellman | 14.1% | 5.1% | 121.08 ms / 115.15 ms | 197 / 198 | THR |
| 16 | fimdp-sparse-v3-d20-k5-a4-omax | solve_rvi | 5.9% | 23.7% | 10.53 s / 8.51 s | 197 / 197 | THR |
| 16 | imdp-dense-n100-a1 | workspace | 33.4% | 29.1% | 1.6 µs / 2.1 µs | 436 / 559 | CLK |
| 16 | imdp-dense-n1000-a4 | solve_rvi | 20.6% | 5.5% | 219.20 ms / 207.72 ms | 197 / 557 | CLK |
| 16 | imdp-dense-n4000-a1 | solve_ivi | 20.9% | 27.3% | 1.09 s / 1.39 s | 197 / 436 | CLK |
| 16 | imdp-dense-n4000-a1 | solve_rvi | 25.3% | 8.1% | 882.47 ms / 816.56 ms | 197 / 559 | CLK |
| 16 | imdp-dense-n4000-a4 | solve_ivi | 11.7% | 5.2% | 2.69 s / 2.56 s | 197 / 436 | CLK |
| 16 | imdp-sparse-n10000-nnz10-a4 | bellman | 20.9% | 13.7% | 2.91 ms / 2.55 ms | 197 / 197 | THR |
| 16 | imdp-sparse-n100000-nnz10-a4 | bellman | 12.0% | 19.5% | 42.08 ms / 35.21 ms | 197 / 197 | THR |
| 16 | imdp-sparse-n100000-nnz10-a4 | solve_ivi | 17.2% | 14.7% | 6.34 s / 5.53 s | 203 / 197 | THR |
| 16 | imdp-sparse-n100000-nnz10-a4 | workspace | 7.4% | 7.2% | 77.79 ms / 83.38 ms | 559 / 559 | WS |
| 16 | product-imdp-dense-n1000-a1-dfa4 | workspace | 15.4% | 7.4% | 180.7 µs / 168.3 µs | 197 / 559 | CLK |
| 16 | product-imdp-sparse-n1000-nnz10-a4-dfa4 | bellman | 32.1% | 13.4% | 2.85 ms / 2.51 ms | 197 / 197 | THR |
| 16 | product-imdp-sparse-n1000-nnz10-a4-dfa4 | solve_dfa | 36.6% | 7.7% | 156.73 ms / 168.83 ms | 557 / 557 | THR |
| 16 | product-imdp-sparse-n10000-nnz10-a1-dfa4 | bellman | 9.4% | 59.0% | 5.94 ms / 3.74 ms | 197 / 197 | THR |
| 16 | product-imdp-sparse-n10000-nnz10-a1-dfa4 | solve_dfa | 14.6% | 14.1% | 707.37 ms / 806.96 ms | 560 / 559 | THR |
| 16 | real-multiObj_robotIMDP | workspace | 66.2% | 15.9% | 41.2 µs / 47.7 µs | 209 / 559 | CLK |

## 5. Profiles (`profiles/*.md`)

> **Note (0r):** the timings in this section were recorded under platform profile `balanced` / EPP `balance_performance` at `20fc03b`; they are superseded by § 11 (re-baseline under the Performance profile at `bcbf0df`).

One file per profiled case, at least one per case-matrix row, each at **1 and 16 threads** (CPU, Float64, compact
pinning). Each run section has a CPU sampling profile (self-time and inclusive top frames, pruned tree; 6 s per entry,
0.5 ms sampling), a `Profile.Allocs` summary, the steady-state allocation of one `bellman!` call (`@allocated` after
warm-up) and `JET.@report_opt` (`target_modules = (IntervalMDP,)`). Control-synthesis cases have no `bellman` entry in
the registry, so `profile.jl` adds the pseudo-entry `bellman_cs`: one `bellman!` with the strategy cache that
`solve(ControlSynthesisProblem)` builds (stationary and time-varying), checked against `bellman!` with the default cache.

Provenance and correctness: the 1-thread sections (and the 16-thread IMDP sections) were recorded at `91bc0c8`, the new
16-thread sections and `bellman_cs` at `4a42913`; both have `src/`/`ext/` trees identical to `20fc03b` (src
`290f675`, ext `5a4cf21`) and `src/ext dirty: false`. New sections record the reference check of the profiled call in
the file (all **pass**, max |ΔV| = 0). The older sections are covered by `run.jl --reference-only` over the 15 profiled
cases at t=1 and t=16 (48 entries each: 35 pass, 13 not-applicable `workspace`, 0 fail).

Shares are self-time samples / all samples of the main thread and the default-pool threads. At t=16 the sampler counts
idle threads, so `wait()` is mostly idle time (main thread blocked on `@threads`, workers waiting for the slowest
chunk); the remaining frames show the per-thread kernel mix. `wait` percentages count the `wait()` frame only. Every
`sort!` percentage is the self time of all `Base/sort.jl` frames in the profile's self-time table (`sort!`, `_sort!`,
`partition!`, …), not of the `sort!` frame alone.

| Row | Profile (threads) | Where the time goes (self time) | Steady-state `bellman!` allocation |
|---|---|---|---|
| IMDP dense | `imdp-dense-n1000-a4`, `imdp-dense-n4000-a4` (t=1) | gap walk `gap_value` 79–81% (`min(budget, gap[i])` 42%, float add/mul 37%), `dot(V, lower)` (BLAS) 17–19% | 0 B ✓ |
| IMDP dense | `imdp-dense-n4000-a4` (t=16) | idle/wait 59%, gap walk 31% | 7.2 KB, 82 allocs (task spawn of `@threadstid`) |
| IMDP dense | `imdp-dense-n100-a4` (t=16) | idle `wait()` 83% (87% with `enq_work`), `threading_run` scheduling | 7.5 KB, 82 allocs |
| IMDP sparse | `imdp-sparse-n10000-nnz100-a4`, `imdp-sparse-n100000-nnz100-a1` (t=1) | building the (V, gap) tuples (`setindex!`, gather of `V[support]`) 25%, `sort!` 10–12%, dynamic `_by` ordering 8% | 64 B per column (`SubArray` 48 B + kw `NamedTuple` 16 B): 2.56 MB / 6.4 MB per call |
| IMDP sparse | `imdp-sparse-n100000-nnz100-a1` (t=16) | wait 78%; `_setindex!` 5%, `getindex` 3%, `sort!` 3%, `_by` 2% | 6.41 MB (64 B/column + task spawn) |
| fIMDP O-max | `fimdp-dense-v2-d50-a1-omax`, `fimdp-sparse-v3-d20-k5-a1-omax` (t=1) | `_by` 21% / 58%, `sort!` 11% / 13% (self time of all `Base/sort.jl` frames: 1163 / 10559 and 1410 / 10542 samples; 14–15% for v3-d20-k5 if `isless` and `searchsortedfirst` are counted too), tuple building 7–13% | 8.2 MB / 15.9 MB per call (32 B/alloc) |
| fIMDP O-max | `fimdp-dense-v2-d50-a1-omax` (t=16) | wait 77%; `sort!` 6.5%, `_by` 4%, `_setindex!` 3% | 8.17 MB |
| fIMDP McCormick | `fimdp-sparse-v2-d10-k4-a1-mccormick` (t=1) | HiGHS 80% (`Highs_run`, `Highs_create`/`destroy`, `addRow`): one JuMP model rebuilt per state–action | 21.6 MB, 411 000 allocs |
| fIMDP McCormick | same (t=16) | wait 73%; `Highs_run` 11.5%, `GenericMemory` 3.6%, `Highs_create` 2% | 21.6 MB |
| fIMDP vertex | `fimdp-sparse-v2-d10-k4-a1-vertex`, `fimdp-sparse-v3-d10-k3-a1-vertex` (t=1) | products in the vertex sum (`promotion.jl`) 36–38%, vertex iterator | 1.1 MB / 7.7 MB per call |
| fIMDP vertex | `fimdp-sparse-v2-d10-k4-a1-vertex` (t=16) | wait 74%; vertex iterator `iterate` 6.6%, `+`/`==`/`*` 6% | 1.13 MB |
| Product IMDP × DFA | `product-imdp-dense-n1000-a4-dfa4` (t=1) | dense gap walk: `min` 38%, `dot` 19%, `*`/`+`/`-` 38% | 0 B ✓ |
| Product IMDP × DFA | same (t=16) | wait 68–72%; `min` 6–8%, `+` 6–7%, `dot` 3–4% | 30.6 KB (task spawn) |
| Product IMDP × DFA | `product-imdp-sparse-n10000-nnz10-a4-dfa4` (t=1) | **dynamic `Base.Order._by(by::Function, …)` 50%**, `_setindex!` 11%, `sort!` 13% (small supports, nnz 10) | 10.2 MB (64 B per column) |
| Product IMDP × DFA | same (t=16) | wait 73%; `sort!` 11–13%, `_by` 7.5% | 10.3 MB |
| Real model | `real-multiObj_robotIMDP` (t=1) | **dynamic `_by` 67%**, `sort!` 15% (small supports) | 53 KB (64 B per column) |
| Real model | same (t=16) | wait 77%; `sort!` 4–5%, `enq_work` 4% (task scheduling; 0.1 ms calls), `_by` 2–3% | 61 KB |
| Control synthesis | `cs-imdp-dense-n1000-a4`, `cs-imdp-sparse-n10000-nnz100-a4` (t=1) | same as the IMDP kernels; strategy extraction not visible (< 3%) | `bellman_cs`: 0 B ✓ (dense) / 2.56 MB (sparse), both caches |
| Control synthesis | same (t=16) | wait 71–80%; dense: `min`/`+`/`dot` 3–6% each; sparse: `_setindex!` 4–5%, `_by` 2%, `sort!` 3% | `bellman_cs`: 7.4 KB (dense) / 2.57 MB (sparse) |
| CUDA | `cuda-*.md` | `CUDA.@profile` traces, see § 6.3 | n/a |

JET (`@report_opt`, `target_modules = (IntervalMDP,)`) reports **0** problems for every hot function at both thread
counts except 1 report in the fIMDP O-max solve (`fimdp-dense-v2-d50-a1-omax`/`solve_rvi`). This filter hides the main
type instability: the runtime dispatch happens inside `Base.sort!` because IntervalMDP passes `rev = upper_bound` (a
runtime `Bool`) and `by = first` as keywords, so `Base.Order.ord` returns an ordering whose type depends on a runtime
value. `Profile.Allocs` and the self-time profile show it (H1). At t=16 every threaded `bellman!` allocates a few KB for
task spawning even where t=1 allocates 0 B, and the large idle share means the per-call work is too small or too
unevenly split for 16 threads on these sizes (§ 6.1).

## 6. Scaling and roofline

> **Note (0r):** the timings in this section were recorded under platform profile `balanced` / EPP `balance_performance` at `20fc03b`; they are superseded by § 11 (re-baseline under the Performance profile at `bcbf0df`).

Full tables: `results/scaling-roofline-20fc03b.md`, generated by `julia --project=benchmark benchmark/analyze.jl` from the
local files `results/scaling-20fc03b-cpu-t{1,2,4,6,8,10,12,14,16}.json` (suite `scaling`, `--entries bellman`),
`results/sizes-20fc03b-cpu-t{1,6,16}.json` (suite `sizes`) and `results/stream-t{1,…,16}.json` (`benchmark/stream.jl`).
All 36 + 39 measured entries are valid (correctness `pass` against the stored reference; recorded `src_tree` = `20fc03b:src`).
Measured read roofs (max over 3 rounds, see below): DRAM 12.3 GB/s at 1 thread (`stream-t1.json`), 37.1 at 6
(`stream-t6.json`), 41.9 at 8 (`stream-t8.json`), 53.1 at 16 (`stream-t16.json`); L3 50.8 (`stream-t1.json`) to 268.3 GB/s
(`stream-t16.json`); in-L1 FMA 28.6 GFLOP/s at 1 thread (`stream-t1.json`), 95.9 at 16 (`stream-t16.json`).
Theoretical: 16 DP flop/cycle per P-core (81.6 GFLOP/s at 5.1 GHz), LPDDR5X ≈ 134 GB/s platform maximum.

Model and rule (header of `analyze.jl`): dense 16 B/nnz, sparse 20 B/nnz + 4 B/column, 4 flop/nnz (AI ≈ 0.2–0.25 flop/B,
so no case can be FLOP-bound: every case below is ≤ 9% of the in-L1 FMA roof). "% of roof" = model bandwidth / measured
read roof at the same thread count (DRAM if model data > 24 MiB, else L3). **memory-bound** ≥ 50% of that roof;
**overhead-bound** median < 100 µs or parallel efficiency < 25%; **compute-bound** otherwise (in-core work: sorting, branchy
scalar gap walk, gathers, per-column allocation — not FMA throughput).

Measurement caveats: (1) the scaling/sizes files were measured on 2026-10-06 in the capped clock state (pre-trial probe
436 µs at t ≤ 10, 557–559 µs at t ≥ 12, § 1.1); the roofs were re-measured on 2026-10-08 starting in the same state (probe
at start 436–437 µs in every `stream-t*.json`), but the clock switched between rounds (round probes 197/436/557–563 µs,
stored under `rounds`), so the roofs are a max over states, i.e. an upper bound, and "% of roof" a lower bound. Single-round
roofs differ by up to 2× (e.g. L3 at t=8: 175 / 195 / 297 GB/s in `stream-t8.json`). (2) † in the generated tables =
CLOCK flag. At t ≥ 8 it is the known systematic flag (unloaded reference probe). At t = 1 (`scaling-20fc03b-cpu-t1.json`,
ratio 2.22) it is a reference artefact too: the pre- and post-trial probes are 436/437 µs, the same state as the nominal
t = 2–6 and `sizes-20fc03b-cpu-t1.json` runs; only the run-start reference (≈ 197 µs) was taken while the core still
boosted. The t = 1 medians agree with the nominal size-scaling run (dense n = 4000: 77.97 ms vs 77.10 ms in
`sizes-20fc03b-cpu-t1.json`), so the file is used as the t = 1 base.

### 6.1 Strong scaling (`bellman!`, fixed size)

Speed-up vs t = 1; the value in column t=T comes from `results/scaling-20fc03b-cpu-tT.json` (T = 1, 2, 4, 6, 8, 10, 12, 14, 16).

| case | t=1 | t=2 | t=4 | t=6 | t=8 | t=10 | t=12 | t=14 | t=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| imdp-dense-n4000-a1 (244 MiB) | 77.97 ms | ×1.77 | ×3.05 | ×4.56 | ×4.51 | ×6.15 | ×9.41 | ×10.05 | ×7.99 |
| imdp-dense-n4000-a4 (977 MiB) | 312.66 ms | ×1.86 | ×3.38 | ×4.55 | ×5.74 | ×6.24 | ×7.13 | ×7.63 | ×7.45 |
| imdp-sparse-n100000-nnz10-a1 (19.5 MiB) | 63.21 ms | ×1.79 | ×3.36 | ×5.43 | ×4.94 | ×6.53 | ×15.05 | ×17.57 | ×6.46 |
| imdp-sparse-n100000-nnz100-a1 (191 MiB) | 431.63 ms | ×1.97 | ×3.84 | ×5.70 | ×5.20 | ×6.53 | ×7.75 | ×9.06 | ×9.28 |

Classification. Cell = model GB/s, % of the roof (DRAM or L3) from `stream-tT.json`, parallel efficiency; median from
`scaling-20fc03b-cpu-tT.json` of the same column.

| case | t=1 | t=6 | t=8 | t=14 | t=16 | class |
|---|---|---|---|---|---|---|
| imdp-dense-n4000-a1 | 3.3 GB/s, 27% DRAM | 15.0, 40%, eff 76% | 14.8, 35%, 56% | 33.0, 71%, 72% | 26.2, 49%, 50% | **compute-bound** (latency: dependent gap walk + permutation gather) at t ≤ 8; **memory-bound** at t = 10–14 (59–71% of DRAM roof); borderline at t = 16 (49%, LP-E cores finish last) |
| imdp-dense-n4000-a4 | 3.3, 27% DRAM | 14.9, 40%, 76% | 18.8, 45%, 72% | 25.0, 54%, 55% | 24.4, 46%, 47% | **compute-bound** at t ≤ 8; near the memory roof at t ≥ 10 (46–60%: t = 10 and 14 classify memory-bound, t = 12 and 16 compute-bound — within the roof noise) |
| imdp-sparse-n100000-nnz10-a1 | 0.3, 1% L3 | 1.8, 1%, 90% | 1.6, 1%, 62% | 5.7, 2%, 125%* | 2.1, 1%, 40% | **compute-bound** at every T (≤ 3% of any roof, 0.06 GFLOP/s at t = 1); 2 allocations per column (200 052–200 082 per call), GC 8–11% of the mean at t ≥ 10 (`scaling-20fc03b-cpu-t10.json`–`-t16.json`) |
| imdp-sparse-n100000-nnz100-a1 | 0.5, 4% DRAM | 2.6, 7%, 95% | 2.4, 6%, 65% | 4.2, 9%, 65% | 4.3, 8%, 58% | **compute-bound** at every T (≤ 9% of the DRAM roof) |

No strong-scaling case is overhead-bound (every median ≥ 3.6 ms, efficiency ≥ 40%). Efficiency is 76–98% on the P-cores
(t ≤ 6); the 6 → 8 step (first 2 E-cores, equal static chunks) gains nothing or loses for 3 of 4 cases (dense a1 ×4.56 →
×4.51, sparse k = 10 ×5.43 → ×4.94, k = 100 ×5.70 → ×5.20); **t = 16 is slower than t = 14 for 3 of 4 cases** (the 2 LP-E
cores get an equal chunk and finish last). *Superlinear t = 12/14 for sparse k = 10 (×15.05/×17.57, efficiency 125%,
`scaling-20fc03b-cpu-t12.json`/`-t14.json`) is not plausible for a compute-bound kernel and is not used as evidence; it
coincides with the 557 µs probe state and needs a re-measurement in one clock state (open; Phase 2, `2a-prepare` noise
check — § 9).

### 6.2 Size scaling and roofline (fixed threads, increasing `n`, 1 action)

Cell = ns per nnz (t = 1 only), % of roof, parallel efficiency vs t = 1. Column t=1 from `results/sizes-20fc03b-cpu-t1.json`
+ `stream-t1.json`, t=6 from `sizes-20fc03b-cpu-t6.json` + `stream-t6.json`, t=16 from `sizes-20fc03b-cpu-t16.json` +
`stream-t16.json`. Roof = L3 for data ≤ 24 MiB, DRAM above.

| case (model data) | t=1 | t=6 | t=16 | class |
|---|---|---|---|---|
| dense n=250 (1.0 MiB) | 3.30 ns, 10% L3 | 9%, 92% (37.2 µs) | 9%, 30% (43.7 µs) | compute-bound at t = 1; **overhead-bound** at t ≥ 6 (< 100 µs per call, t = 16 slower than t = 6) |
| dense n=500 (3.8 MiB) | 3.31 ns, 10% L3 | 10%, 102% | 8%, 28% | compute-bound (t = 16 near the overhead limit: 28%) |
| dense n=1000 (15.3 MiB) | 3.47 ns, 9% L3 | 5%, 48% | 8%, 28% | compute-bound |
| dense n=2000 (61 MiB) | 4.64 ns, 28% DRAM | 42%, 75% | 40%, 39% | compute-bound (latency) |
| dense n=4000 (244 MiB) | 4.82 ns, 27% DRAM | 40%, 75% | 50%, 50% | compute-bound at t ≤ 6; **memory-bound** at t = 16 (26.6 GB/s = 50% of 53.1) |
| dense n=8000 (977 MiB) | 4.89 ns, 26% DRAM | 39%, 73% | 46%, 47% | compute-bound; borderline memory at t = 16 (46%) |
| sparse k=10 n=1000 (0.2 MiB) | 54.18 ns, 1% L3 | 0%, 56% | 1%, 36% (93.8 µs) | compute-bound at t ≤ 6; **overhead-bound** at t = 16 (< 100 µs) |
| sparse k=10 n=10⁴ (1.9 MiB) | 62.16 ns, 1% L3 | 1%, 95% | 1%, 49% | compute-bound |
| sparse k=10 n=10⁵ (19.5 MiB) | 62.73 ns, 1% L3 | 1%, 91% | 1%, 51% | compute-bound |
| sparse k=10 n=10⁶ (195 MiB) | 65.02 ns, 3% DRAM | 5%, 92% | 2%, 21% | compute-bound at t ≤ 6; **overhead-bound** at t = 16 (efficiency 21%: 189.81 ms vs 118.38 ms at t = 6; 2 000 082 allocations per call, GC 4.7%) |
| sparse k=100 n=1000 (1.9 MiB) | 40.52 ns, 1% L3 | 1%, 67% | 1%, 41% | compute-bound |
| sparse k=100 n=10⁴ (19.1 MiB) | 44.85 ns, 1% L3 | 1%, 100% | 2%, 66% | compute-bound |
| sparse k=100 n=10⁵ (191 MiB) | 46.76 ns, 3% DRAM | 7%, 104% | 8%, 60% | compute-bound |

* Dense O-max at 1 thread costs 3.3–3.5 ns/nnz while the data fit in L3 (n ≤ 1000) and 4.6–4.9 ns/nnz from n = 2000 (data in
  DRAM), i.e. 3.3–4.8 GB/s = 26–28% of the 1-thread DRAM roof and 9–10% of the L3 roof (`sizes-20fc03b-cpu-t1.json`,
  `stream-t1.json`): latency-/compute-bound, not bandwidth-bound. Only with many threads and large n does it reach the
  memory roof (46–71% at t ≥ 10, § 6.1; 50% for n = 4000 at t = 16).
* Sparse O-max costs 40–65 ns/nnz independent of n (k = 10: 54–65, k = 100: 41–47 ns, `sizes-20fc03b-cpu-t1.json`), ≤ 9% of any
  roof at any thread count (max 9%: k = 100 at t = 10 and 14, `results/scaling-roofline-20fc03b.md`): compute-bound by per-column work (sorting, 2 allocations per column, gathers), not by memory.
* Overhead-bound: the smallest cases at t ≥ 6/16 (< 100 µs per call) and sparse n = 10⁶ at t = 16 (efficiency 21%).

### 6.3 CUDA

`results/baseline-20fc03b-cuda.json` (Float64 and Float32; dense/sparse IMDP, dense-marginal fIMDP O-max, control synthesis,
real model; IVI and sparse-marginal fIMDP excluded, Findings B-2/B-3; product processes and McCormick/vertex enumeration (Finding B-4)
have no CUDA implementation).

* Large cases gain a lot: `imdp-sparse-n100000-nnz100-a4` `bellman!` 27.3 ms (F64) / 16.3 ms (F32) vs 1.74 s at 1 CPU thread
  and 193 ms at 16; `solve_rvi` 1.88 s vs 109 s / 12.7 s.
* **A ≈ 6 ms floor**: most `bellman!` medians are 5.9–6.1 ms independent of size (dense n = 1000 a = 1: median 5.94 ms, min
  0.29 ms; sparse n = 10⁴ k = 10: 6.04 ms vs min 0.56 ms) and most solves cost ≈ 6 ms per iteration (dense n = 1000 a = 1:
  470 ms / 81 iterations, kernel min 0.29 ms). Occasionally the same case runs at kernel speed (Float32 dense n = 1000 a = 1:
  7.3 ms for 82 iterations). The time is spent waiting in host synchronisation (`CUDA.synchronize` in the timed call, and the
  device→host transfer of the residual in every VI iteration), not in the kernels.

**CUDA profiles** (`benchmark/profiles/cuda-*.md`; `julia --project=benchmark benchmark/profile.jl --case <case>
--entries <e> --backend cuda --eltype Float64`, regenerated in 0g on 2026-10-08 with the committed harness `c0d6114`, src/ext
clean; per entry a `CUDA.@profile` trace summary, `Profile.Allocs`, steady-state allocation and `JET.@report_opt`). The
correctness check of every profiled call against `reference/cuda-Float64/` passes (max |ΔV| = 0). Per iteration =
one-call wall time ÷ number of Bellman kernel launches in the trace.

| profile | entry | wall per call / iteration | Bellman kernel per call | GPU busy (trace) | `cuStreamSynchronize` | takeaway |
|---|---|---:|---:|---:|---:|---|
| [`cuda-imdp-dense-n4000-a1.md`](profiles/cuda-imdp-dense-n4000-a1.md) | `bellman` | 5.92 ms | 2.55 ms | 17% | 5 µs | ≈ 3.4 ms of the call is neither kernel nor CUDA API |
| same | `solve_rvi` (80 it.) | 5.88 ms | 2.54 ms | 41% | 12.3 ms total | residual reduction + copies < 0.2% of GPU time |
| [`cuda-imdp-sparse-n100000-nnz10-a1.md`](profiles/cuda-imdp-sparse-n100000-nnz10-a1.md) | `bellman` | 6.07 ms | 2.96 ms | 19% | 5 µs | same pattern for the sparse kernel |
| same | `solve_rvi` (94 it.) | 5.92 ms | 2.96 ms | 49% | 23.1 ms total | ≈ 3 ms host wait per iteration |
| [`cuda-fimdp-dense-v2-d50-a1-omax.md`](profiles/cuda-fimdp-dense-v2-d50-a1-omax.md) | `bellman` | 6.35 ms | 3.15 ms | 15% | 10 µs | same pattern for the factored kernel |
| same | `solve_rvi` (88 it.) | 6.08 ms | 3.15 ms | 51% | 26.1 ms total | JET: 2 runtime dispatches of `step!` (abstract `CuFactoredOMaxWorkspace`), once per iteration |
| [`cuda-real-multiObj_robotIMDP.md`](profiles/cuda-real-multiObj_robotIMDP.md) | `bellman` | 62 µs | 27 µs | 0.2% | 5 µs | small kernel: no floor |
| same | `solve_rvi` (83 it.) | 89 µs | 23 µs | 15% | — | per iteration ≈ 23 µs kernel + 11 µs D→H copy + host overhead; no floor |
| [`cuda-cs-imdp-sparse-n10000-nnz100-a4.md`](profiles/cuda-cs-imdp-sparse-n10000-nnz100-a4.md) | `solve_cs_stationary` (67 it.) | 5.98 ms | 2.29 ms | 36% | 9.8 ms total | floor also with the strategy cache; `bellman_cs` one call 6.13 ms (stationary) / 5.96 ms (time-varying) |

Takeaways:

1. **Host synchronisation, not the kernels, sets the time of mid-size and large CUDA calls.** For every case whose Bellman
   kernel takes 2.3–3.2 ms, a call or VI iteration takes 5.9–6.1 ms. The extra ≈ 3 ms is not in any CUDA API call that the
   traces list: in the solve traces the listed calls add up to the header's host-API total (e.g. 16.6 of 16.8 ms for dense
   n = 4000), `cuStreamSynchronize` averages 0.15–0.30 ms per iteration and all host API calls are 3–6% of the trace. The
   single-call `bellman` traces are different: their headers report 4.27–7.66 ms "calling CUDA APIs" (29–37% of a
   15–21 ms trace) while the listed calls add up to only 0.06–0.17 ms (`cuLaunchKernelEx`, `cuStreamSynchronize` 5–10 µs).
   The unlisted ≈ 4 ms appears equally in the real-model trace, which has no floor (4.39 ms of 0.06 ms listed), so it is
   attributed by the profiler summary to no call and does not explain the floor; resolving it needs a timeline
   (Nsight Systems, § 9). Neither is the floor in other kernels (residual reduction, copies, `scal_kernel`, broadcasts
   < 1% of GPU time). It is host time between kernel end and
   the return of the CUDA.jl synchronisation (the timed call synchronises, and every VI iteration copies the residual to the
   host). The real model (kernel ≈ 25 µs) shows no floor (89 µs per iteration), and the baseline shows the floor for kernels
   of ≥ 0.29 ms (dense n = 1000 a = 1 Float64, minimum 0.29 ms, median 5.94 ms) but not for dense n = 1000 Float32 (60 µs) —
   hypothesis H5 (§ 7): the CUDA.jl wait mode after a short busy-wait (conditional on the timing-method check, § 9 [19]). Removing it would roughly halve these solves
   (kernel share 36–51%).
2. **Kernel cost**: dense n = 4000 a = 1 2.55 ms (16 M probability entries), sparse n = 10⁵
   k = 10 2.96 ms, fIMDP v2 d = 50 3.15 ms (Float64; Float32 medians in § 3).
3. **Allocations**: steady-state `bellman!` allocates 1.8–5.4 KB per call on the host (launch configuration, `adapt`); not
   zero, but negligible against the floor.
4. JET: 0 reports for all entries except fIMDP `solve_rvi` (above).

**CUDA cases that cannot run** (registry rows of the CPU suite without a CUDA measurement, `results/baseline-20fc03b-cpu-t1.json`
vs `results/baseline-20fc03b-cuda.json`):

| cases | entries | reason | Finding |
|---|---|---|---|
| all 14 IMDP cases (dense and sparse), Float64 and Float32 | `solve_ivi` (28 entries, recorded `unsupported`) | `IntervalValueIteration` throws on CuArrays (scalar indexing in `max_initial_gap`) | B-2 |
| `fimdp-sparse-v2-d50-k10-a{1,4}-omax`, `fimdp-sparse-v3-d20-k5-a{1,4}-omax` | all | CUDA factored O-max returns zeros for sparse marginals; one solve hung 3 287 s | B-3 |
| `fimdp-dense-v2-d10-a1-mccormick`, `fimdp-sparse-v2-d10-k4-a{1,4}-{mccormick,vertex}`, `fimdp-sparse-v3-d10-k3-a1-{mccormick,vertex}` | all | no CUDA workspace for `LPMcCormickRelaxation` / `VertexEnumeration` (`ext/cuda/workspace.jl` defines `OMaximization` only) | B-4 "CUDA coverage gaps" (formerly C-1) |
| `product-imdp-{dense-n1000,sparse-n1000-nnz10,sparse-n10000-nnz10}-a{1,4}-dfa4` | all | no CUDA path for product processes / DFA specifications in `ext/` | B-4 "CUDA coverage gaps" (formerly C-1) |

Float32 is measured for the IMDP and fIMDP O-max cases only (as § Benchmark Suite requires); control synthesis and the real
model are Float64 only.

## 7. Ranked hypotheses (by expected gain)

Each entry: target cases — measurement (with its file under `benchmark/results/` or `benchmark/profiles/`) — proposed
change — predicted effect — phase (and the spec file that tests it). None of these is implemented; each must be accepted
or rejected by the evidence protocol (≥ 3 interleaved A/B rounds, `benchmark/ab.jl`).

**Prerequisites that apply to several entries** (details in § 9):

* **Re-baseline (all CPU entries H1–H4, H6–H9).** The stored CPU baselines, noisefix, scaling/sizes and CUDA files were
  recorded at `91bc0c8` with an uncommitted harness, and the 0d spot-check against the CPU baseline failed
  systematically (§ 9, carry-over item 8). The A side of every Phase 1–4 comparison must therefore be measured with the
  committed harness on the merge base (`ab.jl` measures both refs in the same harness); the predicted factors below are
  relative to the stored files and are to be restated against the re-measured base in the `Na-prepare` phase plan.
  The first is `1a-prepare` (before any Phase 1 A/B work).
* **Scaling evidence (H2, H8)** rests on single-round thread sweeps in a switching clock state; the sparse k = 10
  t = 12/14 values are not used (item 9), roofs are an upper bound (item 10), and t = 16 profiles are mostly idle time
  (item 18). `2a-prepare` re-measures these entries (step 2, noise check at 4/8/16 threads) before `2b.1`/`2b.2`.
* **CUDA timing method (H5)** — H5's prediction depends on carry-over item 19: the ≈ 6 ms floor was measured only with
  the host wall clock around a call ending in `CUDA.synchronize()`, and the entries are bimodal across processes
  (item 11). `3a-prepare` steps 7–9 validate the timing method and restate or drop H5 before `3b.1` runs.

1. **Type-stable ordering in the sparse and factored O-max sort (H1).** *Cases:* all sparse IMDP, product (sparse), real
   model, all fIMDP O-max. *Measurement:* dynamic `Base.Order._by(by::Function, …)` self time is 67% of samples for the
   real model (`profiles/real-multiObj_robotIMDP.md`, 7043 / 10460), 50% for `product-imdp-sparse-n10000-nnz10-a4-dfa4`
   (`profiles/product-imdp-sparse-n10000-nnz10-a4-dfa4.md`), 58% for `fimdp-sparse-v3-d20-k5-a1-omax`
   (`profiles/fimdp-sparse-v3-d20-k5-a1-omax.md`) and 8% at k = 100 (`profiles/imdp-sparse-n100000-nnz100-a1.md`);
   every sparse column allocates 64 B (`SubArray` + keyword `NamedTuple`, 6.4 MB per call at 10⁵ columns, § 5) and a
   sparse IMDP solve allocates 0.05–3.72 GB (`results/baseline-20fc03b-cpu-t1.json`, 16 Float64 `solve_rvi`/`solve_ivi` entries). *Change:* build the ordering once per
   call with a concrete type (dispatch on `upper_bound` via `Val`/two methods, `Base.Order.By(first)` / `ReverseOrdering`),
   call the positional `sort!(v, alg, order)` form with the preallocated scratch, no keyword `NamedTuple`, no per-column
   `SubArray` allocation. Same stable ordering → identical results. *Prediction:* 2–3× on k ≤ 10 cases and the real model,
   1.1–1.3× at k = 100, zero steady-state allocations. *Phase 1* (IMDP/product, `1b.1-h1-sort-ordering.md`) and *Phase 4*
   (factored `orthogonal_inner_bellman!`, `4b.3-h1-factored-ordering.md`). Depends on the re-baseline (item 8).
2. **Use the E/LP-E cores proportionally (H2).** *Cases:* every threaded case at t ≥ 8. *Measurement:* t = 16 slower than
   t = 14 for 3 of 4 strong-scaling cases (dense n = 4000 a = 1: 9.75 vs 7.75 ms; a = 4: 41.95 vs 40.96 ms;
   `results/scaling-20fc03b-cpu-t16.json` vs `-t14.json`); efficiency 40–58% at t = 16 vs 76–98% at t ≤ 6
   (`results/scaling-roofline-20fc03b.md`); 59–83% idle `wait()` samples in the t = 16 profiles (§ 5, e.g.
   `profiles/imdp-dense-n4000-a4.md`). *Change:* replace the static equal chunking of `@threadstid` by dynamic chunked
   scheduling (e.g. `:greedy` or an atomic chunk counter, chunk ≈ 64–256 states) as a new threaded workspace/
   `_bellman_helper!` method. *Prediction:* t = 16 ≥ t = 14 throughput, 1.2–2.5× at t = 16, no change at t ≤ 6.
   *Phase 2* (`2b.1-h2-dynamic-scheduling.md`). Depends on items 8, 9, 10 and 18 (re-measurement in one clock state).
3. **Rebuild-free McCormick LP (H3).** *Cases:* `fimdp-*-mccormick`. *Measurement:* HiGHS 80% of samples incl.
   `Highs_create`/`destroy`/`addRow`; 411 000 allocations and 21.6 MB per `bellman!`
   (`profiles/fimdp-sparse-v2-d10-k4-a1-mccormick.md`). *Change:* build the JuMP/HiGHS model once per support pattern and
   only update bounds/objective coefficients (`set_normalized_coefficient`, `set_lower_bound`) between state–action
   pairs. Same LP → same values. *Prediction:* 3–5×. *Phase 4* (`4b.2-h3-mccormick-lp-reuse.md`). Depends on item 8.
4. **Vertex enumeration over the support only (H4).** *Cases:* `fimdp-*-vertex`. *Measurement:* 36–38% of samples in the
   products of the vertex sum (`profiles/fimdp-sparse-v2-d10-k4-a1-vertex.md`, `profiles/fimdp-sparse-v3-d10-k3-a1-vertex.md`);
   the sum runs over the full dense target product (`CartesianIndices(num_target.(…))`) although only the support
   carries mass — 10³ = 1000 target tuples vs 3³ = 27 support tuples for v3-d10-k3 (case parameters, `cases/fimdp.jl`).
   *Change:* iterate the support product. Zero terms are dropped, so only the summation order changes (within
   tolerance). *Prediction:* 5–30× on sparse marginals, unchanged on dense ones. *Phase 4* (`4b.1-h4-vertex-support.md`).
   Depends on item 8.
5. **CUDA host synchronisation (H5).** *Cases:* all CUDA solves and `bellman!` whose kernel takes ≥ 0.29 ms.
   *Measurement:* ≈ 6 ms floor per synchronised call independent of size (dense n = 1000 a = 1 Float64 `bellman`: median
   5.94 ms, minimum 0.29 ms, `results/baseline-20fc03b-cuda.json`; minima 0.29–3.3 ms, § 3); solves ≈ 6 ms × iterations
   (dense n = 1000 a = 1: 470 ms / 81 iterations); in the traces a 2.55 ms kernel takes 5.92 ms per call
   (`profiles/cuda-imdp-dense-n4000-a1.md`), kernel share 36–51% of the solve traces (§ 6.3). *Change:* avoid a blocking
   host round-trip per VI iteration (compute the termination check on the device and transfer every k iterations, or use a
   spin-wait/stream-ordered check); investigate the CUDA.jl synchronisation mode. *Prediction:* ≈ 2× for solves whose
   kernel takes 2–3 ms, 5–20× for models whose kernel takes < 1 ms. **The prediction depends on carry-over item 19** (the
   floor may be (partly) an artefact of CUDA.jl's non-blocking, yielding synchronisation and of host wall-clock timing
   rather than of the package) and on item 11 (bimodal entries); `3a-prepare` steps 7 and 9 restate it in event time and
   host time, or revise/drop it. *Phase 3* (`3b.1-h5-host-sync.md`). Also depends on item 8 (CUDA baselines from `91bc0c8`).
6. **Dense gap walk (H6).** *Cases:* dense IMDP, product (dense), control synthesis (dense). *Measurement:* 79–81% of
   samples in `gap_value` (42% at `min(budget, gap[i])`, `profiles/imdp-dense-n1000-a4.md`,
   `profiles/imdp-dense-n4000-a4.md`); 3.30–4.89 ns/nnz, only 26–28% of the 1-thread DRAM roof
   (`results/sizes-20fc03b-cpu-t1.json`, `results/stream-t1.json`, § 6.2). *Change:* make the gather cheaper: e.g. walk the
   shared permutation on a gap column that was just streamed into cache by the `dot` pass (fuse `dot` and a prefetching
   pass), and try SIMD-friendly blocking of the budget accumulation (prefix sums per block, then a scalar finish in the
   block where the budget runs out). *Prediction:* 1.3–2× at 1 thread for n ≥ 1000; smaller at t = 16 where it is
   memory-bound. *Phase 1* (`1b.3-h6-dense-gap-walk.md`). Depends on item 8; the control-synthesis `bellman_cs` check has no
   stored reference until `4a-prepare` step 6 (item 13).
7. **Sparse gather/tuple construction (H7).** *Cases:* sparse k = 100. *Measurement:* 25% of samples in `setindex!`
   building `(V[j], gap)` tuples (`profiles/imdp-sparse-n10000-nnz100-a4.md`, `profiles/imdp-sparse-n100000-nnz100-a1.md`).
   *Change:* sort indices by a precomputed global rank of `V` (one `sortperm` per call, as the dense path does) instead of
   copying values into tuples; partial selection up to the budget. *Prediction:* 1.2–1.5× for k = 100. *Phase 1*
   (`1b.2-h7-sparse-gather.md`). Depends on item 8.
8. **Threaded-workspace threshold (H8).** *Cases:* small models (n = 100, real model). *Measurement:* `imdp-dense-n100-a4`
   83% idle `wait()` samples (87% with `enq_work`) at t = 16 (`profiles/imdp-dense-n100-a4.md`) and 36.2 µs vs 19.4 µs at t = 8; the threaded path
   allocates 82 objects / 7.1 KB per call (`results/baseline-20fc03b-cpu-t16.json` vs `-t8.json`). *Change:* select the
   threaded workspace by work (columns × support) instead of `num_sets > 10`, with the constant set from a measured sweep.
   *Prediction:* removes the 1.5–2× slowdown of small models at high thread counts. *Phase 2*
   (`2b.2-h8-threaded-threshold.md`). Depends on items 8 and 17 (CLOCK flags at t ≥ 8).
9. **fIMDP O-max tuple/expectation overhead (H9).** *Cases:* `fimdp-*-omax`. *Measurement:* 255 000 allocations
   (8.2 MB) per call for v2-d50 (`profiles/fimdp-dense-v2-d50-a1-omax.md`), `setindex!` 7–13%
   (`profiles/fimdp-sparse-v3-d20-k5-a1-omax.md` / `fimdp-dense-v2-d50-a1-omax.md`). *Change:* after H1, remove the
   remaining per-state temporaries (`ssize[2:end]`, `support.(…)` tuples). *Prediction:* 1.2–1.5× on top of H1.
   *Phase 4* (`4b.4-h9-fimdp-omax-temporaries.md`). Depends on item 8.
10. **VI loop (H10, low).** *Measurement:* loop overhead ≤ 3% of a solve at t = 1 (§ 3, `results/baseline-20fc03b-cpu-t1.json`).
    No action and no spec unless a later phase makes `bellman!` ≥ 10× faster.

## 8. Findings

Numbered per the Findings policy (`B-` correctness bug, `I-` interface change, `S-` semantic change, `T-` trade-off).
Each names the sub-phase that handles it.

* **B-1 — stationary strategy cache keeps the previous action only for states whose index ≤ number of actions.**
  `extract_strategy!(::StationaryStrategyCache, …)` (`src/strategy_cache.jl`) tests `jₛ ∉ available_actions`, i.e. the
  *state* index against the *action* `CartesianIndices`, instead of the cached action. For every state with index > number
  of actions the cache is reset each iteration and ties are broken towards the lowest action index. Reproduction (6 states,
  4 actions; states 3 and 6 identical: action 2 goes to the goal, actions 1/3/4 self-loop; `InfiniteTimeReachability([1])`,
  Pessimistic/Maximize): synthesised strategy `[(1,), (1,), (2,), (1,), (1,), (1,)]` — state 3 keeps the goal action, state 6
  switches to a self-loop. Policy evaluation of the synthesised strategy gives value 0 for state 6 although the reported
  value is 1 (the returned stationary strategy is not optimal). Not fixed in Phase 0 (Phase 0 may not touch `src/`).
  **Fixed** in commit `1fc44d3` (standalone fix of `4f.1-b1-strategy-cache.md`, GitHub issue #119, Lean Finding F3): the
  guard now tests the cached action, `CartesianIndex(s) ∉ available_actions` with `s = strategy_cache.strategy[jₛ]`.
  Regression test items: `test/base/synthesis.jl`, "base/synthesis: stationary strategy cache, …" (this reproduction,
  the 3-state/2-action F3 case for both satisfaction modes, and a Minimize case); the first two fail on the merge base
  and pass with the fix. *Regenerated references* (CPU, Float64; from the fixed code, reason: B-1 may change the
  synthesised strategy of tied states): `reference/cpu-Float64/cs-imdp-dense-n1000-a4__solve_cs_stationary.*`,
  `cs-imdp-sparse-n10000-nnz100-a4__solve_cs_stationary.*` and `real-multiObj_robotIMDP__solve_cs_stationary.*`
  (`.values.f64`, `.strategy.i32`, `index.json` entries). Result: all six files are byte-identical to the previous
  references (‖ΔV‖∞ = 0, 0 strategy mismatches, same iteration counts 78 / 67 / 83): these random models have no
  ties, so no entry changed. The CUDA references were not regenerated: the CUDA kernels select actions in
  `ext/cuda/strategy.jl` (`extract_strategy_warp!`), which has no such guard and is unchanged; the CUDA check of the
  three entries (Float64) passes with ‖ΔV‖∞ = 0 and 0 mismatches.
* **B-2 — `IntervalValueIteration` fails on CUDA models.** `max_initial_gap(V_lower, V_upper, ::AllStates)`
  (`src/interval_value_iteration.jl`) indexes the CuArrays element by element → "Scalar indexing is disallowed". The CUDA
  suite records `solve_ivi` as `unsupported` (28 entries) through a hard-coded skip in `benchmark/run.jl`, so the failure
  was observed once and not re-measured per entry (item 12) → `3f.1-b2-ivi-cuda.md`.
* **B-3 — CUDA factored O-max returns zeros for sparse marginals.** For a 2-variable fIMDP with 3 non-zeros per marginal
  column, `bellman` on CUDA returns all zeros (max |CPU − CUDA| = 0.68; dense marginals agree to 2e-16), so RVI stops after
  1 iteration (CPU: 667). In the first CUDA run one `solve` sample of `fimdp-sparse-v3-d20-k5-a4-omax` (Float64) also took
  3 287 s. Sparse-marginal fIMDP cases are excluded from the CUDA suite → `3f.2-b3-cuda-fimdp-sparse.md`.
* **B-4 — CUDA coverage gaps (formerly C-1).** Classified `B` (suspected defect, unverified): the CUDA extension implements
  only O-max Bellman workspaces (`ext/cuda/workspace.jl`: dense and sparse IMDP, factored O-max). McCormick relaxation and
  vertex enumeration (7 fIMDP cases) and product processes with DFA specifications (6 cases) have no CUDA path, so these
  13 case-matrix rows have no CUDA baseline (§ 6.3 table). Together with B-2 (IVI) and B-3 (sparse-marginal fIMDP) this is
  the complete list of CUDA rows that cannot run. The gap is asserted from registry exclusions (`eltypes_cuda = DataType[]`),
  not measured: whether these calls throw a clear error, throw an unclear one, silently fall back to the CPU, hang or return
  wrong values on CUDA inputs is unknown; the last two would be correctness bugs (item 12) →
  `3f.3-c1-cuda-coverage.md` (measures first, then makes the behaviour explicit).
* No `I-`, `S-` or `T-` findings in Phase 0 (no optimisation was made).

## 9. Limitations

Numbers in brackets are the carry-over items of `0h-hypotheses-close.md`; → names the sub-phase that handles the item.

**Scope of the results**

* Optimised code may differ from the baseline in the last floating-point bits (different summation/reduction order, e.g.
  SIMD blocking or dropped zero terms); the correctness check allows the spec's tolerances for this. The Lean proofs are at
  abstract scope (exact arithmetic) and are not affected; they say nothing about Julia floating point or GPU execution.
* Absolute times are for a power-capped laptop (§ 1.1); thread placement is fixed by compact pinning, so t = 8/16 always
  include E/LP-E cores.
* Numbers without a stored result file (stated here so that they are not mistaken for traceable measurements): the
  discarded first CPU pass of § 1.1 (summary only), the 0g QE spot-check of § 3 (0.193 ms vs 6.05 ms, scratch run), the
  0f QE observation of item [9] (×1.6 at t = 8) and the reproductions of Findings B-1–B-3 (§ 8, interactive sessions).
  Every other number cites a file under `benchmark/results/` or `benchmark/profiles/`.
* JET's `target_modules = (IntervalMDP,)` filter hides the dynamic dispatch inside `Base.sort!` (§ 5); "0 JET reports" does
  not mean type-stable hot loops. `Profile.Allocs` and the self-time profiles are the evidence for H1.

**Measurement validity (group B)**

* [8] **Stored baselines are from an uncommitted harness.** The CPU baselines (§ 3), noisefix files (§ 4), scaling/sizes
  files (§ 6) and CUDA baselines (§ 3, § 4, § 6.3) were recorded at `91bc0c8` with an uncommitted benchmark harness
  (src/ext equal to `20fc03b`). The 0d spot-check against the CPU baseline failed systematically (robot `bellman` ×1.186,
  product `bellman` ×1.152) with sample counts very different from the committed harness. Every Phase 1–4 A/B measures both
  sides with the committed harness; re-baseline before Phase 1 A/B work → `1a-prepare` (first prepare sub-phase; no step
  names it yet, so its Dev adds it to the phase plan / step 2 noise run). Recorded in § 7 for H1–H9.
* [9] **Sparse k = 10 superlinear strong scaling** at t = 12/14 (×15.05/×17.57, efficiency 125%,
  `results/scaling-20fc03b-cpu-t12.json` / `-t14.json`) coincides with the 557 µs clock state; 0f QE saw sparse k = 10
  ×1.6 faster in that state at t = 8. Not evidence; re-measure in one clock state → Phase 2 (`2a-prepare` step 2 noise
  check), before H2/H8 use it. Open until then.
* [10] **Roofs are a maximum over clock states.** The § 6 roofs (`results/stream-t*.json`) take the max over 3 rounds in
  different clock states; single-round in-cache roofs vary ≈ ×2.2 between states, so every "% of roof" (e.g. 26–28% of
  the 1-thread DRAM roof for the dense gap walk) is a lower bound. Per-clock-state roofs would be better; open, to be
  revisited in Phase 2 (`2a-prepare`) where the memory-bound classification matters for H2.
* [11] **CUDA noise is not fixed.** 47 / 128 CUDA entries spread > 5% over baseline / rerun1 / rerun2 (§ 4), some flipping
  between kernel speed and the ≈ 6 ms floor (bimodal across processes, § 3); the floor process got only 10–12 samples vs
  311. → noise check in `3a-prepare` step 2; the floor itself is H5 (`3b.1-h5-host-sync.md`).
* [12] **CUDA "cannot run" cases are asserted, not measured** (B-4: 7 McCormick/vertex and 6 product/DFA cases from registry
  exclusions; B-2: 28 `solve_ivi` entries from a hard-coded skip in `benchmark/run.jl`). Whether they throw or fall back to
  the CPU is unknown. → `3f.3-c1-cuda-coverage.md` (B-4, formerly C-1); B-2 → `3f.1-b2-ivi-cuda.md`.
* [13] **`bellman_cs` has no stored reference.** The control-synthesis profile pseudo-entry is checked against the same
  kernel with the default cache; the older t = 1 profile sections (from `91bc0c8`) have no inline correctness line. A
  registry `bellman` entry for `cs-*` cases is needed → `4a-prepare` step 6.
* [14] **72 CPU entries are too noisy for single-pair evidence** (§ 4), and a single a/b pair spread is a lower bound on
  process-to-process noise. → noise check (≥ 3 separate processes) in step 2 of every `Na-prepare`.
* [19] **CUDA timing method.** CUDA times are host wall-clock times around a call that ends in `CUDA.synchronize()`; no CUDA
  event timing and no comparison with blocking synchronisation was made. The size-independent ≈ 6 ms floor, the bimodal
  entries and minima of 0.29–3.3 ms suggest the floor may come (partly) from CUDA.jl's non-blocking, yielding
  synchronisation rather than from the package. H5's prediction depends on this (§ 7). → `3a-prepare` steps 7 and 9.

**Benchmark tooling (group C)**

* [15] `compare.jl` gives speedup/regression verdicts from a single A/B round without warning; the Evidence Protocol needs
  ≥ 3 interleaved rounds. → `benchmark/ab.jl` (step 4 of the first prepare sub-phase) and a round-count warning in
  `3a-prepare` step 6.
* [16] `compare.jl`'s CLOCK verdict uses only the host CPU probe: a ×30 GPU floor flip was labelled CLOCK. CUDA comparisons
  need a GPU-aware check. → `3a-prepare` step 6.
* [17] `lib/clock.jl` takes the run-start reference unloaded (so nearly every t = 8/16 entry is flagged CLOCK) and, at t = 1,
  while the core still boosts (≈ 197 µs vs 436 µs; false CLOCK flag on `scaling-20fc03b-cpu-t1.json`, § 6). → step 5 of
  every `Na-prepare` (whichever runs first fixes it).
* [18] **t = 16 CPU profiles are dominated by idle `wait()`** (59–80% `wait()` self-time samples, 83% for `imdp-dense-n100-a4` or 87% with `enq_work`, § 5); a
  busy-only or per-thread view is needed. Open; no spec names it — to be added by `2a-prepare` when it profiles the
  threaded cases for H2/H8.
* [20] **No kernel-level CUDA analysis.** CUDA profiles are `CUDA.@profile` trace summaries only (no Nsight Systems timeline,
  no NVTX ranges, no Nsight Compute occupancy / achieved bandwidth / registers / limiter), so there is no kernel-level CUDA
  counterpart of the § 6 roofline, and the ≈ 4 ms of host-API time that the single-call traces do not attribute to any
  call (§ 6.3) is unexplained. `nsys` and `ncu` are installed. → `3a-prepare` step 8.
* **NVML unavailable** (moved here from § 8 "Environment"): `nvidia-smi` fails with a driver/library version mismatch
  (kernel module 610.57.04 vs NVML 615.71) while CUDA.jl works, so no GPU clock or power data are recorded in the CUDA
  files and the CLOCK flag of CUDA entries refers to the host CPU only (see [16]).

## 10. Phase 1 plan

Phase 1 (single-threaded CPU) is prepared by sub-phase `1a` on the merge base `bcbf0df` (`git merge-base origin/main
HEAD`; `src/` and `ext/` unchanged). The plan follows the spec files of the phase; the operator changes it by editing,
adding or renumbering those files.

### 10.1 Experiments

| Sub-phase | Spec | Hypothesis | Phase 0 measurement (§ 7 entry; § 3–6 source) | Target cases (entries) | Status |
|---|---|---|---|---|---|
| `1b.1` | `1b.1-h1-sort-ordering.md` | H1 — type-stable ordering in the sparse O-max sort (IMDP/product) | § 7 item 1, § 5: dynamic `Base.Order._by` self time 67% of samples for the real model (`profiles/real-multiObj_robotIMDP.md`), 50% for `profiles/product-imdp-sparse-n10000-nnz10-a4-dfa4.md`, 8% at k = 100 (`profiles/imdp-sparse-n100000-nnz100-a1.md`); 64 B per sparse column, sparse solves allocate 0.05–3.72 GB (`results/baseline-20fc03b-cpu-t1.json`) | `imdp-sparse-n10000-nnz10-a{1,4}`, `imdp-sparse-n100000-nnz10-a{1,4}`, `product-imdp-sparse-n1000-nnz10-a{1,4}-dfa4`, `product-imdp-sparse-n10000-nnz10-a{1,4}-dfa4`, `real-multiObj_robotIMDP` (`bellman`, `solve_rvi`; `solve_dfa` for product); secondary `imdp-sparse-*-nnz100-*` | done — accepted (§ 12.1) |
| `1b.2` | `1b.2-h7-sparse-gather.md` | H7 — sparse gather / tuple construction | § 7 item 7, § 5: 25–26% of samples (self time) in `setindex!` building `(V[j], gap)` tuples (`profiles/imdp-sparse-n10000-nnz100-a4.md`, `profiles/imdp-sparse-n100000-nnz100-a1.md`) | `imdp-sparse-n10000-nnz100-a{1,4}`, `imdp-sparse-n100000-nnz100-a{1,4}`, `cs-imdp-sparse-n10000-nnz100-a4` (`bellman`, `solve_rvi`, `solve_cs_*`) | done — rejected (§ 12.2) |
| `1b.3` | `1b.3-h6-dense-gap-walk.md` | H6 — dense gap walk | § 7 item 6, § 5 and § 6.2: 79–81% of samples in `gap_value` (`profiles/imdp-dense-n1000-a4.md`, `profiles/imdp-dense-n4000-a4.md`); 3.30–4.89 ns/nnz, 26–28% of the 1-thread DRAM roof (`results/sizes-20fc03b-cpu-t1.json`, `results/stream-t1.json`) | `imdp-dense-n1000-a{1,4}`, `imdp-dense-n4000-a{1,4}`, `product-imdp-dense-n1000-a{1,4}-dfa4`, `cs-imdp-dense-n1000-a4` (`bellman`, `solve_rvi`, `solve_dfa`, `solve_cs_*`) | done — accepted (§ 12.3) |
| `1c` | `1c-close.md` | Close of Phase 1 — no optimisation; full CPU matrix, merge base `bcbf0df` vs phase head `004c270`, interleaved, 1 and 16 threads; allocations, JET, formatter, Lean, `docs/src/developer.md`, Findings | — | all 40 cases, 131 entries (`workspace`, `bellman`, `solve_*`) | done — phase summary (§ 13); T-1 (1c) accepted by the operator 2026-12-04, factored path deferred to `4b.3` |

The predicted factors in § 7 are relative to the stored Phase 0 files, which were recorded with an uncommitted harness
(§ 7 "Re-baseline", carry-over item 8). Each `1b.k` measures its A side on the commit before it with `benchmark/ab.jl`
(same harness on both sides), so no stored median is used as a baseline.

**Evidence rule (§ 10.2, noise-bound policy).** A `1b.k` result counts only for entries whose A-side (merge-base) spread
over the experiment's own `ab.jl` rounds is ≤ 5% and only if no round logged a `NOT settled` clock reference; otherwise
the experiment re-runs in a steadier session or reports the entry as UNAVAILABLE. The `ab.jl` summary flags both.

Equivalence tests for these paths: `test/base/perf_equivalence.jl` (CPU; dense and sparse IMDP O-max `bellman!` in all
four `upper_bound`/`maximize` modes with the default, single-threaded and threaded workspaces constructed directly,
product IMDP × DFA, control synthesis with stationary and time-varying strategies, RVI/IVI solves, the real robot model)
and `test/cuda/perf_equivalence.jl` (`:cuda`; the same models without product and IVI, Float64 and Float32). Reference
values are computed on `bcbf0df` and embedded in the test file.

### 10.2 Noise check on the merge base

**Measurement environment.** From 1a on, the reference environment for timed runs is the **Performance** power
profile (operator decision, 2026-10-20): ACPI `platform_profile` `performance`, EPP `performance` on every CPU (checked
on CPUs 0, 3, 6, 10, 14 before the runs and on 0 and 7 before every run), governor `performance` (`intel_pstate`, turbo
on), AC online, `/sys/fs/cgroup/cpuset.cpus.isolated` empty (all 16 CPUs usable, compact pinning thread *i* → CPU *i − 1*),
`intel_lpmd` active but in LPMD_OFF, which the Performance profile selects. Load averages (1 / 5 / 15 min) as logged in
`benchmark/results/logs/1a-noise-env.log` (local) at the start of each run: t1 r1 6.26 / 2.72 / 1.81 (10:57:51 UTC,
directly after the § 10.3 clock runs of 10:54–10:57), t16 r1 1.06 / 1.14 / 1.32 (11:14:12), t1 r2 6.32 / 3.31 / 2.10
(11:15:58), t16 r2 1.09 / 1.14 / 1.39 (11:32:48), t1 r3 8.42 / 3.87 / 2.36 (11:34:56), t16 r3 1.12 / 1.16 / 1.45
(11:52:10); the high 1-minute values at the t1 starts are the load of the preceding run (clock runs or a 16-thread
run). The result files record `cpu.loadavg_at_start` as well (t1 r1: 5.84 / 2.69 / 1.80 at 10:57:58 UTC). No other
Julia or VS Code process (top processes: firefox, htop, gnome-shell at ≤ 4.4% CPU). Julia 1.13.1, base sha `bcbf0df`.
Earlier on the same day the host was in the `balanced` profile with `intel_lpmd` low-power mode active (P-cores 0–5
isolated, EPP switching between `balance_power`, `64` and `balance_performance`, clock probes ranging over 285–447 µs);
no data from that state is used. The Phase 0 timings (§ 1, § 3–6) were recorded under platform profile `balanced` with
EPP `balance_performance`, so their absolute numbers are not comparable with the 1a files; they are re-measured under
the Performance profile after 1a, in a separate follow-up that is not part of 1a. Every Phase 1 claim comes from
interleaved `ab.jl` rounds measured in one session, not from stored medians.

**Harness.** The `1a` harness changes were uncommitted during the measurements (working tree on `bcbf0df`; the
environment block of every result file lists the dirty files). SHA-256 of the harness files used for the 1a
measurements (the measurement hashes; files changed after the measurements are listed below the table with their
current hashes):

| file | sha256 |
|---|---|
| `benchmark/run.jl` | `bc915b9fdbbdf7d12d1f71d988b313027a83eb0bd11f3d56ecfe02671d28e77b` (unchanged from `bcbf0df`) |
| `benchmark/lib/clock.jl` | `c8aa01a72da424f2e77e84b7f3d23983bbc3415d9a16ef94feec18d05a58efd3` (1a fix) |
| `benchmark/lib/environment.jl` | `192f10d8a2a0409c50c9b616e5f106934eaa48ad453f461be8af23146b7362e5` (unchanged) |
| `benchmark/lib/measure.jl` | `e458ee53999340efcb5e2451815f0daa505bfb1c25e898f1f310b7aee6654956` (unchanged) |
| `benchmark/lib/reference.jl` | `bcb49314f49fca270580ef4c6bca83075fae66bbb4d97355ca82577637d12f4f` (unchanged) |
| `benchmark/ab.jl` | `6b8028672d6d965c74ff9db94eb7a5fd485ba4776426404fb0f11bd826f47016` (new) |
| `benchmark/compare.jl` | `7a53ab2dbbb3ad2a90b788feada14d923c6d57d0bb012ec10659dd13abb7b156` (unchanged) |
| `benchmark/cases/fimdp.jl` | `72755483a2ed893b998e52166b454bdb8eeaf65a1f28e3b39d06dccb2413f303` (unchanged) |
| `benchmark/cases/generators.jl` | `5e866e4718b56974a76e790f9c53dd8aa5429ba53f3e021b23c1f4c75f6cdab7` (unchanged) |
| `benchmark/cases/imdp.jl` | `505632deae21bbd343f18f7883c4e4f9b816f9effc946239d4594abc0dfda7f3` (unchanged) |
| `benchmark/cases/product.jl` | `969a38b1b7d1d97c39224eb5075a6940dc32417312136fec90c1205c68d992ff` (unchanged) |
| `benchmark/cases/real.jl` | `495b7f5e74734fa75381bfbad8c5f7093a8c01bfd7f0447f22afbdff60ad130c` (unchanged) |
| `benchmark/cases/registry.jl` | `0f068874a06a019584d5a5c9472b5359762b429d8c2ca5ddc6109fce73337a95` (1a noise fix) |
| `benchmark/cases/synthesis.jl` | `529420503535ad820f1a0d49e4a47015ea6165024d81def350f168bae13a9402` (unchanged) |

Changed after the measurements in cycle 2 (flag/summary only, timing procedure unchanged); current SHA-256, which the
committed files must match:

| file | sha256 now | change after the measurements |
|---|---|---|
| `benchmark/lib/clock.jl` | `d6bdbbf453ce582b4d2189593971744adf8752c3071c5d6c849568b421b10271` | `NOT settled` flag and warning when the 9 reference probes range > 2%; reference value and timing procedure unchanged (measurement hash `c8aa01a7…` above) |
| `benchmark/ab.jl` | `b6330da30093b0fc0d961281d3854884a20fd830a0ee0c436778e4967a4e8baa` | writes `<label>-spread-A.json`/`-B.json` and appends the "Evidence check" section to the summary; run order and commands unchanged (measurement hash `6b802867…` above) |
| `benchmark/cases/registry.jl` | `45a02d278f2aad32f8386c17b33bfff93beb70ea20e4ed234bcb410fd06a60a0` | comment above `NOISE_BUDGET_SCALE` only; the scale and the budgets are unchanged (measurement hash `0f068874…` above) |

Differences during the session: the first noise set (`1a-noise-t{1,16}-r{1,2,3}.json`) ran with the unchanged
`registry.jl` of `bcbf0df` (sha256 `ba297d7918676105cc1ef4634dec7b3699b367f5322161c1002643ec5004a67c`); the noise-fix set
(`1a-noise-fix-*.json`) and the `ab.jl` demonstration (§ 10.4) ran with the final `registry.jl`; after the demonstration
only the default `--out-dir` of `ab.jl` changed (to the gitignored `benchmark/results/logs/ab/`).

**Cases and entries.** All 23 cases matching `^(imdp-|product-imdp-|cs-imdp-|real-multiObj_robotIMDP)` in the `full`
suite. At 1 thread: `bellman` and `solve_rvi`, plus `solve_dfa` for the 6 product cases, `solve_cs_stationary` /
`solve_cs_timevarying` for the 2 `cs-imdp-*` cases and `solve_cs_stationary` for the real model (47 entries). At 16
threads: `bellman` (21 entries; the `cs-imdp-*` cases have none). **Accepted deviation (1a Finding F-1):** the spec text
names only `bellman` and `solve_rvi`, which do not exist for `cs-imdp-*` and miss the `solve_dfa`/`solve_cs_*` entries
that the 1b specs target; the coordinator accepted the wider entry set.

**Runs.** Three separate processes per thread count, interleaved t1 r1, t16 r1, t1 r2, … (2026-10-20 10:57–11:54 UTC,
`benchmark/results/1a-noise-t{1,16}-r{1,2,3}.json`, local). Spread = (max − min) / min of the three medians
(`compare.jl --spread`). Result: at 1 thread one entry above 5% (`imdp-sparse-n100000-nnz10-a1`/`bellman` 7.9%), at 16
threads 8 of 21 (max 45.5%, `product-imdp-sparse-n1000-nnz10-a4-dfa4`).

**Noise fix.** A probe with `--budget-scale 3` (`1a-noise-b3-*.json`) brought `imdp-sparse-n100000-nnz10-a1` at 1 thread
to 3.0% and 6 of the 8 t16 entries below 5%. `cases/registry.jl` therefore multiplies the `bellman` budget of every
`imdp-*` and `product-imdp-*` case by 3 (IMDP 2 s → 6 s, product 4 s → 12 s; `NOISE_BUDGET_SCALE`, applied after the
case files). All their `bellman` entries were then re-measured, three processes per thread count (≈ 12:03–12:27 UTC,
`1a-noise-fix-t1-r{1,2,3}.json` 20 entries, `1a-noise-fix-t16-r{1,2,3}.json` 21 entries: the 20 plus the real model's
16-thread `bellman`). The solve entries and the real model's budgets are unchanged, so their spreads are those of the
first set, except the real model's 16-thread `bellman`: it is in both 16-thread sets and is reported over all six runs
(`1a-noise-t16-r*.json` 2.5%, `1a-noise-fix-t16-r*.json` 6.8%, all six 6.8%).

**Result** (max spread over the three runs of the final configuration; "before" = first set):

| case | entry | threads | max spread, final budgets | before the noise fix | status |
|---|---|---:|---:|---:|---|
| cs-imdp-dense-n1000-a4 | solve_cs_stationary | 1 | 0.3% | — | ok |
| cs-imdp-dense-n1000-a4 | solve_cs_timevarying | 1 | 0.1% | — | ok |
| cs-imdp-sparse-n10000-nnz100-a4 | solve_cs_stationary | 1 | 1.1% | — | ok |
| cs-imdp-sparse-n10000-nnz100-a4 | solve_cs_timevarying | 1 | 2.0% | — | ok |
| imdp-dense-n100-a1 | bellman | 1 | 0.9% | 1.1% | ok |
| imdp-dense-n100-a1 | solve_rvi | 1 | 0.8% | — | ok |
| imdp-dense-n100-a1 | bellman | 16 | 2.5% | 2.7% | ok |
| imdp-dense-n100-a4 | bellman | 1 | 0.2% | 0.2% | ok |
| imdp-dense-n100-a4 | solve_rvi | 1 | 0.0% | — | ok |
| imdp-dense-n100-a4 | bellman | 16 | 0.6% | 2.1% | ok |
| imdp-dense-n1000-a1 | bellman | 1 | 0.7% | 0.2% | ok |
| imdp-dense-n1000-a1 | solve_rvi | 1 | 0.6% | — | ok |
| imdp-dense-n1000-a1 | bellman | 16 | 2.8% | 6.1% | ok |
| imdp-dense-n1000-a4 | bellman | 1 | 0.4% | 0.3% | ok |
| imdp-dense-n1000-a4 | solve_rvi | 1 | 0.1% | — | ok |
| imdp-dense-n1000-a4 | bellman | 16 | 1.2% | 2.6% | ok |
| imdp-dense-n4000-a1 | bellman | 1 | 0.5% | 0.8% | ok |
| imdp-dense-n4000-a1 | solve_rvi | 1 | 1.4% | — | ok |
| imdp-dense-n4000-a1 | bellman | 16 | 0.2% | 1.4% | ok |
| imdp-dense-n4000-a4 | bellman | 1 | 0.2% | 0.2% | ok |
| imdp-dense-n4000-a4 | solve_rvi | 1 | 0.7% | — | ok |
| imdp-dense-n4000-a4 | bellman | 16 | 2.8% | 2.3% | ok |
| imdp-sparse-n10000-nnz10-a1 | bellman | 1 | 1.1% | 1.8% | ok |
| imdp-sparse-n10000-nnz10-a1 | solve_rvi | 1 | 2.7% | — | ok |
| imdp-sparse-n10000-nnz10-a1 | bellman | 16 | 6.9% | 6.9% | unusable at t = 16 |
| imdp-sparse-n10000-nnz10-a4 | bellman | 1 | 2.2% | 3.0% | ok |
| imdp-sparse-n10000-nnz10-a4 | solve_rvi | 1 | 1.0% | — | ok |
| imdp-sparse-n10000-nnz10-a4 | bellman | 16 | 6.2% | 5.3% | unusable at t = 16 |
| imdp-sparse-n10000-nnz100-a1 | bellman | 1 | 1.8% | 1.0% | ok |
| imdp-sparse-n10000-nnz100-a1 | solve_rvi | 1 | 2.0% | — | ok |
| imdp-sparse-n10000-nnz100-a1 | bellman | 16 | 1.1% | 4.5% | ok |
| imdp-sparse-n10000-nnz100-a4 | bellman | 1 | 2.5% | 2.9% | ok |
| imdp-sparse-n10000-nnz100-a4 | solve_rvi | 1 | 0.8% | — | ok |
| imdp-sparse-n10000-nnz100-a4 | bellman | 16 | 0.7% | 2.5% | ok |
| imdp-sparse-n100000-nnz10-a1 | bellman | 1 | 1.5% | 7.9% | ok |
| imdp-sparse-n100000-nnz10-a1 | solve_rvi | 1 | 0.1% | — | ok |
| imdp-sparse-n100000-nnz10-a1 | bellman | 16 | 2.9% | 6.0% | ok |
| imdp-sparse-n100000-nnz10-a4 | bellman | 1 | 0.3% | 2.0% | ok |
| imdp-sparse-n100000-nnz10-a4 | solve_rvi | 1 | 0.3% | — | ok |
| imdp-sparse-n100000-nnz10-a4 | bellman | 16 | 14.6% | 6.8% | unusable at t = 16 |
| imdp-sparse-n100000-nnz100-a1 | bellman | 1 | 1.0% | 1.3% | ok |
| imdp-sparse-n100000-nnz100-a1 | solve_rvi | 1 | 0.3% | — | ok |
| imdp-sparse-n100000-nnz100-a1 | bellman | 16 | 0.6% | 5.0% | ok |
| imdp-sparse-n100000-nnz100-a4 | bellman | 1 | 0.5% | 0.4% | ok |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi | 1 | 1.0% | — | ok |
| imdp-sparse-n100000-nnz100-a4 | bellman | 16 | 0.5% | 3.3% | ok |
| product-imdp-dense-n1000-a1-dfa4 | bellman | 1 | 0.7% | 1.0% | ok |
| product-imdp-dense-n1000-a1-dfa4 | solve_dfa | 1 | 0.7% | — | ok |
| product-imdp-dense-n1000-a1-dfa4 | bellman | 16 | 0.9% | 1.8% | ok |
| product-imdp-dense-n1000-a4-dfa4 | bellman | 1 | 0.7% | 0.8% | ok |
| product-imdp-dense-n1000-a4-dfa4 | solve_dfa | 1 | 0.4% | — | ok |
| product-imdp-dense-n1000-a4-dfa4 | bellman | 16 | 0.5% | 2.8% | ok |
| product-imdp-sparse-n1000-nnz10-a1-dfa4 | bellman | 1 | 2.3% | 1.1% | ok |
| product-imdp-sparse-n1000-nnz10-a1-dfa4 | solve_dfa | 1 | 2.2% | — | ok |
| product-imdp-sparse-n1000-nnz10-a1-dfa4 | bellman | 16 | 5.4% | 1.1% | unusable at t = 16 |
| product-imdp-sparse-n1000-nnz10-a4-dfa4 | bellman | 1 | 2.6% | 2.5% | ok |
| product-imdp-sparse-n1000-nnz10-a4-dfa4 | solve_dfa | 1 | 2.1% | — | ok |
| product-imdp-sparse-n1000-nnz10-a4-dfa4 | bellman | 16 | 42.5% | 45.5% | unusable at t = 16 |
| product-imdp-sparse-n10000-nnz10-a1-dfa4 | bellman | 1 | 3.1% | 1.0% | ok |
| product-imdp-sparse-n10000-nnz10-a1-dfa4 | solve_dfa | 1 | 2.5% | — | ok |
| product-imdp-sparse-n10000-nnz10-a1-dfa4 | bellman | 16 | 1.3% | 3.3% | ok |
| product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 1 | 4.6% | 4.1% | ok |
| product-imdp-sparse-n10000-nnz10-a4-dfa4 | solve_dfa | 1 | 2.3% | — | ok |
| product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 16 | 4.1% | 7.3% | ok |
| real-multiObj_robotIMDP | bellman | 1 | 1.5% | — | ok |
| real-multiObj_robotIMDP | solve_cs_stationary | 1 | 0.4% | — | ok |
| real-multiObj_robotIMDP | solve_rvi | 1 | 1.9% | — | ok |
| real-multiObj_robotIMDP | bellman | 16 | 6.8% (all 6 runs) | 2.5% (budget unchanged) | unusable at t = 16 |

* **1 thread: all 47 entries of the 23 cases are within 5%** (max 4.6%, `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`bellman`).
  All 23 cases stay target cases for the Phase 1 experiments, which run at 1 thread.
* **16 threads: 15 of 21 `bellman` entries are within 5%** (max 4.1%). The other 6 are **unusable at t = 16** and are
  removed from the 16-thread regression-check list of Phase 1: `imdp-sparse-n10000-nnz10-a1` (6.9%),
  `imdp-sparse-n10000-nnz10-a4` (6.2%), `imdp-sparse-n100000-nnz10-a4` (14.6%), `product-imdp-sparse-n1000-nnz10-a1-dfa4`
  (5.4%), `product-imdp-sparse-n1000-nnz10-a4-dfa4` (42.5%) and `real-multiObj_robotIMDP` (6.8% over all six runs; its
  budget is unchanged, so both sets count). Reason: the spread is between processes, not within a trial (sample counts
  per run in the files their final spreads come from: 120–10 000 in `1a-noise-fix-t16-r*.json`, and for the real model
  10 000 in each of its six runs, `1a-noise-t16-r*.json` and `1a-noise-fix-t16-r*.json`; the `1a-noise-b3-*` files have
  no real-model entry; 41–10 000 over all 48 measurements of these six entries in the nine `1a-noise*t16*.json` files,
  the 41 from `imdp-sparse-n100000-nnz10-a4` in `1a-noise-t16-r1.json` with the original budget; clock-probe spread
  (`compare.jl --spread`, pre-trial probes) for these six entries ≤ 0.9% in `1a-noise-fix-t16-r*.json` (2.0% over all
  21 entries of those files), while the real model's three `1a-noise-t16-r*.json` runs had 4.1% clock-probe spread but only 2.5% median spread), a 3× budget did not reduce it reliably
  (`imdp-sparse-n10000-nnz10-a1` 0.4% in `1a-noise-b3-t16-r*.json`, 6.9% in `1a-noise-fix-t16-r*.json`) and
  `product-imdp-sparse-n1000-nnz10-a4-dfa4` is bimodal across processes (medians 1.71–1.79 ms vs 2.17–2.49 ms over its
  nine runs in `1a-noise-t16-r*`, `1a-noise-b3-t16-r*` and `1a-noise-fix-t16-r*`). This is consistent with the static chunking over P-, E- and LP-E cores (H2), which Phase 2
  addresses; `2a-prepare` re-measures the threaded entries.
* No entry of the 18 local `1a-noise-*.json` files (354 timed entries, including the budget probe) was flagged CLOCK, and
  every correctness check passed (0 invalid). This does not mean the clock was steady: 16 of these entries were
  re-measured after a pre-trial clock deviation, and 6 of the 18 runs had reference-probe ranges above 2% (§ 10.3 and
  "The new flag on the 1a runs" below).

**Noise-bound policy (operator decision, 1a cycle 2).** The table above holds for the 1a measurement session
(2026-10-20 ≈ 10:54–12:33 UTC, Performance profile). It is not a property of the host: a QE re-run later the same day
(≈ 12:45–14:03 UTC) under the same Performance profile, on AC and with no other load, exceeded 5%. At 1 thread, three
spot sets of three runs each on `imdp-dense-n1000-a4`, `imdp-sparse-n100000-nnz10-a1` and
`product-imdp-sparse-n10000-nnz10-a4-dfa4` (`bellman`, `solve_rvi`, `solve_dfa`) had a maximum spread of 17.8–39.2% per
set. Restricted to the 5 runs whose clock reference was steady in the pre-cycle-2 sense (reference, i.e. the median of
the 9 reference probes, 196.5 µs, and the settle window passed: `spot-t1-r1`, `spot2-t1-r1`, `spot2-t1-r3`,
`spot3-t1-r2`, `spot3-t1-r3`), 5 of the 6 entries still spread 9.6–22.2%. Under the cycle-2 range flag only 3 of those
5 runs are settled (`spot-t1-r1`, `spot2-t1-r3`, `spot3-t1-r2`; the other two had reference-probe ranges of 24.4% and
34.8%), and among these 3 runs 3 of the 6 entries still spread 7.4–14.7%. The 9 reference probes of one clock run
ranged over 196.5–425.6 µs. Sources (QE session, local, not committed):
`spot-t1-r{1,2,3}.json`, `spot2-t1-r{1,2,3}.json`, `spot3-t1-r{1,2,3}.json` with their `.log` files, `clock-t1.json`,
`clock-t1b.json`, `clock-t16.json`, `env-*.txt` and `spread.py`. The 5% bound is therefore session-dependent, and
Phase 1 uses this rule:

* **Phase 1 evidence rule.** Before its result counts as evidence, every `1b` experiment checks, for each entry it uses,
  that the A-side (merge-base) spread over its own `ab.jl` rounds is ≤ 5%, and that no run of the A/B logged a
  `NOT settled` clock reference. If either check fails, it re-runs in a steadier session or reports the entry as
  UNAVAILABLE. The `ab.jl` summary lists every failing entry as "A-side spread > 5%: not evidence" and every round with
  a not-settled reference ("Evidence check" section, README "Interleaved A/B of two refs"). Since cycle 2,
  `lib/clock.jl` logs the reference as `NOT settled` (with a warning) also when the range (max − min)/median of its 9
  reference probes exceeds 2% (`CLOCK_SETTLE_TOL`), not only when the settle phase times out; this is a flag, the
  reference value and the timing procedure are unchanged. The flag is in the run log only: writing `CLOCK_REF_INFO`
  into the result JSON needs `lib/measure.jl`, which is outside the 1a File List (1a Finding F-3).
* **The new flag on the 1a runs.** Applied to the 24 run logs of 1a (`benchmark/results/logs/1a-noise-*.log` and
  `logs/ab/1a-ab-demo/*-r*-*.log`, local), the range check would have marked 7 runs `NOT settled`: `1a-noise-t1-r1`
  (reference probes 196.5–244.5 µs, 24.4%), `1a-noise-b3-t1-r1` (13.3%), `1a-noise-b3-t16-r3` (11.4%),
  `1a-noise-fix-t1-r2` (4.6%), `1a-noise-fix-t1-r3` and `1a-noise-fix-t16-r2` (6.3% each) and `1a-ab-demo-r3-A`
  (12.3%). In all seven the reference (the median) was 196.5 µs, as in the other 17, and no entry was flagged CLOCK, so
  the table above is kept as the result of the 1a session; under the Phase 1 evidence rule these runs would not count.

### 10.3 Clock reference — before/after

`lib/clock.jl` now takes the reference under the trial thread load after the clock has settled (README "Clock
reference"). Before (old reference, stored Phase 0 files, `balanced` profile): 128 / 131 and 129 / 131 entries
CLOCK-flagged at t = 16 (`baseline-20fc03b-cpu-t16.json`, `-rerun1.json`), 4 / 4 at t = 1 with a boosting reference of
196.5 µs (`scaling-20fc03b-cpu-t1.json`). After (Performance profile, 2026-10-20 ≈ 10:54–10:57 UTC):
`real-multiObj_robotIMDP` (entries `workspace`, `bellman`, `solve_rvi`, `solve_cs_stationary`) on the merge base gave
**0 / 4 CLOCK flags at t = 1 and 0 / 4 at t = 16** with the new reference (reference 196.5 µs, settled after 10 probes in
≈ 10 s, reference-probe range 0.0%; every pre-trial probe ratio (`clock_probe_ratio`) 1.000; no trial re-measured; the
informational post-trial probe was within 0.01% of the reference at t = 1 and up to 37.8% above it at t = 16). The old
reference, run back-to-back from a `bcbf0df` worktree, also gave 0 / 4 and 0 / 4 (pre-trial probe ratios up to 1.046 at
t = 1), but 3 of its 8 entries were re-measured after pre-trial clock deviations of 6.2–22.2% (Dev session logs
`clk-{old,new}-t{1,16}.log`, scratch, local, not committed).

Clock in the rest of the 1a measurement session (the 24 runs of § 10.2 and § 10.4, ≈ 10:57–12:33 UTC, logs
`benchmark/results/logs/1a-noise-*-r*.log` and `logs/ab/1a-ab-demo/*-r*-*.log`, local): the reference (median) was
196.5 µs in all 24 runs and every kept pre-trial probe (`clock_probe_ratio`, the probe that decides the CLOCK flag) was
within 4.1% of it (ratios 0.9999–1.041; 0 CLOCK flags in the 354 entries of the 18 noise files and in the 12 entries of
the 6 `ab.jl` runs). The post-trial probe (`clock_probe_after_ns`, field `clock_after_deviation`) is recorded for
information only and does not affect the flag (`lib/measure.jl`); it was more than 5% slower than the reference in 67
of the 366 entries and up to 63.4% slower (`1a-noise-fix-t16-r2.json`,
`product-imdp-sparse-n1000-nnz10-a4-dfa4`/`bellman`). 64 of the 67 are 16-thread `bellman` entries (64 of 150 such
entries: 28 in `1a-noise-t16-r*`, 27 in `1a-noise-fix-t16-r*`, 9 in `1a-noise-b3-t16-r*`); the other 3 are 1-thread
entries in `1a-noise-t1-r2` and `-r3` (22.1%, 11.7%, 7.0%). The 16-thread excess is a per-case pattern and does not
mark the six unusable entries of § 10.2: it occurred in every run of 9 of the 21 cases (4 of them unusable, 5 usable,
e.g. `imdp-dense-n1000-a1` up to 50.0%), in 1 of 9 runs of `imdp-sparse-n100000-nnz10-a1`, and in no run of the other
11 cases, which include the unusable `imdp-sparse-n10000-nnz10-a4` and `imdp-sparse-n100000-nnz10-a4` (≤ 0.6%).
Transient clock drops also occurred: 7 of the 24 runs had reference-probe ranges of 4.6–24.4% (up to 244.5 µs; § 10.2
"The new flag on the 1a runs"), and 16 trials in 11 of the run logs were re-measured after pre-trial deviations of 5.4–20.6% (`clock deviates
by …% … re-measuring` warnings; `clock_attempts` = 2 in 16 entries). There was no systematic offset of the Phase 0 kind
(pre-trial probes consistently ≈ 1.28× the reference at t = 16, or a boosting reference at t = 1). A later session
under the same Performance profile (QE re-run, ≈ 12:45–14:03 UTC, § 10.2 "Noise-bound policy") showed clock-state
switches: the reference probes of one run ranged over 196.5–425.6 µs. The new protocol removes the cause of the
systematic offsets (an unloaded or boosting reference); it does not prevent clock-state switches during a run, which
the `NOT settled` flag and the Phase 1 evidence rule catch.

### 10.4 `ab.jl`

`benchmark/ab.jl` (README "Interleaved A/B of two refs") on `bcbf0df` vs `bcbf0df`, 1 thread,
`imdp-sparse-n10000-nnz10-a1`, entries `bellman` and `solve_rvi`, 3 interleaved rounds (2026-10-20, 12:28–12:33 UTC,
Performance profile; output `benchmark/results/logs/ab/1a-ab-demo/`, local). Worktrees were created and removed.
Verdict **"no change"** for both entries:

| entry | A median | B median | ratio | per-round ratios | verdict |
|---|---:|---:|---:|---|---|
| `bellman` | 2.88 ms | 2.87 ms | 0.998 | 1.016, 0.973, 1.023 | no change |
| `solve_rvi` | 285.45 ms | 291.27 ms | 1.020 | 1.006, 1.038, 1.023 | no change |

Within-side spread over the three rounds: A max 4.13%, B max 1.61%. Round r3-A had a reference-probe range of 12.3%,
so under the cycle-2 range flag it is `NOT settled` (§ 10.2) and the demonstration shows that `ab.jl` works, not a
result that would count as evidence under the Phase 1 evidence rule. An earlier run in the degraded `balanced`/LPM
state (§ 10.2) gave `CLOCK (not evidence)` and is not used.

### 10.5 1a Findings

Findings raised in sub-phase 1a (cited as "1a Finding F-*n*" in § 10.2 and in `test/cuda/perf_equivalence.jl`), for Ops
and the PR description:

* **F-1 — wider noise-check entry set (accepted deviation).** The spec names only `bellman` and `solve_rvi`; the noise
  check (§ 10.2) also covers `solve_dfa`, `solve_cs_stationary` and `solve_cs_timevarying`, because `bellman` and
  `solve_rvi` do not exist for `cs-imdp-*` and the `1b` specs target those entries. Accepted by the coordinator.
* **F-2 — no CUDA adapt rule for `ProductProcess` on the merge base.** `ext/` defines no `Adapt.adapt_structure` for
  `ProductProcess`, so `IntervalMDP.cu` returns the CPU product unchanged and `bellman!` with a `CuArray` value function
  then indexes it element by element. `test/cuda/perf_equivalence.jl` therefore skips product processes. This is part of
  Finding B-4 "CUDA coverage gaps" (§ 8), handled by `3f.3-c1-cuda-coverage.md`; 1a changes no `src/`/`ext/` code.
* **F-3 — `CLOCK_REF_INFO` is not in the result JSON.** The settle series, the reference-probe range and the
  `NOT settled` flag of `lib/clock.jl` are printed in the run log only; `measurement_parameters` in `lib/measure.jl`
  records only `reference_probe_ns`, and `lib/measure.jl` is outside the 1a File List. Until it is written to the JSON,
  `ab.jl` detects a not-settled reference from the log text (§ 10.2 "Phase 1 evidence rule").

## 11. Re-baseline under the Performance profile (`bcbf0df`)

Sub-phase `0r` re-measures every Phase 0 timing, scaling/roof and profile share on the merge base `bcbf0df` under the
Performance power profile (§ 10.2). The comparison with Phase 0 (§ 3–7) is **for information only**: the code base
changed (`20fc03b` → `bcbf0df`, including the B-1 fix in `src/strategy_cache.jl`) and the power profile changed
(`balanced` / EPP `balance_performance`, mostly in the 2.3 GHz cap state, § 1.1 → `performance`). No claim of a speed-up
or regression is made. All result files below are under `benchmark/results/` (local, gitignored); the logs are under
`benchmark/results/logs/` (local). Phase 0 values are taken from the `20fc03b` files named next to them.

### 11.1 Environment

| Item | Value |
|---|---|
| Runs | 2026-10-20 19:24 UTC to 2026-10-21 21:27 UTC (first start and last end in `logs/0r-status.tsv`) |
| Code | checkout of `perf/phase-1` at `cdee291` (1a commit); `src/` and `ext/` identical to `bcbf0df` (`git diff --stat bcbf0df -- src ext` empty; every result file records `base_ref = bcbf0df`, `src_ext_equal_to_base_ref = true`, `src_ext_dirty = false`); benchmark harness = the committed 1a harness, no `benchmark/**/*.jl` or `*.sh` changed |
| Power | ACPI `platform_profile` `performance`, EPP `performance` on CPUs 0/4/8/12/15, governor `performance`, AC online, `/sys/fs/cgroup/cpuset.cpus.isolated` empty, no other Julia or VS Code process — in every pre-run and post-run record of every kept run (`logs/0r-env.log`) |
| CPU / OS | Intel Core Ultra 7 255H (as § 1), kernel 7.2.10-200.fc44, Julia 1.13.1, compact pinning (ThreadPinning.jl) as in § 1 |
| GPU | NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU, driver (KMD) 615.71.09, CUDA 13.4; `nvidia-smi` works again (the § 1 NVML mismatch is gone). `gpu_check.py probe` → `GPU_PROBE=FUNCTIONAL` before the runs and again after the reboot below. **The GPU ran power-capped** (0r Finding F-2, § 11.7) |
| Load | 1-minute load average 0.40–11.27 at the pre-run checks (`logs/0r-env.log`; the high values are the tail of the preceding 16-thread run); a desktop session (Firefox, GNOME) was open |

Runs: 66 kept runs — 12 CPU baseline, 9 scaling, 3 sizes, 9 stream, 25 CPU profile, 3 CUDA baseline and 5 CUDA profile
processes — each through a wrapper that wrote a pre-run and a post-run record to `logs/0r-env.log` and one line per
attempt to `logs/0r-status.tsv`; one log per run, `logs/0r-<run>.log`. `logs/0r-env.log` holds 193 records: 81 pre-run
OK, 80 post-run OK, 1 post-run FAIL and 31 pre-run FAIL. The FAIL records all belong to `baseline-bcbf0df-cuda-rerun1`:
its first attempt (2026-10-21 07:25–09:24 UTC) failed the post-run check because VS Code (17 `code` processes) and three
other Julia processes, one at 102% CPU, had been started during the run (load average 4.80); the run was discarded
(`logs/0r-retries/baseline-bcbf0df-cuda-rerun1.json.discarded-1`, local) and the 31 pre-run checks of the next 30 minutes failed on the
same processes, so the driver stopped. The host was then rebooted (outside 0r); the run was repeated from
2026-10-21 19:19 UTC with a passing environment. No other run was discarded.

### 11.2 Clock

Clock claims name their field: the run-start reference is the `lib/clock.jl` reference (median of 9 probes under the
run's thread load; `NOT settled` when the 9 probes range > 2%, log only, 1a Finding F-3); `clock_probe_ratio` is the
pre-trial probe that decides CLOCK; `clock_after_deviation` (post-trial) is informational.

* **Repeats because of `NOT settled`: 14**, in 10 runs (from `logs/0r-status.tsv`): `baseline-bcbf0df-cpu-t8`,
  `-cpu-t16`, `-cpu-t1-rerun1`, `-cpu-t1-rerun2`, `scaling-bcbf0df-cpu-t6` and `sizes-bcbf0df-cpu-t16` once each;
  `baseline-bcbf0df-cpu-t4-rerun1`, `-cpu-t16-rerun1`, `sizes-bcbf0df-cpu-t1` and `baseline-bcbf0df-cuda-rerun1` twice
  each. The repeated attempts' logs (`logs/0r-<run>.log.notsettled-a<N>`) and JSON
  (`logs/0r-retries/<run>.json.notsettled-a<N>`) are kept locally and are not used. Their reference
  probe ranges were 2.6–26.5% (`logs/0r-*.log.notsettled-a*`).
* **Runs kept as not settled: none.** Every kept run of `run.jl` (12 CPU baseline, 9 scaling, 3 sizes, 3 CUDA) logged a
  settled reference; the reference (median) was 196.5 µs in all 27 (`[ Info: clock reference …` line of each
  `logs/0r-<run>.log`; result files: `parameters.clock_guard.reference_probe_ns` 196 519–196 533 ns), with a reference
  probe range of 0.0–1.2%. So no run is excluded from the spreads and comparisons below. `stream.jl` and `profile.jl` take
  no reference; the stream files record a probe at the start and end of each run (`clock_probe_ns_at_start` /
  `_at_end`, 196–198 µs in all nine `stream-bcbf0df-t*.json`).
* CLOCK flags (`clock_probe_ratio` > 1.05 after up to 3 re-measurements): 2 of 131 entries in
  `baseline-bcbf0df-cpu-t1.json` (`imdp-dense-n4000-a4`/`solve_ivi` 1.146, `imdp-sparse-n100000-nnz100-a1`/`solve_ivi`
  1.275), 1 of 156 in `baseline-bcbf0df-cuda-rerun1.json` (`fimdp-dense-v2-d50-a4-omax`/`solve_rvi` Float32 1.062), 0 in
  every other kept file. The informational `clock_after_deviation` reached 0.595 in the CPU files (`baseline-bcbf0df-cpu-t16-rerun2.json`)
  and 2.245 in the CUDA files (`baseline-bcbf0df-cuda-rerun2.json`).
  The Phase 0 systematic offsets (unloaded reference at t = 16, boosting reference at t = 1, § 1.1) did not occur.

### 11.3 CPU baseline

`BENCH_BASE_REF=bcbf0df bash benchmark/baseline.sh rounds "" -rerun1 -rerun2`, run one process at a time with its exact
commands and file names: `baseline-bcbf0df-cpu-t{1,4,8,16}{,-rerun1,-rerun2}.json`, interleaved t1, t4, t8, t16 per
round. Validation of all 12 files: `--suite full`, 131 entries each, 93 `pass` and 38 `not-applicable` (`workspace`),
**0 invalid**, `nthreads` as named. Wall time 2792–2905 s (t1), 1325–1457 s (t4), 1296–1430 s (t8), 1495–1629 s (t16)
(`summary.wall_time_s`).

**Spread** (`julia --project=benchmark benchmark/compare.jl --spread <base> <-rerun1> <-rerun2>` per thread count;
output `logs/0r-spread-t{1,4,8,16}.{md,json}`; spread = (max − min)/min of the three medians):

| threads | entries | spread > 5% | median spread | 90th pct | max | Phase 0 (§ 4, before the noise fix, 2 runs): > 5% |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 131 | 6 | 1.48% | 3.59% | 20.9% | 9 |
| 4 | 131 | 19 | 1.95% | 6.66% | 35.9% | 22 |
| 8 | 131 | 20 | 1.80% | 6.19% | 20.8% | 36 |
| 16 | 131 | 50 | 3.18% | 10.15% | 38.2% | 45 |

Entries above 5% (no budget is changed in 0r; each phase fixes the entries it uses):

* t = 1 (6): `imdp-sparse-n10000-nnz10-a1`/`workspace` 20.9%, `fimdp-sparse-v2-d10-k4-a4-vertex`/`bellman` 11.2%, `fimdp-sparse-v2-d10-k4-a1-vertex`/`bellman` 8.1%, `fimdp-dense-v2-d10-a1-omax`/`workspace` 8.0%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`workspace` 6.5%, `imdp-sparse-n10000-nnz10-a4`/`solve_rvi` 5.02%
* t = 4 (19): `fimdp-sparse-v2-d10-k4-a1-vertex`/`workspace` 35.9%, `fimdp-sparse-v3-d10-k3-a1-vertex`/`workspace` 31.0%, `imdp-dense-n100-a1`/`workspace` 24.6%, `fimdp-dense-v2-d10-a1-omax`/`bellman` 13.0%, `imdp-dense-n100-a1`/`solve_rvi` 13.0%, `fimdp-sparse-v2-d10-k4-a4-vertex`/`workspace` 11.4%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`bellman` 10.6%, `imdp-sparse-n10000-nnz10-a1`/`workspace` 9.4%, `imdp-dense-n100-a1`/`bellman` 8.2%, `imdp-dense-n100-a1`/`solve_ivi` 7.9%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`solve_dfa` 7.8%, `fimdp-sparse-v3-d10-k3-a1-vertex`/`bellman` 7.4%, `fimdp-dense-v2-d10-a1-omax`/`workspace` 7.4%, `fimdp-sparse-v2-d10-k4-a4-vertex`/`bellman` 6.7%, `imdp-sparse-n100000-nnz100-a4`/`bellman` 6.1%, `fimdp-sparse-v2-d10-k4-a4-vertex`/`solve_rvi` 5.6%, `imdp-dense-n100-a4`/`workspace` 5.5%, `imdp-dense-n4000-a1`/`workspace` 5.3%, `fimdp-sparse-v2-d10-k4-a1-mccormick`/`workspace` 5.3%
* t = 8 (20): `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`workspace` 20.8%, `imdp-dense-n100-a1`/`workspace` 16.4%, `fimdp-sparse-v2-d10-k4-a4-vertex`/`workspace` 14.4%, `real-multiObj_robotIMDP`/`workspace` 13.7%, `fimdp-dense-v2-d10-a1-omax`/`workspace` 13.3%, `imdp-dense-n100-a1`/`solve_rvi` 11.9%, `product-imdp-sparse-n1000-nnz10-a4-dfa4`/`bellman` 10.2%, `imdp-dense-n100-a1`/`solve_ivi` 10.0%, `fimdp-dense-v2-d10-a4-omax`/`workspace` 7.5%, `imdp-sparse-n100000-nnz10-a1`/`solve_rvi` 7.0%, `imdp-sparse-n100000-nnz10-a1`/`solve_ivi` 6.8%, `imdp-sparse-n100000-nnz10-a4`/`bellman` 6.3%, `fimdp-sparse-v3-d20-k5-a4-omax`/`bellman` 6.2%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`bellman` 6.2%, `imdp-sparse-n100000-nnz10-a4`/`solve_ivi` 6.0%, `fimdp-dense-v3-d10-a1-omax`/`solve_rvi` 5.5%, `fimdp-sparse-v3-d20-k5-a1-omax`/`solve_rvi` 5.4%, `imdp-sparse-n10000-nnz10-a4`/`solve_ivi` 5.4%, `fimdp-sparse-v3-d20-k5-a4-omax`/`solve_rvi` 5.4%, `imdp-sparse-n100000-nnz10-a4`/`solve_rvi` 5.2%
* t = 16 (50): `fimdp-sparse-v2-d10-k4-a1-vertex`/`workspace` 38.2%, `fimdp-dense-v3-d10-a1-omax`/`workspace` 18.8%, `product-imdp-sparse-n1000-nnz10-a4-dfa4`/`bellman` 18.0%, `fimdp-dense-v2-d10-a1-omax`/`workspace` 17.6%, `imdp-sparse-n100000-nnz10-a1`/`workspace` 16.0%, `fimdp-dense-v3-d10-a4-omax`/`solve_rvi` 12.9%, `product-imdp-sparse-n1000-nnz10-a4-dfa4`/`solve_dfa` 12.6%, `fimdp-sparse-v2-d50-k10-a4-omax`/`solve_rvi` 12.3%, `fimdp-dense-v3-d10-a1-omax`/`solve_rvi` 12.1%, `fimdp-dense-v2-d10-a4-omax`/`solve_rvi` 11.6%, `fimdp-sparse-v2-d10-k4-a1-vertex`/`bellman` 11.6%, `fimdp-sparse-v3-d20-k5-a1-omax`/`bellman` 11.5%, `imdp-sparse-n100000-nnz10-a4`/`solve_rvi` 11.1%, `fimdp-sparse-v3-d10-k3-a1-mccormick`/`workspace` 10.1%, `fimdp-sparse-v3-d20-k5-a1-omax`/`solve_rvi` 10.0%, `imdp-sparse-n100000-nnz10-a4`/`workspace` 9.8%, `imdp-sparse-n100000-nnz10-a4`/`bellman` 9.6%, `fimdp-dense-v2-d10-a4-omax`/`workspace` 9.5%, `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`solve_dfa` 9.3%, `fimdp-sparse-v2-d10-k4-a4-mccormick`/`workspace` 9.1%, `fimdp-sparse-v2-d10-k4-a1-mccormick`/`workspace` 8.8%, `real-multiObj_robotIMDP`/`bellman` 8.5%, `fimdp-sparse-v2-d50-k10-a1-omax`/`solve_rvi` 8.2%, `imdp-sparse-n100000-nnz10-a1`/`solve_rvi` 8.1%, `fimdp-sparse-v3-d20-k5-a4-omax`/`bellman` 8.1%, `fimdp-dense-v2-d10-a1-mccormick`/`workspace` 8.1%, `imdp-sparse-n10000-nnz10-a1`/`bellman` 8.0%, `imdp-sparse-n10000-nnz10-a4`/`solve_rvi` 8.0%, `fimdp-dense-v3-d10-a4-omax`/`bellman` 7.9%, `imdp-sparse-n10000-nnz10-a1`/`solve_rvi` 7.4%, `imdp-dense-n100-a1`/`workspace` 7.3%, `fimdp-dense-v3-d10-a1-omax`/`bellman` 7.1%, `imdp-sparse-n100000-nnz10-a4`/`solve_ivi` 7.1%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`solve_dfa` 7.0%, `imdp-sparse-n10000-nnz100-a1`/`solve_ivi` 6.8%, `real-multiObj_robotIMDP`/`solve_rvi` 6.4%, `fimdp-sparse-v3-d20-k5-a4-omax`/`solve_rvi` 6.4%, `imdp-sparse-n100000-nnz10-a1`/`solve_ivi` 6.1%, `imdp-sparse-n10000-nnz10-a4`/`bellman` 6.0%, `fimdp-sparse-v3-d10-k3-a1-mccormick`/`bellman` 5.9%, `fimdp-dense-v2-d10-a1-mccormick`/`bellman` 5.9%, `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`bellman` 5.7%, `product-imdp-sparse-n10000-nnz10-a1-dfa4`/`solve_dfa` 5.7%, `imdp-sparse-n100000-nnz10-a1`/`bellman` 5.5%, `fimdp-sparse-v2-d50-k10-a4-omax`/`bellman` 5.4%, `imdp-sparse-n10000-nnz10-a1`/`solve_ivi` 5.4%, `product-imdp-dense-n1000-a1-dfa4`/`bellman` 5.3%, `imdp-sparse-n10000-nnz10-a4`/`solve_ivi` 5.3%, `imdp-dense-n100-a4`/`workspace` 5.3%, `imdp-dense-n100-a1`/`bellman` 5.1%

Of the 47 Phase 1 target entries at t = 1 (§ 10.2) only `imdp-sparse-n10000-nnz10-a4`/`solve_rvi` is above 5% here
(5.02%); the Phase 1 evidence rule (§ 10.2) still applies to every `1b` experiment.

**Selected medians** (the § 3 rows; cell = 0r median from `baseline-bcbf0df-cpu-tT.json` (Phase 0 median from
`baseline-20fc03b-cpu-tT.json`, † = Phase 0 CLOCK flag) and the ratio 0r / Phase 0; no 0r cell is CLOCK-flagged):

| case | entry | t=1 | t=4 | t=8 | t=16 | allocs/call t=1, 0r (Phase 0) |
|---|---|---:|---:|---:|---:|---:|
| imdp-dense-n100-a4 | bellman | 62.2 µs (138.1 µs) ×0.45 | 42.2 µs (33.2 µs†) ×1.27 | 31.0 µs (19.4 µs†) ×1.59 | 47.4 µs (36.2 µs†) ×1.31 | 0 (0) |
| imdp-dense-n4000-a4 | bellman | 146.85 ms (312.53 ms) ×0.47 | 50.77 ms (93.68 ms) ×0.54 | 33.26 ms (66.68 ms) ×0.50 | 41.13 ms (41.18 ms†) ×1.00 | 0 (0) |
| imdp-sparse-n10000-nnz10-a4 | bellman | 12.38 ms (25.22 ms) ×0.49 | 4.39 ms (8.30 ms) ×0.53 | 3.62 ms (2.29 ms) ×1.58 | 3.83 ms (3.16 ms†) ×1.21 | 80 000 (80 000) |
| imdp-sparse-n100000-nnz100-a1 | bellman | 216.57 ms (432.05 ms) ×0.50 | 65.42 ms (112.19 ms) ×0.58 | 47.83 ms (81.63 ms) ×0.59 | 54.60 ms (49.57 ms) ×1.10 | 200 000 (200 000) |
| fimdp-dense-v2-d50-a1-omax | bellman | 76.58 ms (151.41 ms) ×0.51 | 26.52 ms (44.34 ms) ×0.60 | 19.62 ms (31.99 ms) ×0.61 | 23.63 ms (19.64 ms†) ×1.20 | 255 000 (255 000) |
| fimdp-sparse-v2-d10-k4-a1-mccormick | bellman | 43.65 ms (95.45 ms) ×0.46 | 15.90 ms (28.27 ms) ×0.56 | 11.96 ms (19.96 ms) ×0.60 | 17.97 ms (18.01 ms†) ×1.00 | 411 000 (411 000) |
| fimdp-sparse-v3-d10-k3-a1-vertex | bellman | 162.97 ms (314.36 ms) ×0.52 | 49.80 ms (83.58 ms) ×0.60 | 46.36 ms (89.48 ms) ×0.52 | 77.03 ms (66.90 ms†) ×1.15 | 223 609 (223 609) |
| product-imdp-sparse-n10000-nnz10-a4-dfa4 | bellman | 44.86 ms (88.89 ms) ×0.50 | 16.12 ms (31.15 ms) ×0.52 | 12.64 ms (19.16 ms) ×0.66 | 13.67 ms (10.41 ms†) ×1.31 | 320 000 (320 000) |
| real-multiObj_robotIMDP | bellman | 142.2 µs (304.9 µs) ×0.47 | 99.0 µs (198.4 µs) ×0.50 | 65.2 µs (46.1 µs) ×1.41 | 86.6 µs (61.4 µs†) ×1.41 | 1 656 (1 656) |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi | 53.77 s (109.09 s) ×0.49 | 16.52 s (28.10 s) ×0.59 | 12.30 s (21.12 s) ×0.58 | 14.38 s (12.71 s†) ×1.13 | 53 600 020 (53 600 020) |

At t = 1 and t = 4 every selected cell is 0.45–0.60× its Phase 0 value except `imdp-dense-n100-a4`/`bellman` at t = 4
(×1.27), consistent with § 1.1 (Phase 0 ran in the 2.3 GHz cap state, probe ≈ 436 µs; 0r at ≈ 196.5 µs). At t = 8 and
t = 16 the picture is mixed (×0.50–×1.59 at t = 8, ×1.00–×1.41 at t = 16): see § 11.4.

**Steady-state allocations per `bellman!`** (`allocs` / `memory_bytes` of the `bellman` entries, `baseline-bcbf0df-cpu-t1.json`
vs `baseline-20fc03b-cpu-t1.json`): identical for all 38 `bellman` entries. Zero only for the 6 dense IMDP and 2 dense
product cases; 30 of 38 allocate (sparse IMDP 2 allocations / 64 B per column, e.g. `imdp-sparse-n100000-*-a4`
800 000 / 25.6 MB; sparse product 8 per IMDP column = 2 per product column, `product-imdp-sparse-n10000-nnz10-a4-dfa4`
320 000 / 10.2 MB; `fimdp-dense-v2-d50-a1-omax` 255 000 / 8.2 MB; `fimdp-sparse-v3-d10-k3-a1-mccormick` 8 609 000 /
471 MB; `real-multiObj_robotIMDP` 1 656 / 53 KB). The t = 16 increment (`baseline-bcbf0df-cpu-t16.json` − t1) is +82
allocations / 7 104–12 480 B for every IMDP/fIMDP/real-model `bellman` and +328 / 30 464–34 560 B for every product
`bellman`, as in Phase 0.

**VI-loop overhead** (t = 1, solve median / (iterations × `bellman` median × calls per iteration; IVI 2 calls), base file
`baseline-bcbf0df-cpu-t1.json` [`-rerun1` / `-rerun2`]; Phase 0 from `baseline-20fc03b-cpu-t1.json`):

| group | 0r base [rerun1 / rerun2] | Phase 0 |
|---|---|---|
| RVI, O-max IMDP/fIMDP (24 cases) | 0.93–1.10 [0.94–1.09 / 0.93–1.11] | 0.94–1.03 |
| RVI, McCormick/vertex (5) | 1.02–1.12 [0.99–1.13 / 1.02–1.14] | 1.03–1.12 |
| IVI, a = 1 (7) | 0.88–1.05 [0.87–1.06 / 0.87–1.05] | 0.89–1.01 |
| IVI, a = 4 (7) | 0.56–0.66 [0.55–0.66 / 0.55–0.67] | 0.56–0.64 |
| product DFA reachability (6) | 0.73–0.80 [0.73–0.79 / 0.72–0.79] | 0.73–0.77 |
| real model RVI / stationary control synthesis | 0.96 / 0.97 [0.99 / 1.00, 0.99 / 0.99] | 0.98 / 0.98 |

The O-max RVI upper end rose from 1.03 to 1.10 (`fimdp-dense-v2-d10-a4-omax`/`solve_rvi`, base file): with `bellman!`
about 2× faster at t = 1, the per-iteration loop cost is a larger share of a solve: the § 7 H10 figure ("loop overhead
≤ 3%") is exceeded by up to 10% for this case (ratio 1.10).

### 11.4 Strong scaling, size scaling and roofs

`BENCH_BASE_REF=bcbf0df bash benchmark/baseline.sh scaling` and `… sizes` (run one process at a time as above):
`scaling-bcbf0df-cpu-t{1,2,4,6,8,10,12,14,16}.json` (4 entries each), `sizes-bcbf0df-cpu-t{1,6,16}.json` (13 entries
each); all 75 entries `pass`, 0 invalid, 0 CLOCK. Roofs: `julia --project=benchmark --threads=T benchmark/stream.jl --out
benchmark/results/stream-bcbf0df-tT.json` for T = 1, 2, 4, 6, 8, 10, 12, 14, 16 (not `baseline.sh stream`, which would
overwrite the Phase 0 `stream-tT.json`). Tables: `julia --project=benchmark benchmark/analyze.jl --sha bcbf0df --stream
<the nine stream-bcbf0df files>` → [`results/scaling-roofline-bcbf0df.md`](results/scaling-roofline-bcbf0df.md)
(committed; Phase 0: `results/scaling-roofline-20fc03b.md`).

**Roofs** (read roofs, max over the 3 rounds of each `stream.jl` run; Phase 0 in parentheses from `stream-tT.json`):
DRAM 24.4 GB/s at 1 thread (12.3), 84.0 at 6 (37.1), 75.6 at 8 (41.9), 69.1 at 16 (53.1); the DRAM maximum is now at
t = 6 (`stream-bcbf0df-t6.json`). L3 50.3 GB/s at 1 thread (50.8) to 588.7 at 8 (Phase 0 maximum 296.6, also at 8);
in-L1 FMA 28.6 GFLOP/s at 1 thread (28.6) and 95.2 at 16 (95.9). The 0r stream runs started and ended at probes of
196–198 µs (every run); the Phase 0 roofs started in the capped state (probe 435–437 µs at start).

**Strong scaling** (`bellman!`, speed-up vs t = 1 and parallel efficiency; column t=T from `scaling-bcbf0df-cpu-tT.json`,
Phase 0 from `scaling-20fc03b-cpu-tT.json`):

| case | t=1 | t=6 | t=8 | t=14 | t=16 | eff. t=2–6 | eff. t=16 | Phase 0: t=1, t=14, t=16, eff. t=2–6, eff. t=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| imdp-dense-n4000-a1 | 37.61 ms | ×3.63 | ×4.22 | ×5.48 (6.86 ms) | ×3.40 (11.07 ms) | 61–91% | 21% | 77.97 ms, 7.75 ms, 9.75 ms, 76–88%, 50% |
| imdp-dense-n4000-a4 | 147.87 ms | ×3.73 | ×4.30 | ×5.83 (25.35 ms) | ×3.66 (40.42 ms) | 62–91% | 23% | 312.66 ms, 40.96 ms, 41.95 ms, 76–93%, 47% |
| imdp-sparse-n100000-nnz10-a1 | 32.56 ms | ×3.91 | ×4.04 | ×5.35 (6.09 ms) | ×3.05 (10.69 ms) | 65–90% | 19% | 63.21 ms, 3.60 ms, 9.78 ms, 84–90%, 40% |
| imdp-sparse-n100000-nnz100-a1 | 211.88 ms | ×4.24 | ×4.43 | ×6.13 (34.57 ms) | ×3.82 (55.53 ms) | 71–95% | 24% | 431.63 ms, 47.66 ms, 46.49 ms, 95–98%, 58% |

* Efficiency on the P-cores (t = 2–6) is 61–95% (Phase 0 76–98%) and at t = 16 19–24% (Phase 0 40–58%).
* **t = 16 is slower than t = 14 for all 4 cases** (Phase 0: 3 of 4), by ×1.59–×1.76 (t16 / t14 median; e.g.
  dense n = 4000 a = 1 11.07 ms vs 6.86 ms). The t = 14 → t = 16 step adds the 2 LP-E cores, which get an equal static
  chunk (H2).
* The superlinear Phase 0 values of sparse k = 10 at t = 12/14 (§ 6.1) do not recur: ×4.98 / ×5.35 (efficiency 41% / 38%).

**Classification** (`results/scaling-roofline-bcbf0df.md`, same model and rule as § 6): dense n = 4000 a = 1 and a = 4
are compute-bound at t ≤ 8 (28–39% of the DRAM roof), memory-bound at t = 10–14 (50–59%) and **overhead-bound at t = 16**
(efficiency 21% / 23% < 25%; Phase 0: compute-bound at t = 16, 49% / 46% of the roof). Sparse n = 10⁵ k = 10 and k = 100
are compute-bound at t ≤ 14 (≤ 1% of the L3 roof / 4–8% of the DRAM roof) and overhead-bound at t = 16 (19% / 24%;
Phase 0 compute-bound at every T).

**Size scaling** (`sizes-bcbf0df-cpu-t{1,6,16}.json`): dense O-max at 1 thread costs 1.48–2.34 ns/nnz (Phase 0
3.30–4.89), 20–22% of the L3 roof for n ≤ 1000 and 28–30% of the DRAM roof for n ≥ 2000 (Phase 0 9–10% / 26–28%);
sparse O-max costs 26.26–34.55 ns/nnz at k = 10 and 18.54–20.95 at k = 100 (Phase 0 54.18–65.02 / 40.52–46.76), ≤ 5% of
any roof at t = 1, 6 and 16. At t = 16 all 13 size cases are overhead-bound (efficiency 9–24%; Phase 0 21–66%); at t = 6, dense n = 250 and
500 and sparse n = 1000 k = 10 are overhead-bound (efficiency 29%, 21%, 22%), the others compute-bound; at t = 1,
dense n = 250 is overhead-bound (92.3 µs < 100 µs).

### 11.5 CPU profiles

`julia --project=benchmark --threads=T benchmark/profile.jl --case <case> --entries <the Phase 0 entries> --out <scratch>`,
one process per case and thread count, with the entries and thread counts of each Phase 0 summary (25 processes for the
15 cases). The per-thread-count outputs were joined into one file per case, header of the first run plus the run
sections of the second (0r Finding F-1): `benchmark/profiles/bcbf0df/<case>.md`, same runs (thread counts) and entries
as `benchmark/profiles/<case>.md`. The control-synthesis cases now have one t = 1 run (Phase 0: two). Every profiled
call passes its reference check (48 `pass` lines against `reference/cpu-Float64`, max |ΔV| = 0; 8 `bellman_cs` lines
against the default cache, max |ΔV| = 0). Shares use the § 5 rule (self-time samples / all samples of the listed
self-time table); the same parser applied to the Phase 0 files reproduces the shares cited in § 5/§ 7 within 1.5
percentage points (bracketed values in § 11.6).

| profile (threads, entry) | share | Phase 0 (`profiles/`) | 0r (`profiles/bcbf0df/`) |
|---|---|---:|---:|
| `real-multiObj_robotIMDP` (t=1, `bellman`) | `_by` | 67.3% | 69.6% |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` (t=1, `bellman`) | `_by` | 49.6% | 50.9% |
| `fimdp-sparse-v3-d20-k5-a1-omax` (t=1, `bellman`) | `_by` | 58.4% | 59.2% |
| `fimdp-dense-v2-d50-a1-omax` (t=1, `bellman`) | `_by` | 21.4% | 22.6% |
| `imdp-sparse-n100000-nnz100-a1` (t=1, `bellman`) | `_by` | 8.0% | 8.1% |
| `real-multiObj_robotIMDP` (t=1, `bellman`) | `Base/sort.jl` | 15.0% | 14.2% |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` (t=1, `bellman`) | `Base/sort.jl` | 13.0% | 10.3% |
| `fimdp-dense-v2-d50-a1-omax` (t=1, `bellman`) | `Base/sort.jl` | 11.0% | 10.3% |
| `fimdp-sparse-v3-d20-k5-a1-omax` (t=1, `bellman`) | `Base/sort.jl` | 13.4% | 12.1% |
| `imdp-sparse-n10000-nnz100-a4` (t=1, `bellman`) | `_setindex!` | 25.0% | 25.6% |
| `imdp-sparse-n100000-nnz100-a1` (t=1, `bellman`) | `_setindex!` | 26.0% | 25.2% |
| `fimdp-sparse-v3-d20-k5-a1-omax` (t=1, `bellman`) | `_setindex!` | 6.6% | 6.5% |
| `fimdp-dense-v2-d50-a1-omax` (t=1, `bellman`) | `_setindex!` | 12.7% | 12.6% |
| `imdp-dense-n1000-a4` (t=1, `bellman`) | gap walk (`min` + float `+ - *` + `gap_value`) | 80.6% | 82.3% |
| `imdp-dense-n4000-a4` (t=1, `bellman`) | gap walk | 82.4% | 84.5% |
| `imdp-dense-n1000-a4` (t=1, `bellman`) | `min` | 41.9% | 30.3% |
| `imdp-dense-n4000-a4` (t=1, `bellman`) | `min` | 42.1% | 36.7% |
| `imdp-dense-n1000-a4` (t=1, `bellman`) | float `+ - *` | 36.6% | 49.5% |
| `imdp-dense-n1000-a4` (t=1, `bellman`) | `dot` (BLAS) | 19.0% | 17.2% |
| `product-imdp-dense-n1000-a4-dfa4` (t=1, `bellman`) | `min` | 40.5% | 30.6% |
| `fimdp-sparse-v2-d10-k4-a1-mccormick` (t=1, `bellman`) | HiGHS (`libhighs.jl` frames) | 79.4% | 80.6% |
| `fimdp-sparse-v2-d10-k4-a1-vertex` (t=1, `bellman`) | `promotion.jl` | 35.9% | 37.6% |
| `fimdp-sparse-v3-d10-k3-a1-vertex` (t=1, `bellman`) | `promotion.jl` | 38.1% | 34.8% |
| `imdp-dense-n4000-a4` (t=16, `bellman`) | idle `wait()` | 59.1% | 78.9% |
| `imdp-dense-n100-a4` (t=16, `bellman`) | idle `wait()` | 82.7% | 84.8% |
| `imdp-dense-n100-a4` (t=16, `bellman`) | `wait` + `enq_work` | 87.1% | 89.3% |
| `imdp-sparse-n100000-nnz100-a1` (t=16, `bellman`) | idle `wait()` | 77.6% | 74.6% |
| `fimdp-sparse-v2-d10-k4-a1-mccormick` (t=16, `bellman`) | idle `wait()` | 73.0% | 81.1% |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` (t=16, `bellman`) | idle `wait()` | 73.1% | 77.4% |
| `real-multiObj_robotIMDP` (t=16, `bellman`) | idle `wait()` | 77.6% | 75.8% |

Steady-state `bellman!` allocation in the profiles: unchanged at t = 1 for every case (e.g. `fimdp-sparse-v2-d10-k4-a1-mccormick`
21 569 600 B, 411 000 allocations). At t = 16 the one-call `@allocated` of `product-imdp-sparse-n10000-nnz10-a4-dfa4`
is 15 394 672 B (Phase 0 10 274 672 B) and of `real-multiObj_robotIMDP` 87 984 B (Phase 0 61 376 B), while the
BenchmarkTools counts in `baseline-bcbf0df-cpu-t16.json` equal Phase 0 (+328 / +82 over t = 1); the profile figure is
a single call and is not used further.

### 11.6 Hypotheses H1–H9: cited measurements re-measured

Flag (**F**) = a share changed by more than 10 percentage points or a time by more than ×1.25 (either direction). Phase 0
values as cited in § 7; where the § 5 rule gives a slightly different figure for the same file it is shown in brackets.

| H | cited measurement (§ 7) | Phase 0 | 0r | flag |
|---|---|---|---|---|
| H1 | dynamic `_by` self time (t=1 `bellman`): real model / product sparse n=10⁴ / fIMDP v3-d20-k5 / sparse k=100 (`profiles/real-multiObj_robotIMDP.md`, `product-imdp-sparse-n10000-nnz10-a4-dfa4.md`, `fimdp-sparse-v3-d20-k5-a1-omax.md`, `imdp-sparse-n100000-nnz100-a1.md`) | 67% / 50% / 58% / 8% | 69.6% / 50.9% / 59.2% / 8.1% | — |
| H1 | 64 B per sparse column, 6.4 MB per call at 10⁵ columns; sparse IMDP solves allocate 0.05–3.72 GB (16 Float64 `solve_rvi`/`solve_ivi`, `baseline-*-cpu-t1.json`) | 64 B; 6 400 000 B; 0.05–3.72 GB | 64 B; 6 400 000 B; 0.05–3.72 GB (`baseline-bcbf0df-cpu-t1.json`) | — |
| H2 | t=16 vs t=14 median, dense n=4000 a=1 / a=4 (`scaling-*-cpu-t16.json` vs `-t14.json`) | 9.75 vs 7.75 ms / 41.95 vs 40.96 ms; t=16 slower than t=14 for 3 of 4 cases | 11.07 vs 6.86 ms / 40.42 vs 25.35 ms; 4 of 4 cases | **F** (a=4 t=14 ×0.62) |
| H2 | parallel efficiency t=16 / t ≤ 6, 4 strong-scaling cases (`scaling-roofline-*.md`) | 40–58% / 76–98% | 19–24% / 61–95% | **F** (t=16 −21 to −34 pp) |
| H2 | idle `wait()` share, t=16 profiles (all 21 t=16 entries; `profiles/imdp-dense-n4000-a4.md` t=16 `bellman`) | 59.1%–82.7%; n4000-a4 59.1% | 73.8%–84.8%; n4000-a4 78.9% | **F** (n4000-a4 +19.9 pp) |
| H3 | HiGHS share, t=1 `bellman` (`profiles/fimdp-sparse-v2-d10-k4-a1-mccormick.md`); allocations per call | 80% [79.4%]; 411 000 / 21.6 MB | 80.6%; 411 000 / 21 569 600 B | — |
| H4 | `promotion.jl` (vertex-sum products), t=1 `bellman` v2-d10-k4 / v3-d10-k3 | 36–38% [35.9% / 38.1%] | 37.6% / 34.8% | — |
| H5 | CUDA dense n=1000 a=1 Float64 `bellman` median (min), `baseline-*-cuda.json` | 5.94 ms (0.29 ms) | 6.08 ms / 5.90 ms / 5.90 ms (2.74 ms) | **F** (min ×9.4) |
| H5 | CUDA dense n=1000 a=1 Float64 `solve_rvi` median | 469.98 ms | 238.36 ms / 238.19 ms / 240.81 ms | **F** (×0.51) |
| H5 | trace `profiles/cuda-imdp-dense-n4000-a1.md`: Bellman kernel / call wall time; GPU busy in the 4 solve traces | 2.55 ms / 5.92 ms; 36–51% | 60.13 ms / 62.88 ms; 98.6–99.6% (GPU power-capped, 0r F-2) | **F** (kernel ×23.6) |
| H6 | gap walk share, t=1 `bellman` n=1000 a=4 / n=4000 a=4 (`profiles/imdp-dense-n1000-a4.md`, `imdp-dense-n4000-a4.md`) | 79–81% [80.6% / 82.4%] | 82.3% / 84.5% | — |
| H6 | `min(budget, gap[i])` share, same profiles | 42% [41.9% / 42.1%] | 30.3% / 36.7% | **F** (n=1000 −11.6 pp) |
| H6 | dense ns/nnz at t=1, n = 250–8000 (`sizes-*-cpu-t1.json`); % of the 1-thread DRAM roof for n ≥ 2000 | 3.30–4.89 ns; 26–28% | 1.48–2.34 ns; 28–30% | **F** (×0.45–×0.48) |
| H7 | `_setindex!` (tuple building), t=1 `bellman` (`profiles/imdp-sparse-n10000-nnz100-a4.md`, `imdp-sparse-n100000-nnz100-a1.md`) | 25% [25.0% / 26.0%] | 25.6% / 25.2% | — |
| H8 | idle `wait()` (with `enq_work`), t=16 `bellman` (`profiles/imdp-dense-n100-a4.md`) | 83% (87%) [82.7% (87.1%)] | 84.8% (89.3%) | — |
| H8 | `bellman` median t=16 vs t=8 (`baseline-*-cpu-t16.json`, `-t8.json`) | 36.2 µs vs 19.4 µs | 47.4 µs vs 31.0 µs | **F** (×1.31 / ×1.59) |
| H8 | threaded-path allocation per call, t=16 − t=1 (`baseline-*-cpu-t16.json`) | 82 / 7.1 KB | 82 / 7 104 B | — |
| H9 | allocations per call v2-d50 (`profiles/fimdp-dense-v2-d50-a1-omax.md`); `_setindex!` share v3-d20-k5 / v2-d50 | 255 000 / 8.2 MB; 7–13% [6.6% / 12.7%] | 255 000 / 8 160 000 B; 6.5% / 12.6% | — |

Flagged for the later specs: **H2** (`2b.1`), **H5** (`3b.1`), **H6** (`1b.3`) and **H8** (`2b.2`); H1, H3, H4, H7 and H9
(`1b.1`/`4b.3`, `4b.2`, `4b.1`, `1b.2`, `4b.4`) have no flagged change. Every predicted factor in § 7 is relative to the
Phase 0 files; the `Nb` experiments measure their own A side with `ab.jl`.

### 11.7 CUDA

Probe: `python3 harness/tools/harness/gpu_check.py probe /home/fresen/.julia/dev/IntervalMDP` →
`GPU_PROBE=FUNCTIONAL device=NVIDIA RTX PRO 500 Blackwell Generation Laptop GPU` (exit 0), before the runs and after the
reboot. Three separate processes `julia --project=benchmark benchmark/run.jl --suite full --backend cuda --eltype all --out
benchmark/results/baseline-bcbf0df-cuda{,-rerun1,-rerun2}.json` (started 2026-10-21 06:53, 20:21 (kept attempt 3 of
`-rerun1`) and 20:52 UTC), checked against the stored CUDA references (no `--write-reference`; `benchmark/reference/**`
unchanged, sha256 of all 206 files identical before and after 0r): 156 entries each — 87 `pass`, 41 `not-applicable`,
28 `solve_ivi` unsupported (B-2) — **0 invalid**, 0 no-reference. Spread over the three processes
(`compare.jl --spread`, `logs/0r-spread-cuda.{md,json}`): 128 entries, 16 > 5% (15 `workspace`, 1 `bellman`:
`fimdp-dense-v2-d10-a4-omax` Float64 7.1%), median 0.14%, max 44.4% (`imdp-sparse-n100000-nnz100-a4`/`workspace`).
CUDA profiles: `julia --project=benchmark benchmark/profile.jl --case <case> --entries <e> --backend cuda --eltype Float64
--out benchmark/profiles/bcbf0df/cuda-<case>.md` for the 5 cases of § 6.3, same entries; every reference check passes
(9 lines, max |ΔV| = 0; 2 `bellman_cs` lines vs the default cache, 0.0).

**Modes.** No entry is bimodal across the three 0r processes: the largest ratio max/min of the three medians is ×1.44
(`imdp-sparse-n100000-nnz100-a4`/`workspace` Float64; all `bellman`/`solve` entries ≤ ×1.08). The ≈ 6 ms floor of
§ 6.3 is still there, but per entry rather than per process: 11 (base) / 12 / 12 `bellman`/`workspace` medians lie in
5.5–6.5 ms, e.g. `imdp-dense-n100-a4`/`bellman` 5.89 ms in all three processes (Phase 0 46.8 / 48.1 / 47.9 µs), while
the entries with long (power-capped) kernels lie far above it, e.g. `imdp-dense-n4000-a4`/`bellman` Float64 224 ms.
A CLOCK verdict on a CUDA entry is not read as an explanation (the CPU probe says nothing about the GPU).

**0r Finding F-2 — the GPU ran power-capped at 6 W.** During `baseline-bcbf0df-cuda-rerun1` (attempt 2, 2026-10-21 19:50–19:51 UTC) `nvidia-smi -q`
reported `Current Power Limit 6.00 W` (default 35.00 W, max 45.00 W), `SW Power Cap: Active`, performance state P8 and an
SM clock of 180 MHz (max 3090 MHz) at up to 71% GPU utilisation (8 samples, 3 s apart); the `gpu:` lines of the CUDA pre-/post-run records in
`logs/0r-env.log` (taken between runs) show P8 at 180–240 MHz. The 0r CUDA times are therefore not maximum-performance numbers and do not
supersede § 3/§ 6.3 for planning Phase 3; whether the cap comes from the Performance platform profile, the driver now in
use (615.71.09 kernel module; Phase 0 ran with the mismatched 610.57.04 module) or the firmware is not established.
Re-measure after the operator has lifted the cap (`nvidia-smi -q -d POWER` should report the default limit).

Selected medians (`baseline-bcbf0df-cuda.json` / `-rerun1` / `-rerun2`; Phase 0 base file `baseline-20fc03b-cuda.json`):

| case | entry | eltype | 0r (3 processes) | 0r min | Phase 0 |
|---|---|---|---|---:|---:|
| imdp-dense-n100-a4 | bellman | Float64 | 5.89 ms / 5.89 ms / 5.89 ms | 669.1 µs | 46.8 µs |
| imdp-dense-n100-a4 | bellman | Float32 | 5.90 ms / 5.89 ms / 5.89 ms | 223.1 µs | 19.1 µs |
| imdp-dense-n1000-a1 | bellman | Float64 | 6.08 ms / 5.90 ms / 5.90 ms | 2.74 ms | 5.94 ms |
| imdp-dense-n1000-a1 | bellman | Float32 | 5.90 ms / 5.89 ms / 5.89 ms | 814.9 µs | 60.4 µs |
| imdp-dense-n4000-a4 | bellman | Float64 | 223.98 ms / 224.19 ms / 224.27 ms | 221.13 ms | 12.11 ms |
| imdp-dense-n4000-a4 | bellman | Float32 | 118.88 ms / 119.04 ms / 118.95 ms | 115.84 ms | 7.70 ms |
| imdp-sparse-n10000-nnz10-a4 | bellman | Float64 | 17.55 ms / 17.55 ms / 17.55 ms | 14.20 ms | 6.04 ms |
| imdp-sparse-n10000-nnz10-a4 | bellman | Float32 | 6.99 ms / 7.04 ms / 6.97 ms | 4.08 ms | 6.02 ms |
| imdp-sparse-n100000-nnz100-a1 | bellman | Float64 | 99.75 ms / 99.77 ms / 99.75 ms | 96.88 ms | 9.36 ms |
| imdp-sparse-n100000-nnz100-a1 | bellman | Float32 | 48.08 ms / 48.05 ms / 48.07 ms | 45.16 ms | 6.15 ms |
| imdp-sparse-n100000-nnz100-a4 | bellman | Float64 | 352.56 ms / 352.56 ms / 352.54 ms | 349.64 ms | 27.29 ms |
| imdp-sparse-n100000-nnz100-a4 | bellman | Float32 | 179.70 ms / 179.66 ms / 179.64 ms | 176.82 ms | 16.27 ms |
| fimdp-dense-v2-d50-a1-omax | bellman | Float64 | 51.19 ms / 51.20 ms / 51.20 ms | 48.33 ms | 6.13 ms |
| fimdp-dense-v2-d50-a1-omax | bellman | Float32 | 25.11 ms / 25.11 ms / 25.07 ms | 21.92 ms | 6.03 ms |
| real-multiObj_robotIMDP | bellman | Float64 | 5.90 ms / 5.90 ms / 5.90 ms | 426.3 µs | 43.9 µs |
| imdp-dense-n1000-a1 | solve_rvi | Float64 | 238.36 ms / 238.19 ms / 240.81 ms | 237.25 ms | 469.98 ms |
| imdp-dense-n1000-a1 | solve_rvi | Float32 | 76.89 ms / 76.77 ms / 76.86 ms | 76.12 ms | 7.27 ms |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi | Float64 | 23.44 s / 23.44 s / 23.44 s | 23.44 s | 1.88 s |
| imdp-sparse-n100000-nnz100-a4 | solve_rvi | Float32 | 11.83 s / 11.83 s / 11.83 s | 11.83 s | 1.11 s |
| fimdp-dense-v2-d50-a1-omax | solve_rvi | Float64 | 4.27 s / 4.27 s / 4.27 s | 4.27 s | 534.84 ms |
| fimdp-dense-v2-d50-a1-omax | solve_rvi | Float32 | 1.95 s / 1.95 s / 1.95 s | 1.95 s | 521.81 ms |
| real-multiObj_robotIMDP | solve_rvi | Float64 | 50.51 ms / 51.21 ms / 50.45 ms | 49.90 ms | 6.37 ms |
| cs-imdp-sparse-n10000-nnz100-a4 | solve_cs_stationary | Float64 | 2.33 s / 2.33 s / 2.33 s | 2.33 s | 396.80 ms |

CUDA profiles (`profiles/bcbf0df/cuda-*.md` vs `profiles/cuda-*.md`): the Bellman kernel of `imdp-dense-n4000-a1` takes
60.13 ms per call (Phase 0 2.55 ms), a call 62.88 ms (5.92 ms); `imdp-sparse-n100000-nnz10-a1` 45.31 ms (2.96 ms);
`fimdp-dense-v2-d50-a1-omax` 48.21 ms (3.15 ms); `real-multiObj_robotIMDP` 356.2 µs (26.7 µs). In the four solve traces
of § 6.3 the GPU is busy 98.6–99.6% of the trace (Phase 0 36–51%), so with the cap the ≈ 3 ms host floor of § 6.3 is
hidden behind the slowed kernels.

### 11.8 0r Findings

* **F-1 — `profile.jl` writes one run per `--out` without `--append`.** A Phase 0 summary with t = 1 and t = 16 runs
  cannot be reproduced into one file without `--append`, which 0r must not use. Nearest working form: one process per
  thread count with `--out` into the scratchpad, then the files were joined (first file whole, the `## Run` sections of
  the second appended by a shell script). The content of each run section is exactly what `profile.jl` wrote.
* **F-2 — GPU power cap (6 W of 35 W)**, § 11.7. The CUDA baseline of 0r is valid (all references pass) but not a
  maximum-performance measurement.
* **F-3 — interactive use during a timed run is only caught at the post-run check.** The wrapper checks the
  environment before and after each process, not during it; the one case (VS Code and Julia started during
  `baseline-bcbf0df-cuda-rerun1`) was caught by the post-run check and discarded.

## 12. Phase 1 experiments

### 12.1 `1b.1` — H1: type-stable ordering in the sparse O-max sort (IMDP/product) — **accepted**

**Hypothesis (§ 7 item 1).** The keyword call `sort!(Vp_workspace; rev = upper_bound, by = first, scratch = …)` in
the sparse O-max `state_action_bellman` builds its ordering from a runtime `Bool` and an unspecialised `by::Function`, so
every column goes through dynamic `Base.Order._by` dispatch and allocates (Phase 0: 67% of samples for the real model,
50% for `product-imdp-sparse-n10000-nnz10-a4-dfa4`, 8% at k = 100; 64 B per sparse column, § 5 and § 11.6).
*Prediction:* 2–3× on k ≤ 10 cases and the real model, 1.1–1.3× at k = 100, zero steady-state allocations.

**Change (diff against `6ea35af`; uncommitted at hand-off, committed by Ops as `283e66c`).** `src/bellman.jl` only:

* The two O-max `_bellman_helper!` methods (single-threaded and threaded workspaces) are merged into one method for
  `Union{OMaxWorkspace, ThreadedOMaxWorkspace}` that runs `bellman_precomputation!` and then calls the function barrier
  `omax_state_loop!(…, upper_bound ? Val(true) : Val(false), …)`, with one method per workspace kind (plain loop /
  `@threadstid` loop). The state loop is therefore compiled for a concrete `Val`; the parameter keeps its name
  `upper_bound` through `state_bellman!` and `state_action_bellman`.
* The sparse `state_action_bellman` sorts with the positional form
  `sort!(workspace.values_gaps, 1, n, Base.Sort.DEFAULT_STABLE, omax_ordering(upper_bound), scratch(workspace))` on the
  parent buffer (no keyword `NamedTuple`, no runtime-typed ordering). `omax_ordering(::Val{false}) =
  Base.Order.By(first, Base.Order.Forward)` and `omax_ordering(::Val{true}) = Base.Order.By(first, Base.Order.Reverse)`
  are exactly the orderings `ord(isless, first, rev, Forward)` builds for `rev = false/true`, and the algorithm is the
  keyword default (`defalg` = `DEFAULT_STABLE`; `maybe_apply_initial_optimizations` is the identity for it in Julia 1.11
  and 1.13). A stable sort's output is determined by the ordering, so the permutation (ties in support order) is unchanged.
* Not changed: the dense `sortperm!(permutation(workspace), V; rev = upper_bound, …)` (once per call, not per column,
  and cited verbatim by the Lean docstrings), the factored `orthogonal_inner_bellman!` (sub-phase `4b.3` stays open; no
  shared helper was introduced), `ext/` (the CUDA workspaces have their own `_bellman_helper!` methods and call none of
  the changed functions). `lean/` is unchanged; `python3 lean/scripts/check_julia_refs.py`: 0 offenders.
* Test: new item "perf_equivalence: sparse O-max sort ordering (1b.1)" in `test/base/perf_equivalence.jl` (both
  orderings, ties, untouched buffer tail, compared with `sort(pairs; rev, by = first)`).

**Equivalence.** Single `bellman!` calls in all four `upper_bound`/`maximize` modes on 21 registry cases (every
`imdp-sparse-*`, `imdp-dense-*`, `product-imdp-*` case and the real model; default workspace, `NoStrategyCache` and a
`TimeVaryingStrategyCache`): 84 of 84 value vectors `==` and 84 of 84 strategy arrays `==` between `6ea35af` and the
candidate. `Pkg.test()` passes with 1 thread and with `--threads=auto` (12038 of 12038 each; 12032 on `6ea35af`, the
difference is the 6 tests of the new item). The benchmark correctness check passes for every entry of every kept round
file below.

**Allocations and JET.** Steady-state `bellman!` at 1 thread allocates 0 bytes on the candidate for every sparse IMDP,
sparse product and real-model entry (63 records over the kept `1b.1-t1-*-r?-B.json` files), against 52 992–25 600 000
bytes on `6ea35af` (`memory_bytes` of the A-side records of the same 13 cases; 64 B per column, a column being a
state–action pair of the model or of the product: 828 for the real model, 4000–160 000 for the sparse products,
10 000–400 000 for the sparse IMDPs). At 16 threads the candidate's `bellman!` allocates 8128 B (sparse IMDP),
34 560 B (sparse product), 8384 B (real model), the same order as the unchanged dense entries (7104 B / 30 464 B); no
entry allocates more than on `6ea35af`. `JET.report_opt(…; target_modules = (IntervalMDP,))` on the `bellman!` closure:
0 reports on both refs for 17 cases × 2 `upper_bound` values.

**Method.** `benchmark/ab.jl --a 6ea35af --b 71c8c74 --rounds 3` (A B A B A B, separate processes, the invoking
checkout's harness on both sides). `71c8c74` is an unreferenced commit object of the candidate working tree
(`git commit-tree` on `6ea35af` with `src/bellman.jl` and `test/base/perf_equivalence.jl`; no branch or ref moved).
`ab.jl` does not repeat a round whose clock reference is `NOT settled`, so a driver moved such a round *pair* (both
sides) to `benchmark/results/logs/1b.1-retries/<label>/` and let `ab.jl` resume, which re-runs the pair A then B.
Attempts per kept round pair (r1/r2/r3): `t1-target` 4/2/4, `t1-recheck` 2/1/2, `t1-regr` 2/2/2, `t1-regr2` 3/3/3,
`t16` 1/1/1. Labels: `1b.1-t1-target` (target cases), `1b.1-t1-recheck` (the two target `bellman` entries whose A-side
spread was > 5% in `t1-target`), `1b.1-t1-regr` and `1b.1-t1-regr2` (secondary nnz100 cases and the regression cases at
1 thread; two independent runs), `1b.1-t16` (target, secondary and regression cases at 16 threads).

**Environment.** 2026-10-22 09:41 – 22:21 UTC. Intel Core Ultra 7 255H, kernel 7.2.10-200.fc44, Julia 1.13.1,
`platform_profile` = performance, EPP and governor `performance`, `intel_pstate/no_turbo` = 0, AC online,
`/sys/fs/cgroup/cpuset.cpus.isolated` empty; compact pinning (ThreadPinning.jl): 1 thread → CPU 0 (P core); 16 threads →
CPUs 0–15 (6 P, 8 E, 2 LP-E), `JULIA_EXCLUSIVE` unset (from each file's `environment` block). Firefox ran during the
session (under 11% CPU at each check); no other Julia process. `loadavg_at_start` in the kept 1-thread files is
0.96–3.27; the 3.27 (`t1-target` r1-A) is the decaying 1-minute average after the preceding 16-thread run, not another
process.

**Clock.** The run-start reference (`lib/clock.jl`, median of 9 probes) is 196.5 µs in every kept round file. Settled
(probe range ≤ 2%) in all 6 rounds of `t1-target`, `t1-recheck` and `t16`; `NOT settled` in r3-A, r1-B, r2-B of
`t1-regr` (ranges 50.0%, 2.5%, 21.4%) and in r2-A, r1-B of `t1-regr2` (2.0%, 2.5%) after the attempts above. No entry in
the five kept summaries has a CLOCK verdict (`compare.jl`, from the pre-trial `clock_probe_ratio`). One of the 750
records in the 30 kept round files was measured with a deviating clock (`clock_state` = deviating, pre-trial
`clock_probe_ratio` 1.50): `t1-regr2` r1-B `imdp-dense-n4000-a4`/`solve_rvi`. `compare.jl` gives CLOCK only when the
difference would count, and that entry is "no change" (pooled B/A 1.011, per round 1.003–1.015). The informational
post-trial `clock_after_deviation` is not used.

**Results.** Columns: pooled medians over the three rounds (`compare.jl`), B/A = candidate / baseline, per-round B/A,
Mann–Whitney p, `compare.jl` verdict (speedup: ≥ 5% faster in every round or p < 0.01), A/B spread = (max − min) / min
of the three round medians, steady-state bytes per call (constant over rounds unless listed per round).
Summaries: `benchmark/results/logs/ab/<label>/<label>-summary.md` (local).

*CPU, 1 thread, target cases* (`benchmark/results/1b.1-t1-target-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `imdp-sparse-n10000-nnz10-a1` | `bellman` | 2.81 ms | 1.18 ms | 0.418 | 0.413, 0.417, 0.424 | 0 | speedup | 1.2% | 1.5% | 640000→0 |
| `imdp-sparse-n10000-nnz10-a1` | `solve_rvi` | 283.91 ms | 115.36 ms | 0.406 | 0.406, 0.404, 0.414 | 1.4e-21 | speedup | 4.1% | 2.3% | 61120896→320896 |
| `imdp-sparse-n10000-nnz10-a4` | `bellman` | 11.50 ms | 4.83 ms | 0.420 | 0.418, 0.416, 0.430 | 0 | speedup | 2.6% | 0.8% | 2560000→0 |
| `imdp-sparse-n10000-nnz10-a4` | `solve_rvi` | 537.38 ms | 219.37 ms | 0.408 | 0.406, 0.401, 0.417 | 5e-12 | speedup | 4.3% | 1.9% | 116000928→800928 |
| `imdp-sparse-n100000-nnz10-a1` | `bellman` | 29.28 ms | 12.41 ms | 0.424 | 0.422, 0.399, 0.434 | 9.3e-284 | speedup | 6.4% | 2.3% | 6400000→0 |
| `imdp-sparse-n100000-nnz10-a1` | `solve_rvi` | 2.885 s | 1.205 s | 0.418 | 0.413, 0.415, 0.426 | 3.4e-06 | speedup | 3.0% | 2.5% | 604800896→3200896 |
| `imdp-sparse-n100000-nnz10-a4` | `bellman` | 122.38 ms | 49.98 ms | 0.408 | 0.405, 0.393, 0.416 | 9.4e-70 | speedup | 4.1% | 1.6% | 25600000→0 |
| `imdp-sparse-n100000-nnz10-a4` | `solve_rvi` | 5.534 s | 2.283 s | 0.412 | 0.407, 0.411, 0.420 | 3.4e-06 | speedup | 2.6% | 0.5% | 1160000928→8000928 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `bellman` | 1.10 ms | 460.43 µs | 0.419 | 0.414, 0.423, 0.420 | 0 | speedup | 0.2% | 2.2% | 256000→0 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `solve_dfa` | 175.92 ms | 67.78 ms | 0.385 | 0.379, 0.385, 0.390 | 4e-34 | speedup | 2.8% | 2.9% | 40217048→89048 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `bellman` | 4.49 ms | 1.89 ms | 0.422 | 0.417, 0.423, 0.424 | 0 | speedup | 1.1% | 1.2% | 1024000→0 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `solve_dfa` | 231.94 ms | 92.34 ms | 0.398 | 0.390, 0.403, 0.404 | 1.6e-25 | speedup | 2.9% | 2.4% | 51593080→137080 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `bellman` | 11.41 ms | 4.92 ms | 0.431 | 0.425, 0.433, 0.436 | 0 | speedup | 1.5% | 1.2% | 2560000→0 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `solve_dfa` | 1.738 s | 709.38 ms | 0.408 | 0.403, 0.407, 0.410 | 2.3e-06 | speedup | 2.7% | 3.0% | 382961048→881048 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `bellman` | 46.06 ms | 19.31 ms | 0.419 | 0.418, 0.405, 0.423 | 0 | speedup | 5.2% | 1.5% | 10240000→0 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `solve_dfa` | 2.336 s | 946.78 ms | 0.405 | 0.404, 0.406, 0.404 | 3.4e-06 | speedup | 2.8% | 3.3% | 508241080→1361080 |
| `real-multiObj_robotIMDP` | `bellman` | 160.38 µs | 14.61 µs | 0.091 | 0.094, 0.090, 0.091 | 0 | speedup | 2.4% | 7.5% | 52992→0 |
| `real-multiObj_robotIMDP` | `solve_rvi` | 13.13 ms | 1.24 ms | 0.094 | 0.093, 0.095, 0.096 | 0 | speedup | 4.2% | 0.8% | 4415920→17584 |

*CPU, 1 thread, re-check of the two target `bellman` entries with A-side spread > 5% above* (6.4%, 5.2%;
`benchmark/results/1b.1-t1-recheck-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `imdp-sparse-n100000-nnz10-a1` | `bellman` | 29.07 ms | 12.46 ms | 0.429 | 0.431, 0.422, 0.429 | 3.5e-285 | speedup | 0.3% | 2.0% | 6400000→0 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `bellman` | 45.76 ms | 19.30 ms | 0.422 | 0.421, 0.420, 0.423 | 0 | speedup | 0.8% | 1.3% | 10240000→0 |

*CPU, 1 thread, secondary (nnz100) and regression cases, second run* (`benchmark/results/1b.1-t1-regr2-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-dense-n1000-a4` | `solve_cs_stationary` | 667.43 ms | 668.00 ms | 1.001 | 0.988, 1.003, 1.004 | 0.65 | no change | 2.0% | 0.4% | 92792→92792 |
| `cs-imdp-dense-n1000-a4` | `solve_cs_timevarying` | 85.22 ms | 85.11 ms | 0.999 | 0.997, 0.999, 1.003 | 0.47 | no change | 0.4% | 0.5% | 134600→134600 |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_stationary` | 5.203 s | 4.536 s | 0.872 | 0.883, 0.875, 0.866 | 3.4e-06 | speedup | 1.6% | 0.6% | 172363880→843880 |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_timevarying` | 748.72 ms | 635.29 ms | 0.848 | 0.900, 0.820, 0.845 | 1.2e-06 | speedup | 3.3% | 6.3% | 26845368→1245368 |
| `imdp-dense-n100-a1` | `bellman` | 15.71 µs | 15.81 µs | 1.006 | 1.003, 1.015, 1.000 | 0 | no change | 0.5% | 1.1% | 0→0 |
| `imdp-dense-n100-a1` | `solve_rvi` | 1.31 ms | 1.32 ms | 1.002 | 0.999, 1.009, 1.000 | 3.3e-142 | no change | 0.3% | 0.9% | 4832→4832 |
| `imdp-dense-n100-a4` | `bellman` | 62.24 µs | 62.45 µs | 1.003 | 1.001, 1.004, 1.003 | 0 | no change | 0.4% | 0.2% | 0→0 |
| `imdp-dense-n100-a4` | `solve_rvi` | 4.49 ms | 4.50 ms | 1.002 | 1.000, 1.003, 1.003 | 3e-142 | no change | 0.4% | 0.1% | 9552→9552 |
| `imdp-dense-n1000-a1` | `bellman` | 1.56 ms | 1.58 ms | 1.008 | 1.007, 1.013, 1.004 | 0 | no change | 0.5% | 0.7% | 0→0 |
| `imdp-dense-n1000-a1` | `solve_rvi` | 126.67 ms | 128.10 ms | 1.011 | 1.008, 1.013, 1.014 | 2e-12 | no change | 0.2% | 0.5% | 40656→40656 |
| `imdp-dense-n1000-a4` | `bellman` | 8.47 ms | 8.44 ms | 0.997 | 0.996, 0.996, 0.996 | 2.8e-31 | no change | 1.6% | 1.6% | 0→0 |
| `imdp-dense-n1000-a4` | `solve_rvi` | 667.16 ms | 667.65 ms | 1.001 | 0.981, 1.001, 1.029 | 0.69 | no change | 2.1% | 2.7% | 88688→88688 |
| `imdp-dense-n4000-a1` | `bellman` | 37.14 ms | 37.18 ms | 1.001 | 1.006, 1.001, 1.000 | 1.1e-19 | no change | 0.5% | 0.2% | 0→0 |
| `imdp-dense-n4000-a1` | `solve_rvi` | 2.987 s | 3.009 s | 1.007 | 1.001, 0.998, 1.021 | 0.59 | no change | 1.0% | 2.3% | 160592→160592 |
| `imdp-dense-n4000-a4` | `bellman` | 148.78 ms | 149.07 ms | 1.002 | 1.002, 1.002, 1.002 | 5.4e-10 | no change | 0.1% | 0.1% | 0→0 |
| `imdp-dense-n4000-a4` | `solve_rvi` | 11.930 s | 12.058 s | 1.011 | 1.003, 1.003, 1.015 | 0.056 | no change | 1.8% | 1.6% | 352624→352624 |
| `imdp-sparse-n10000-nnz100-a1` | `bellman` | 19.27 ms | 16.85 ms | 0.875 | 0.878, 0.879, 0.867 | 2.5e-179 | speedup | 1.0% | 0.4% | 640000→0 |
| `imdp-sparse-n10000-nnz100-a1` | `solve_rvi` | 1.610 s | 1.407 s | 0.874 | 0.875, 0.874, 0.876 | 3.4e-06 | speedup | 1.1% | 1.3% | 54723776→323776 |
| `imdp-sparse-n10000-nnz100-a4` | `bellman` | 81.72 ms | 68.59 ms | 0.839 | 0.852, 0.864, 0.850 | 2.5e-75 | speedup | 4.7% | 3.5% | 2560000→0 |
| `imdp-sparse-n10000-nnz100-a4` | `solve_rvi` | 5.136 s | 4.484 s | 0.873 | 0.879, 0.871, 0.851 | 3.4e-06 | speedup | 3.3% | 0.1% | 172323808→803808 |
| `imdp-sparse-n100000-nnz100-a1` | `bellman` | 213.14 ms | 180.97 ms | 0.849 | 0.852, 0.845, 0.852 | 6.3e-36 | speedup | 1.0% | 1.1% | 6400000→0 |
| `imdp-sparse-n100000-nnz100-a1` | `solve_rvi` | 17.103 s | 14.604 s | 0.854 | 0.872, 0.861, 0.836 | 3.4e-06 | speedup | 2.9% | 1.4% | 547203776→3203776 |
| `imdp-sparse-n100000-nnz100-a4` | `bellman` | 846.19 ms | 724.17 ms | 0.856 | 0.861, 0.869, 0.842 | 7.9e-41 | speedup | 1.8% | 1.4% | 25600000→0 |
| `imdp-sparse-n100000-nnz100-a4` | `solve_rvi` | 53.710 s | 45.661 s | 0.850 | 0.859, 0.863, 0.842 | 0.00041 | speedup | 1.6% | 1.9% | 1723203808→8003808 |
| `product-imdp-dense-n1000-a1-dfa4` | `bellman` | 6.23 ms | 6.24 ms | 1.002 | 1.006, 0.999, 1.000 | 5.7e-11 | no change | 0.3% | 1.0% | 0→0 |
| `product-imdp-dense-n1000-a1-dfa4` | `solve_dfa` | 903.62 ms | 908.12 ms | 1.005 | 1.007, 0.999, 1.026 | 0.56 | no change | 0.7% | 3.5% | 96808→96808 |
| `product-imdp-dense-n1000-a4-dfa4` | `bellman` | 33.81 ms | 33.74 ms | 0.998 | 0.995, 0.996, 1.003 | 7.5e-27 | no change | 0.5% | 0.3% | 0→0 |
| `product-imdp-dense-n1000-a4-dfa4` | `solve_dfa` | 4.140 s | 4.153 s | 1.003 | 0.961, 0.995, 1.012 | 0.8 | no change | 5.3% | 1.4% | 144840→144840 |
| `real-multiObj_robotIMDP` | `bellman` | 165.61 µs | 14.55 µs | 0.088 | 0.085, 0.087, 0.104 | 0 | speedup | 2.2% | 20.1% | 52992→0 |
| `real-multiObj_robotIMDP` | `solve_cs_stationary` | 13.67 ms | 1.15 ms | 0.084 | 0.107, 0.083, 0.084 | 0 | speedup | 2.1% | 30.3% | 4416848→18512 |
| `real-multiObj_robotIMDP` | `solve_rvi` | 13.65 ms | 1.23 ms | 0.090 | 0.090, 0.090, 0.091 | 0 | speedup | 1.9% | 0.6% | 4415920→17584 |

The first run (`benchmark/results/1b.1-t1-regr-r{1,2,3}-{A,B}.json`, same 31 entries) agrees: 0 regressions; the 18
entries of unchanged code (dense IMDP, dense product, dense control synthesis) have B/A 0.987–1.012 pooled and at most
1.029 in a round, all "no change"; the 13 others are speedups (imdp nnz100: B/A 0.856–0.896).

*CPU, 16 threads, all of the above* (`benchmark/results/1b.1-t16-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-dense-n1000-a4` | `solve_cs_stationary` | 202.38 ms | 201.03 ms | 0.993 | 0.991, 0.992, 0.996 | 0.15 | no change | 0.0% | 0.5% | 668856→668856 |
| `cs-imdp-dense-n1000-a4` | `solve_cs_timevarying` | 26.33 ms | 26.38 ms | 1.002 | 0.997, 1.016, 0.985 | 0.88 | no change | 2.2% | 1.2% | 210184→210184 |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_stationary` | 1.453 s | 1.186 s | 0.816 | 0.828, 0.778, 0.809 | 3.4e-06 | speedup | 2.4% | 5.2% | [182580392, 182580392, 268340392]→[11060392, 11060392, 11060392] |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_timevarying` | 227.14 ms | 192.78 ms | 0.849 | 0.853, 0.814, 0.869 | 8.9e-21 | speedup | 0.3% | 7.1% | [36583992, 36583992, 49383992]→[10983992, 10983992, 10983992] |
| `imdp-dense-n1000-a1` | `bellman` | 933.82 µs | 941.36 µs | 1.008 | 1.003, 1.020, 1.006 | 0.0035 | no change | 2.6% | 2.9% | 7104→7104 |
| `imdp-dense-n1000-a1` | `solve_rvi` | 76.30 ms | 76.86 ms | 1.007 | 1.005, 1.012, 1.004 | 0.35 | no change | 1.1% | 0.6% | 617584→617584 |
| `imdp-dense-n1000-a4` | `bellman` | 2.49 ms | 2.51 ms | 1.006 | 1.011, 1.009, 0.999 | 0.00095 | no change | 0.6% | 1.7% | 7104→7104 |
| `imdp-dense-n1000-a4` | `solve_rvi` | 202.49 ms | 203.08 ms | 1.003 | 1.005, 0.997, 1.007 | 0.51 | no change | 1.3% | 0.3% | 644784→644784 |
| `imdp-dense-n4000-a1` | `bellman` | 11.15 ms | 11.11 ms | 0.997 | 0.998, 1.014, 0.984 | 0.32 | no change | 1.6% | 1.4% | 7104→7104 |
| `imdp-dense-n4000-a1` | `solve_rvi` | 892.58 ms | 890.08 ms | 0.997 | 1.002, 1.001, 0.990 | 0.51 | no change | 0.2% | 1.0% | 730416→730416 |
| `imdp-dense-n4000-a4` | `bellman` | 41.21 ms | 41.19 ms | 0.999 | 0.995, 1.042, 0.956 | 0.37 | no change | 4.7% | 4.3% | 7104→7104 |
| `imdp-dense-n4000-a4` | `solve_rvi` | 3.358 s | 3.359 s | 1.000 | 1.004, 1.063, 0.948 | 0.34 | no change | 6.3% | 5.7% | 915824→915824 |
| `imdp-sparse-n10000-nnz10-a1` | `bellman` | 1.26 ms | 593.79 µs | 0.471 | 0.476, 0.484, 0.455 | 0 | speedup | 6.3% | 0.1% | [648128, 648128, 968128]→[8128, 8128, 8128] |
| `imdp-sparse-n10000-nnz10-a1` | `solve_rvi` | 138.21 ms | 75.59 ms | 0.547 | 0.538, 0.497, 0.607 | 6.5e-43 | speedup | 5.8% | 27.5% | [64304160, 64304160, 94704160]→[3504160, 3504160, 3504160] |
| `imdp-sparse-n10000-nnz10-a4` | `bellman` | 3.63 ms | 1.63 ms | 0.450 | 0.473, 0.451, 0.431 | 0 | speedup | 10.6% | 0.9% | [2568128, 2568128, 3848128]→[8128, 8128, 8128] |
| `imdp-sparse-n10000-nnz10-a4` | `solve_rvi` | 180.81 ms | 79.07 ms | 0.437 | 0.465, 0.432, 0.409 | 2.1e-32 | speedup | 13.9% | 2.1% | [125978272, 125978272, 183578272]→[10778272, 10778272, 10778272] |
| `imdp-sparse-n10000-nnz100-a1` | `bellman` | 6.00 ms | 4.48 ms | 0.747 | 0.768, 0.722, 0.754 | 0 | speedup | 3.5% | 4.4% | [648128, 648128, 968128]→[8128, 8128, 8128] |
| `imdp-sparse-n10000-nnz100-a1` | `solve_rvi` | 491.68 ms | 405.05 ms | 0.824 | 0.856, 0.832, 0.816 | 1.8e-10 | speedup | 2.6% | 2.6% | [57868960, 57868960, 85068960]→[3468960, 3468960, 3468960] |
| `imdp-sparse-n10000-nnz100-a4` | `bellman` | 22.11 ms | 18.74 ms | 0.848 | 0.829, 0.872, 0.850 | 5.2e-215 | speedup | 1.0% | 4.1% | [2568128, 2568128, 3848128]→[8128, 8128, 8128] |
| `imdp-sparse-n10000-nnz100-a4` | `solve_rvi` | 1.459 s | 1.231 s | 0.844 | 0.825, 0.876, 0.854 | 3.4e-06 | speedup | 1.1% | 6.1% | [182523168, 182523168, 268283168]→[11003168, 11003168, 11003168] |
| `imdp-sparse-n100000-nnz10-a1` | `bellman` | 10.36 ms | 4.70 ms | 0.454 | 0.501, 0.403, 0.474 | 0 | speedup | 6.3% | 23.2% | [6408128, 6408128, 9608128]→[8128, 8128, 8128] |
| `imdp-sparse-n100000-nnz10-a1` | `solve_rvi` | 1.045 s | 497.71 ms | 0.476 | 0.505, 0.471, 0.464 | 1.1e-07 | speedup | 11.3% | 2.5% | [629576032, 629576032, 930376032]→[27976032, 27976032, 27976032] |
| `imdp-sparse-n100000-nnz10-a4` | `bellman` | 38.33 ms | 14.94 ms | 0.390 | 0.440, 0.362, 0.368 | 1.6e-229 | speedup | 23.9% | 7.5% | [25608128, 25608128, 38408128]→[8128, 8128, 8128] |
| `imdp-sparse-n100000-nnz10-a4` | `solve_rvi` | 1.791 s | 721.05 ms | 0.403 | 0.413, 0.390, 0.388 | 2.3e-06 | speedup | 10.4% | 7.2% | [1256378272, 1256378272, 1832378272]→[104378272, 104378272, 104378272] |
| `imdp-sparse-n100000-nnz100-a1` | `bellman` | 54.65 ms | 47.99 ms | 0.878 | 0.904, 0.845, 0.887 | 1.5e-90 | speedup | 2.8% | 4.9% | [6408128, 6408128, 9608128]→[8128, 8128, 8128] |
| `imdp-sparse-n100000-nnz100-a1` | `solve_rvi` | 4.667 s | 4.008 s | 0.859 | 0.897, 0.849, 0.850 | 3.4e-06 | speedup | 4.9% | 1.9% | [571948960, 571948960, 843948960]→[27948960, 27948960, 27948960] |
| `imdp-sparse-n100000-nnz100-a4` | `bellman` | 212.57 ms | 186.15 ms | 0.876 | 0.876, 0.894, 0.864 | 4.7e-40 | speedup | 3.3% | 1.4% | [25608128, 25608128, 38408128]→[8128, 8128, 8128] |
| `imdp-sparse-n100000-nnz100-a4` | `solve_rvi` | 14.006 s | 12.133 s | 0.866 | 0.873, 0.868, 0.853 | 3.4e-06 | speedup | 1.9% | 0.6% | [1819803168, 1819803168, 2677403168]→[104603168, 104603168, 104603168] |
| `product-imdp-dense-n1000-a1-dfa4` | `bellman` | 3.89 ms | 3.87 ms | 0.994 | 1.002, 0.997, 0.980 | 0.25 | no change | 1.3% | 0.9% | 30464→30464 |
| `product-imdp-dense-n1000-a1-dfa4` | `solve_dfa` | 526.13 ms | 523.83 ms | 0.996 | 0.991, 1.006, 0.991 | 0.27 | no change | 0.4% | 1.1% | 4485112→4485112 |
| `product-imdp-dense-n1000-a4-dfa4` | `bellman` | 10.12 ms | 10.11 ms | 1.000 | 0.986, 1.017, 0.999 | 0.53 | no change | 1.5% | 2.9% | 30464→30464 |
| `product-imdp-dense-n1000-a4-dfa4` | `solve_dfa` | 1.254 s | 1.254 s | 1.000 | 0.988, 1.007, 0.989 | 0.65 | no change | 1.1% | 2.1% | 3985272→3985272 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `bellman` | 562.94 µs | 308.60 µs | 0.548 | 0.566, 0.616, 0.510 | 0 | speedup | 9.0% | 10.9% | [290560, 290560, 418560]→[34560, 34560, 34560] |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `solve_dfa` | 134.79 ms | 78.18 ms | 0.580 | 0.592, 0.591, 0.559 | 3.1e-39 | speedup | 6.1% | 0.8% | [45885416, 45885416, 65949416]→[5757416, 5757416, 5757416] |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `bellman` | 2.23 ms | 1.03 ms | 0.461 | 0.436, 0.493, 0.464 | 0 | speedup | 12.9% | 1.0% | [1058560, 1058560, 1570560]→[34560, 34560, 34560] |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `solve_dfa` | 129.75 ms | 54.28 ms | 0.418 | 0.409, 0.442, 0.406 | 7.1e-45 | speedup | 9.0% | 2.3% | [54301288, 54301288, 80029288]→[2845288, 2845288, 2845288] |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `bellman` | 5.47 ms | 1.71 ms | 0.313 | 0.314, 0.323, 0.303 | 0 | speedup | 5.7% | 0.9% | [2594560, 2594560, 3874560]→[34560, 34560, 34560] |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `solve_dfa` | 856.33 ms | 403.67 ms | 0.471 | 0.623, 0.471, 0.446 | 4.7e-07 | speedup | 9.9% | 26.9% | [390530216, 390530216, 581570216]→[8450216, 8450216, 8450216] |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `bellman` | 15.19 ms | 6.61 ms | 0.435 | 0.445, 0.447, 0.411 | 0 | speedup | 10.4% | 1.9% | [10274560, 10274560, 15394560]→[34560, 34560, 34560] |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `solve_dfa` | 756.54 ms | 331.11 ms | 0.438 | 0.448, 0.438, 0.407 | 1.2e-08 | speedup | 10.7% | 0.6% | [519563368, 519563368, 773003368]→[12683368, 12683368, 12683368] |
| `real-multiObj_robotIMDP` | `bellman` | 95.33 µs | 44.12 µs | 0.463 | 0.476, 0.477, 0.441 | 0 | speedup | 5.8% | 3.8% | [61376, 61376, 87872]→[8384, 8384, 8384] |
| `real-multiObj_robotIMDP` | `solve_cs_stationary` | 13.27 ms | 6.07 ms | 0.458 | 0.476, 0.461, 0.441 | 0 | speedup | 7.1% | 0.7% | [5321104, 5321104, 7520272]→[922768, 922768, 922768] |
| `real-multiObj_robotIMDP` | `solve_rvi` | 13.12 ms | 6.04 ms | 0.460 | 0.477, 0.461, 0.446 | 0 | speedup | 6.8% | 0.4% | [5320176, 5320176, 7519344]→[921840, 921840, 921840] |

**Evidence check (Phase 1 rule, § 10.1).**

* *Target cases, 1 thread:* every round of `t1-target` has a settled reference. The A-side spread is ≤ 5% for 16 of
  18 entries; the other two (`imdp-sparse-n100000-nnz10-a1`/`bellman` 6.4%, `product-imdp-sparse-n10000-nnz10-a4-dfa4`/
  `bellman` 5.2%) were re-run in `t1-recheck` (all rounds settled, A-side spread 0.3% and 0.8%, B/A 0.429 and 0.422).
  All 18 target entries are therefore evidence, and all 18 are speedups.
* *16 threads:* every round settled. The A-side spread is > 5% for 20 of 43 entries (19 sparse IMDP / sparse product /
  real-model entries, where `6ea35af` itself varies, and `imdp-dense-n4000-a4`/`solve_rvi` 6.3%). The 13 other entries
  of unchanged code have A-side spread ≤ 5% and are "no change" (B/A 0.993–1.008 pooled).
* *Secondary and regression cases, 1 thread:* both runs keep `NOT settled` rounds after the attempts above (see Clock), so
  under the rule these entries are not evidence (UNAVAILABLE, Finding F-1 below). Both runs agree: no regression on any
  entry, the unchanged-code entries are "no change" (pooled B/A 0.987–1.012), the nnz100 entries are speedups. QE's
  settled run `1b.1-qe-t1-regr` closes F-1 for the unchanged-code entries (see F-1).

**Verdict: accepted.** Speedup on all 18 target entries at 1 thread (synthetic k = 10 cases B/A 0.385–0.431, i.e.
2.32–2.60×, with the two re-checked entries taken from `t1-recheck`; real model `bellman` 0.091 = 11.0×, `solve_rvi`
0.094 = 10.6×), no regression (> 3%) on any entry of any run (5 A/Bs, 1 and 16 threads), and the steady-state 1-thread
`bellman!` allocation is 0 bytes on every sparse IMDP, sparse product and real-model entry. Against the prediction:
k ≤ 10 inside 2–3×; the real model is far above it (the robot model's columns are short, so the per-column dispatch and
allocation dominated); k = 100 (secondary, `t1-regr2`) B/A 0.839–0.875 (1.14–1.19×), inside 1.1–1.3×. At 16 threads the
changed entries have B/A 0.313–0.878. The factored O-max sort is not changed (4b.3 remains planned).

**Findings (1b.1).** No `S-`, `I-`, `T-` or `B-` Finding: values and strategies are identical, no tier-1/tier-2
interface changed (all changed names are internal: `_bellman_helper!`, `omax_state_loop!`, `omax_ordering`,
`state_action_bellman`), no trade-off.

* **F-1 — the 1-thread regression check is UNAVAILABLE under the Phase 1 evidence rule.** In two independent 3-round
  A/Bs (`t1-regr`, `t1-regr2`; 2 and 3 attempts per round pair) some rounds kept a `NOT settled` reference (ranges
  2.0–50.0%). Their numbers show no regression (unchanged-code entries pooled B/A ≤ 1.012, per round ≤ 1.029), and the
  16-thread run, fully settled, shows none either. A QE spot-check of the unchanged-code entries in a settled session
  would close it. **Closed (QE).** QE's independent 1-thread A/B `1b.1-qe-t1-regr` (`6ea35af` vs the candidate, 3 rounds)
  measured 10 unchanged-code entries (dense IMDP/product `bellman`, `cs-imdp-dense-n1000-a4` CS solves) with all 6
  round references settled (probe ranges 0.0–0.8%) and A-side spread ≤ 1.1%: all 10 "no change", pooled B/A
  0.992–1.004, per round ≤ 1.007 (`benchmark/results/logs/ab/1b.1-qe-t1-regr/1b.1-qe-t1-regr-summary.md`, local).
* **F-2 — `ab.jl` does not repeat `NOT settled` rounds.** This session needed up to 4 attempts per round pair; a scratch
  driver moved such pairs to `benchmark/results/logs/1b.1-retries/` and resumed `ab.jl`. A `--retry-not-settled N`
  option in `ab.jl` (repeating the pair, A then B) would make this reproducible from the committed harness.

### 12.2 `1b.2` — H7: sparse O-max column order from a global rank of `V` (IMDP/product) — **rejected**

**Hypothesis (§ 7 item 7).** The sparse O-max `state_action_bellman` copies `(V[j], gap)` tuples into
`workspace.values_gaps` for every column and sorts them by value. Phase 0 put 25–26% of the samples (self time) in
`setindex!` building those tuples (§ 5, § 11.6). Re-profiled on `6fde092` with `benchmark/profile.jl` (1 thread,
`bellman`, local copies in `benchmark/results/logs/1b.2-profiles/`), `_setindex!` (`array.jl:1025`) still has 28.9% of
the samples for `imdp-sparse-n10000-nnz100-a4` (3129 of 10844) and 28.1% for `imdp-sparse-n100000-nnz100-a1` (3063 of
10905). *Change:* rank `V` once per call (one `sortperm!`, as the dense path does) and sort the support positions by
that rank instead of copying values. *Prediction:* 1.2–1.5× for k = 100. *Risk:* the per-call `sortperm!` is
O(n log n) and may regress the k = 10 cases.

**Change (diff against `6fde092`; measured as the unreferenced commit object `2b145ce`, then reverted).**
`git diff 6fde092 2b145ce`: `src/bellman.jl`, `src/workspace.jl`, `test/base/perf_equivalence.jl`, 163 insertions and
56 deletions.

* `bellman_precomputation!` for the sparse workspaces (single-threaded and threaded) ran
  `sortperm!(permutation, V; rev = upper_bound, scratch = …)` and filled `rank[perm[r]] = r`. Before, it did nothing.
* The sparse `state_action_bellman` wrote the keys `(UInt64(rank[j]) << 32) | i` for the support positions `i`, sorted
  the first `n` keys with the positional `sort!(keys, 1, n, Base.Sort.DEFAULT_STABLE, Base.Order.Forward, scratch)`,
  and called the dense `gap_value(V[support], nonzeros(gap), budget, positions)` with the positions in key order. The
  tuple `gap_value(Vp, budget)` stayed for the factored path, and `omax_ordering` was removed.
* Ties: `sortperm!` is stable, so equal values are ordered by increasing index. The support rows of a CSC column
  increase, so the rank order inside a column is the order of the former stable tuple sort (by value, ties in support
  order, `-0.0` before `0.0` under `isless` in both). The keys are distinct, so the order does not depend on the stability
  of the key sort.
* `SparseIntervalOMaxWorkspace` gained `rank`, `permutation` and `perm_scratch` (`Int32`, length `num_target`, shared
  by the thread workspaces of `ThreadedSparseIntervalOMaxWorkspace`, which also shared one `budget`), and per-thread
  `keys` and `scratch` (`UInt64`, length `maxsupportsize`) in place of the two tuple buffers.
* Test: the 1b.1 item "sparse O-max sort ordering (1b.1)", which calls `omax_ordering`, was replaced by
  "perf_equivalence: sparse O-max global rank (1b.2)". It covers both orderings, ties including `-0.0`/`0.0`, the
  single-threaded and threaded workspaces (shared rank), each column `==` a tuple-sort reference, and `bellman!` on the
  sparse equivalence cases.
* Not changed: `ext/`, `lean/`, the dense and factored paths, and every exported or tier-2 name.

**Equivalence and checks on the candidate.** Single `bellman!` calls in all four `upper_bound`/`maximize` modes on 21
registry cases (every `imdp-*`, `product-imdp-*` case and the real model; default workspace with `NoStrategyCache` and
with a `TimeVaryingStrategyCache`), at 1 thread and at 4 threads (threaded default workspaces): 84 of 84 value vectors
`==` and 84 of 84 strategy arrays `==` against `bcbf0df` and against `6fde092`, at both thread counts. The
`perf_equivalence` test items passed at 1 and 4 threads (227 and 281 tests). Steady-state `bellman!` allocated 0 bytes on
both refs for the 13 sparse IMDP, sparse product and real-model cases × 2 `upper_bound` values. `JET.report_opt(…;
target_modules = (IntervalMDP,))` gave 0 reports on both refs for these 26 calls, and the unfiltered report counts were
the same on both refs. `julia_format.py check --base 6fde092`: PASS. The benchmark correctness check passed for every
entry of every kept round file below.

**Method.** `benchmark/ab.jl --a 6fde092 --b 2b145ce --rounds 3` (A B A B A B, separate processes, the invoking
checkout's harness on both sides), through a driver that checked the environment before each `ab.jl` invocation and
moved a round *pair* with a `NOT settled` clock reference to `benchmark/results/logs/1b.2-retries/<label>/` (at most 3
discarded attempts per pair) before letting `ab.jl` resume. Attempts per kept round pair (r1/r2/r3): `t1-regr` 3/3/4,
`t1-target` 2/1/1, `t16` 1/1/1. Labels: `1b.2-t1-target` (target cases, 1 thread), `1b.2-t1-regr` (k = 10 sparse
IMDP and sparse product cases and the real model, 1 thread), `1b.2-t16` (target and k = 10 cases, 16 threads). The
`size-imdp-sparse-*` cases are not in the `full` suite, so the `t1-regr` filter matched none of them.

**Environment.** 2026-10-27 23:43 – 2026-10-28 03:01 UTC. Intel Core Ultra 7 255H, Julia 1.13.1,
`platform_profile` = performance, EPP and governor `performance`, `intel_pstate/no_turbo` = 0, AC online,
`/sys/fs/cgroup/cpuset.cpus.isolated` empty and no other Julia process at every pre-invocation check. A 20-second monitor
logged 594 samples over the session, all with the performance profile, empty isolation, EPP `performance` and AC online.
One sample (01:11:43, during the precompilation that precedes the first `t1-target` round) showed a `cuda_inspect_dr`
process. Compact pinning (ThreadPinning.jl): 1 thread → CPU 0 (P core); 16 threads → CPUs 0–15 (6 P, 8 E, 2 LP-E),
`JULIA_EXCLUSIVE` unset. The 1-minute `loadavg_at_start` is 1.00–1.92 in the 12 kept 1-thread files and 1.40–8.09 in the
6 kept 16-thread files (the decaying average of the preceding 16-thread rounds).

**Clock.** The run-start reference (`lib/clock.jl`, median of 9 probes) is 196.5 µs in every kept round file. It is
settled (probe range ≤ 2%) in all 6 rounds of `t1-target` and of `t16`, and in r1 and r2 of `t1-regr`. r3 of `t1-regr`
stayed `NOT settled` after 3 discarded attempts (r3-A range 24.4%, r3-B 7.0%). Two of the 330 records in the 18 kept
round files have `clock_state` = deviating (pre-trial `clock_probe_ratio` 1.32 and 1.13): `t1-target` r1-B
`imdp-sparse-n100000-nnz100-a4`/`solve_rvi` and r2-B `imdp-sparse-n100000-nnz100-a1`/`solve_rvi`. `compare.jl`
therefore gives both entries CLOCK (not evidence). The informational post-trial `clock_after_deviation` is not used.

**Results.** Columns as in § 12.1: pooled medians over the three rounds (`compare.jl`), B/A = candidate / baseline,
per-round B/A, Mann–Whitney p, `compare.jl` verdict, A/B spread = (max − min) / min of the three round medians,
steady-state bytes per call. Summaries: `benchmark/results/logs/ab/<label>/<label>-summary.md` (local).

*CPU, 1 thread, target cases* (`benchmark/results/1b.2-t1-target-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_stationary` | 4.382 s | 3.538 s | 0.807 | 0.814, 0.797, 0.837 | 3.4e-06 | speedup | 2.2% | 3.9% | 843880→962640 |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_timevarying` | 623.91 ms | 505.38 ms | 0.810 | 0.817, 0.804, 0.829 | 2.6e-08 | speedup | 1.9% | 2.6% | 1245368→1364128 |
| `imdp-sparse-n10000-nnz100-a1` | `bellman` | 17.02 ms | 13.87 ms | 0.815 | 0.813, 0.810, 0.820 | 0 | speedup | 1.3% | 1.5% | 0→0 |
| `imdp-sparse-n10000-nnz100-a1` | `solve_rvi` | 1.419 s | 1.118 s | 0.788 | 0.823, 0.787, 0.789 | 3.4e-06 | speedup | 5.4% | 1.1% | 323776→442536 |
| `imdp-sparse-n10000-nnz100-a4` | `bellman` | 69.53 ms | 56.27 ms | 0.809 | 0.809, 0.780, 0.774 | 6.8e-95 | speedup | 6.1% | 2.3% | 0→0 |
| `imdp-sparse-n10000-nnz100-a4` | `solve_rvi` | 4.440 s | 3.588 s | 0.808 | 0.792, 0.813, 0.830 | 3.4e-06 | speedup | 3.9% | 1.2% | 803808→922568 |
| `imdp-sparse-n100000-nnz100-a1` | `bellman` | 177.52 ms | 147.55 ms | 0.831 | 0.815, 0.863, 0.841 | 6.6e-41 | speedup | 2.7% | 3.1% | 0→0 |
| `imdp-sparse-n100000-nnz100-a1` | `solve_rvi` | 14.480 s | 12.157 s | 0.840 | 0.840, 0.839, 0.838 | 3.4e-06 | CLOCK (not evidence) | 1.6% | 1.5% | 3203776→4402536 |
| `imdp-sparse-n100000-nnz100-a4` | `bellman` | 715.58 ms | 587.66 ms | 0.821 | 0.826, 0.816, 0.816 | 7.1e-41 | speedup | 1.8% | 1.3% | 0→0 |
| `imdp-sparse-n100000-nnz100-a4` | `solve_rvi` | 45.378 s | 37.679 s | 0.830 | 0.829, 0.824, 0.832 | 0.00041 | CLOCK (not evidence) | 0.5% | 0.9% | 8003808→9202568 |

*CPU, 1 thread, regression cases* (`benchmark/results/1b.2-t1-regr-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `imdp-sparse-n10000-nnz10-a1` | `bellman` | 1.17 ms | 1.15 ms | 0.987 | 0.994, 0.982, 0.983 | 0 | no change | 0.6% | 0.8% | 0→0 |
| `imdp-sparse-n10000-nnz10-a1` | `solve_rvi` | 114.67 ms | 110.77 ms | 0.966 | 0.943, 0.987, 0.931 | 1.8e-18 | no change | 5.5% | 1.5% | 320896→440968 |
| `imdp-sparse-n10000-nnz10-a4` | `bellman` | 4.81 ms | 4.06 ms | 0.845 | 0.848, 0.847, 0.826 | 0 | speedup | 2.2% | 1.6% | 0→0 |
| `imdp-sparse-n10000-nnz10-a4` | `solve_rvi` | 224.87 ms | 185.29 ms | 0.824 | 0.810, 0.856, 0.822 | 1e-20 | speedup | 6.4% | 1.1% | 800928→921000 |
| `imdp-sparse-n100000-nnz10-a1` | `bellman` | 12.25 ms | 12.98 ms | 1.060 | 1.068, 1.054, 1.053 | 2.4e-243 | regression | 0.5% | 0.9% | 0→0 |
| `imdp-sparse-n100000-nnz10-a1` | `solve_rvi` | 1.205 s | 1.234 s | 1.024 | 1.036, 1.023, 1.010 | 0.0012 | no change | 1.3% | 1.9% | 3200896→4400968 |
| `imdp-sparse-n100000-nnz10-a4` | `bellman` | 50.19 ms | 44.73 ms | 0.891 | 0.912, 0.891, 0.851 | 2.5e-118 | speedup | 5.2% | 1.9% | 0→0 |
| `imdp-sparse-n100000-nnz10-a4` | `solve_rvi` | 2.305 s | 2.004 s | 0.869 | 0.884, 0.871, 0.849 | 3.4e-06 | speedup | 3.1% | 0.9% | 8000928→9201000 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `bellman` | 455.12 µs | 443.64 µs | 0.975 | 0.974, 0.983, 0.954 | 0 | no change | 0.1% | 3.1% | 0→0 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `solve_dfa` | 68.88 ms | 66.43 ms | 0.964 | 0.975, 0.984, 0.921 | 2.2e-22 | no change | 6.7% | 0.6% | 89048→101248 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `bellman` | 1.90 ms | 1.58 ms | 0.832 | 0.828, 0.840, 0.827 | 0 | speedup | 1.8% | 1.7% | 0→0 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `solve_dfa` | 94.11 ms | 78.58 ms | 0.835 | 0.812, 0.834, 0.844 | 2.8e-45 | speedup | 5.5% | 1.6% | 137080→149280 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `bellman` | 4.94 ms | 4.93 ms | 0.998 | 0.997, 1.010, 0.998 | 0.12 | no change | 2.0% | 1.6% | 0→0 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `solve_dfa` | 713.61 ms | 703.90 ms | 0.986 | 1.034, 0.963, 0.980 | 0.19 | no change | 5.1% | 2.6% | 881048→1001152 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `bellman` | 19.63 ms | 16.61 ms | 0.846 | 0.844, 0.856, 0.850 | 0 | speedup | 3.0% | 2.3% | 0→0 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `solve_dfa` | 930.23 ms | 805.43 ms | 0.866 | 0.881, 0.828, 0.865 | 3.4e-06 | speedup | 4.7% | 1.7% | 1361080→1481184 |
| `real-multiObj_robotIMDP` | `bellman` | 14.21 µs | 17.62 µs | 1.240 | 1.197, 1.204, 1.376 | 0 | regression | 4.7% | 20.2% | 0→0 |
| `real-multiObj_robotIMDP` | `solve_cs_stationary` | 1.12 ms | 1.40 ms | 1.248 | 1.250, 1.246, 1.246 | 0 | regression | 0.6% | 0.2% | 18512→21248 |
| `real-multiObj_robotIMDP` | `solve_rvi` | 1.22 ms | 1.50 ms | 1.226 | 1.226, 1.226, 1.226 | 0 | regression | 0.3% | 0.3% | 17584→20320 |

*CPU, 16 threads, target and k = 10 cases* (`benchmark/results/1b.2-t16-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_stationary` | 1.186 s | 1.012 s | 0.853 | 0.855, 0.856, 0.853 | 3.4e-06 | speedup | 0.8% | 0.6% | 11060392→1554640 |
| `cs-imdp-sparse-n10000-nnz100-a4` | `solve_cs_timevarying` | 191.87 ms | 149.29 ms | 0.778 | 0.770, 0.789, 0.780 | 7.8e-25 | speedup | 1.6% | 1.0% | 10983992→1478240 |
| `imdp-sparse-n10000-nnz10-a1` | `bellman` | 425.04 µs | 966.15 µs | 2.273 | 2.150, 2.336, 2.315 | 0 | regression | 2.6% | 11.5% | 8128→8128 |
| `imdp-sparse-n10000-nnz10-a1` | `solve_rvi` | 71.53 ms | 108.76 ms | 1.520 | 1.544, 1.524, 1.402 | 9.4e-40 | regression | 4.8% | 10.9% | 3504160→1219400 |
| `imdp-sparse-n10000-nnz10-a4` | `bellman` | 1.60 ms | 2.05 ms | 1.287 | 1.308, 1.226, 1.321 | 0 | regression | 2.0% | 5.6% | 8128→8128 |
| `imdp-sparse-n10000-nnz10-a4` | `solve_rvi` | 79.29 ms | 95.64 ms | 1.206 | 1.198, 1.216, 1.200 | 1.4e-42 | regression | 0.7% | 1.4% | 10778272→1293512 |
| `imdp-sparse-n10000-nnz100-a1` | `bellman` | 4.66 ms | 4.44 ms | 0.952 | 0.946, 0.939, 0.997 | 1.3e-30 | no change | 7.2% | 1.7% | 8128→8128 |
| `imdp-sparse-n10000-nnz100-a1` | `solve_rvi` | 402.12 ms | 369.09 ms | 0.918 | 0.916, 0.914, 0.935 | 1.2e-11 | speedup | 1.4% | 1.6% | 3468960→1163208 |
| `imdp-sparse-n10000-nnz100-a4` | `bellman` | 18.36 ms | 15.77 ms | 0.859 | 0.858, 0.845, 0.877 | 8.8e-205 | speedup | 2.8% | 0.9% | 8128→8128 |
| `imdp-sparse-n10000-nnz100-a4` | `solve_rvi` | 1.229 s | 1.022 s | 0.831 | 0.834, 0.815, 0.826 | 3.4e-06 | speedup | 1.6% | 2.1% | 11003168→1497416 |
| `imdp-sparse-n100000-nnz10-a1` | `bellman` | 4.19 ms | 9.09 ms | 2.170 | 2.210, 2.182, 2.099 | 0 | regression | 8.2% | 4.3% | 8128→8128 |
| `imdp-sparse-n100000-nnz10-a1` | `solve_rvi` | 454.77 ms | 891.50 ms | 1.960 | 1.988, 2.106, 1.826 | 1.4e-07 | regression | 21.4% | 5.2% | 27976032→5171272 |
| `imdp-sparse-n100000-nnz10-a4` | `bellman` | 14.88 ms | 21.51 ms | 1.445 | 1.414, 1.446, 1.469 | 3.8e-313 | regression | 0.6% | 3.2% | 8128→8128 |
| `imdp-sparse-n100000-nnz10-a4` | `solve_rvi` | 727.36 ms | 950.10 ms | 1.306 | 1.283, 1.338, 1.266 | 1.6e-06 | regression | 3.8% | 2.6% | 104378272→9573512 |
| `imdp-sparse-n100000-nnz100-a1` | `bellman` | 47.02 ms | 46.01 ms | 0.979 | 0.965, 0.983, 0.982 | 3.5e-13 | no change | 3.7% | 1.8% | 8128→8128 |
| `imdp-sparse-n100000-nnz100-a1` | `solve_rvi` | 3.904 s | 3.788 s | 0.970 | 0.979, 0.965, 0.962 | 4.1e-06 | no change | 1.2% | 1.3% | 27948960→5123208 |
| `imdp-sparse-n100000-nnz100-a4` | `bellman` | 182.62 ms | 163.21 ms | 0.894 | 0.877, 0.925, 0.878 | 1e-40 | speedup | 3.5% | 3.5% | 8128→8128 |
| `imdp-sparse-n100000-nnz100-a4` | `solve_rvi` | 11.994 s | 10.542 s | 0.879 | 0.881, 0.871, 0.875 | 3.4e-06 | speedup | 0.2% | 1.4% | 104603168→9777416 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `bellman` | 335.75 µs | 439.70 µs | 1.310 | 1.284, 1.261, 1.614 | 0 | regression | 27.0% | 0.8% | 34560→34560 |
| `product-imdp-sparse-n1000-nnz10-a1-dfa4` | `solve_dfa` | 78.52 ms | 101.78 ms | 1.296 | 1.304, 1.280, 1.295 | 1.2e-42 | regression | 2.0% | 0.8% | 5757416→5524752 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `bellman` | 1.03 ms | 1.13 ms | 1.099 | 1.072, 1.117, 1.106 | 0 | regression | 1.5% | 5.7% | 34560→34560 |
| `product-imdp-sparse-n1000-nnz10-a4-dfa4` | `solve_dfa` | 53.67 ms | 56.50 ms | 1.053 | 1.063, 1.071, 1.045 | 1.3e-18 | regression | 1.8% | 1.9% | 2845288→1892624 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `bellman` | 1.86 ms | 4.56 ms | 2.448 | 2.813, 1.327, 2.558 | 0 | regression | 101.6% | 10.7% | 34560→34560 |
| `product-imdp-sparse-n10000-nnz10-a1-dfa4` | `solve_dfa` | 398.63 ms | 666.98 ms | 1.673 | 1.772, 1.546, 1.620 | 3.4e-08 | regression | 6.9% | 11.9% | 8450216→6165456 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `bellman` | 6.51 ms | 8.59 ms | 1.319 | 1.400, 1.289, 1.287 | 0 | regression | 0.1% | 8.7% | 34560→34560 |
| `product-imdp-sparse-n10000-nnz10-a4-dfa4` | `solve_dfa` | 325.29 ms | 406.91 ms | 1.251 | 1.260, 1.272, 1.229 | 2.7e-12 | regression | 0.8% | 3.3% | 12683368→3198608 |

**Allocations.** Steady-state `bellman!` bytes are unchanged on every measured entry: 0 → 0 at 1 thread, 8128 → 8128
(sparse IMDP) and 34 560 → 34 560 (sparse product) at 16 threads. Solves construct a workspace, so at 1 thread every
solve entry allocates 2736–1 200 072 bytes more on the candidate (about 12 bytes per state: three `Int32` vectors of
length `num_target`). At 16 threads every solve entry allocates less on the candidate (the thread workspaces share one
`budget` and one set of rank buffers).

**Evidence check (Phase 1 rule, § 10.1).**

* *Target cases, 1 thread:* every round settled. A-side spread ≤ 5% for 8 of 10 entries; above 5% for
  `imdp-sparse-n10000-nnz100-a1`/`solve_rvi` (5.4%) and `imdp-sparse-n10000-nnz100-a4`/`bellman` (6.1%), which are not
  evidence, and the two CLOCK entries are not evidence either. The 6 evidence entries are all speedups, B/A 0.807–0.831.
* *Regression cases, 1 thread:* r3 is not settled, so under the rule the 3-round entries are not evidence. The decisive
  regressions also hold in each settled round (r1, r2) with A-side spread ≤ 5%: `imdp-sparse-n100000-nnz10-a1`/`bellman`
  B/A 1.068 and 1.054 (A spread 0.5%), real model `bellman` 1.197 and 1.204 (4.7%), `solve_cs_stationary` 1.250 and
  1.246 (0.6%), `solve_rvi` 1.226 and 1.226 (0.3%).
* *16 threads:* every round settled. 16 of 26 entries (every k = 10 entry) are regressions; 11 of the 16 have A-side spread ≤ 5% (the
  exceptions are `imdp-sparse-n100000-nnz10-a1`/`bellman` 8.2% and `/solve_rvi` 21.4%, `product-imdp-sparse-n1000-nnz10-a1-dfa4`/`bellman`
  27.0%, `product-imdp-sparse-n10000-nnz10-a1-dfa4`/`bellman` 101.6% and `/solve_dfa` 6.9%).

**Verdict: rejected (reverted; `src/`, `ext/` and `test/` are identical to `6fde092`).** At 1 thread H7 is a speedup on
the k = 100 targets (`bellman` B/A 0.809–0.831, i.e. 1.20–1.24×, inside the predicted 1.2–1.5×; target solves
0.788–0.840) and on the k = 10 cases with 4 actions (B/A 0.824–0.891). It regresses
`imdp-sparse-n100000-nnz10-a1`/`bellman` by 6.0% and the real model by 22.6–24.8% (`bellman`, `solve_cs_stationary`,
`solve_rvi`), above the 3% regression bound. At 16 threads it regresses every k = 10 entry
(B/A 1.053–2.448), because the per-call `sortperm!` runs on one thread before the threaded state loop, while the
column work it saves is spread over 16 threads. The real model's columns are short, so its 14 µs `bellman!` cannot
absorb a ranking of all of `V` per call. No `T-` Finding is raised: the spec fixes the verdict (reject) for a k = 10 regression
above 3%. Follow-ups, each a separate experiment: choose between the tuple path and the rank path by dispatch on the
support size, chosen in `construct_workspace` from a measured sweep; or make the global ranking cheaper or threaded.

**Findings (1b.2).** No `S-`, `I-`, `T-` or `B-` Finding: values and strategies were identical, no tier-1 or tier-2
interface changed (the changed names are internal: workspace fields, `bellman_precomputation!`,
`state_action_bellman`, `omax_ordering`), and the change is reverted.

### 12.3 `1b.3` — H6: blocked budget walk in the dense O-max step (IMDP/product/control synthesis) — **accepted**

**Hypothesis (§ 7 item 6).** Phase 0 put 79–81% of the samples in `gap_value` and 42% at `min(budget, gap[i])` (§ 5,
§ 11.6). The dense walk ran at 3.30–4.89 ns per non-zero, 26–28% of the 1-thread DRAM roof (§ 6.2), so at 1 thread it is
bound by latency and compute, not memory. The cause is the loop-carried chain `budget -= min(budget, gap[i])` with a
compare and branch per index. *Change (variant (a) of the spec; variant (b), a fused prefetching pass, was not tried
and would be a separate experiment):* walk the sorted permutation in blocks and add a whole block at once while its
gaps sum to less than the remaining budget. *Prediction:* 1.3–2× at 1 thread for n ≥ 1000, less at 16 threads.

**Change (diff against `9216278`; uncommitted at hand-off; measured as the unreferenced commit object `712fd23`, tree
`b8cd4c2`).** `git diff 9216278 712fd23`: 5 files, 201 insertions, 13 deletions.

* `src/bellman.jl` adds `blocked_gap_value(V, gap, budget, perm, ::Val{B})`. For each block of `B` consecutive
  entries of `perm`, it accumulates `∑ gap[i]` and `∑ gap[i] * V[i]` under `@simd`, so the sums are reassociated and
  there is no budget dependence inside the block. If the gap sum is `< budget`, every index of the block gets
  `p = gap[i]`, exactly as in the sequential loop, so the block is added and its sum is subtracted from the budget.
  Otherwise the loop stops. The first block where the budget runs out, and the tail of fewer than `B` indices, are
  finished by the unchanged sequential `gap_value(V, gap, budget, view(perm, k:kend))`. In exact arithmetic the result is
  the same sum as `gap_value(V, gap, budget, perm)`; in Float64 it differs by reassociation only.
* The dense `state_action_bellman(::DenseIntervalOMaxWorkspace, …)` now calls
  `blocked_gap_value(…, Val(DENSE_GAP_BLOCK_SIZE))`.
* `const DENSE_GAP_BLOCK_SIZE = 4` is defined in one place, set from the sweep `results/1b.3-sweep.md`, which the
  code comment cites. The ordering it walks is stated in the comment block above `blocked_gap_value`: `perm` from
  `sortperm!(perm, V; rev = upper_bound)`, descending `V` for the upper bound and ascending for the lower bound, stable.
* The sparse, factored and CUDA paths are not changed. `ext/` does not call `gap_value`, `blocked_gap_value` or
  `state_action_bellman`; the only `gap_value` in `ext/` is a local variable name in `ext/cuda/bellman/sparse.jl`.
* Tests (`test/base/perf_equivalence.jl`):
  * "blocked dense O-max budget walk (1b.3)" checks `blocked_gap_value` against `gap_value`:
    * eltypes Float64 (≤ 1e-12), Float32 (≤ 1e-5) and `Rational{BigInt}` (`==`);
    * B ∈ {1, 2, 4, 8, 16, `DENSE_GAP_BLOCK_SIZE`}, and n smaller than, equal to and one above B, 3B and 3B + 5;
    * budgets that run out at the first index, in the first, a middle and the last block, exactly at a block end, in
      the tail, never, zero and negative;
    * identity, descending and ascending permutations.
  * "dense O-max uses the blocked walk (1b.3)" checks that the lowered dense `state_action_bellman` calls
    `blocked_gap_value`. It also runs `bellman!` on random dense IMDPs with several blocks per column, both bounds,
    with the single-threaded and the threaded dense workspace, against `dot(V, lower) + gap_value(…, sortperm(V))`
    (Float64, Float32, Rational).
* Lean, docstrings and README only; no theorem changed:
  * `lean/IntervalMDPProofs/Index/Perm.lean` (module doc) and `lean/IntervalMDPProofs/OMax.lean` (module doc, and the
    `stateActionBellman`, `greedy` and `omax_mem` docstrings) now say that Julia calls `blocked_gap_value`. They also
    say that it equals the sequential loop in exact arithmetic, and that this equality is **not proved** in Lean.
    `gapValue` remains the literal transcription of the unchanged `gap_value`.
  * `lean/README.md` has the matching mapping rows.

**Block size.** `results/1b.3-sweep.md` swept B ∈ {4, 8, 16, 32}: 3 interleaved rounds at 1 thread, one check at 16
threads, every kept process settled. The rule fixed before the sweep picked **B = 4**: geometric mean of the ratio to the
best B 1.021, against 1.085 for B = 8. B = 8–32 are 1.22–2.15× slower at n = 100, and B = 4 is within 1.6–4.3% of the
best B at n ≥ 1000.

**Equivalence and checks (final tree, B = 4).**
* *Single `bellman!` calls.* All four `upper_bound`/`maximize` modes on 21 registry cases (every `imdp-*` and
  `product-imdp-*` case and the real model), default workspace with `NoStrategyCache` and with a
  `TimeVaryingStrategyCache`, at 1 and 4 threads. Against `bcbf0df` and against `9216278`: 84 of 84 keys per comparison
  within 1.55e-15, and 0 strategy mismatches.
  * Max deviation per dense case: `imdp-dense-n100-a{1,4}` 2.22e-16; `imdp-dense-n1000-a{1,4}` 6.66e-16;
    `imdp-dense-n4000-a1` 1.55e-15; `imdp-dense-n4000-a4` 1.44e-15; `product-imdp-dense-n1000-a{1,4}-dfa4` 7.77e-16.
  * Sparse and real-model cases: 0.
* *Solves on the dense target cases* (16: `solve_rvi` and `solve_ivi` of `imdp-dense-n{100,1000,4000}-a{1,4}`,
  `solve_dfa` of both products, both control-synthesis solves). Against `bcbf0df` and `9216278`: max deviation
  2.33e-15 (tolerance 10·ε_conv = 1e-5 for converged solves, 1e-11 for the finite horizon). Iteration counts are
  identical, and the control-synthesis strategies are identical.
* *Benchmark correctness check.* It passed for every entry of every kept round file below, against the stored
  reference written from the `20fc03b` sources (§ 3). The largest B-side ‖ΔV‖∞ is 2.33e-15
  (`imdp-dense-n4000-a4`/`solve_rvi`), and the B-side iteration counts equal the reference's.
* *Tests.* `Pkg.test()` passed at 1 thread and with `--threads=auto` (17256 of 17256 each), including the two new
  items.
* *JET and formatter.* `JET.report_opt(…; target_modules = (IntervalMDP,))` gave 0 reports on both refs for the
  `bellman!` calls of the dense IMDP and product cases, `imdp-sparse-n10000-nnz10-a1` and the real model, at 1 and
  4 threads. The unfiltered report counts are the same on both refs. `julia_format.py check --base 9216278`: PASS.
* *Lean.* `lake build` with the pinned `v4.33.0-rc2` toolchain succeeded (8728 jobs). `check_julia_refs.py`: 0
  offenders out of 792 docstrings.

**Method.** `benchmark/ab.jl --a 9216278 --b 712fd23 --rounds 3` (A B A B A B, separate processes, the invoking
checkout's harness on both sides), run through the 1b.2 driver. The driver checked the environment before each `ab.jl`
invocation. It moved a round *pair* with a `NOT settled` clock reference to `benchmark/results/logs/1b.3-retries/<label>/`
(at most 6 discarded attempts per pair) and then let `ab.jl` resume. Discarded attempts per label: `t1-target` none;
`t1-regr` 4 (all r1); `t1-ivi` 2 (r1, r3); `t16` 3 (r1 twice, r3). Labels:
* `1b.3-t1-target`: the target cases, 1 thread.
* `1b.3-t1-regr`: `imdp-dense-n100-a{1,4}`, plus a sanity sample of unchanged paths (`imdp-sparse-n10000-nnz10-a1`,
  the real model), 1 thread.
* `1b.3-t1-ivi`: the IVI solves of the dense n ≥ 1000 IMDPs, 1 thread.
* `1b.3-t16`: the target cases, 16 threads.

**Environment.**
* *Session.* 2026-11-03, 19:12–21:06 UTC. Intel Core Ultra 7 255H, Julia 1.13.1.
* *Power and processes.* `platform_profile` = performance, EPP and governor `performance`, `intel_pstate/no_turbo` = 0,
  AC online. `/sys/fs/cgroup/cpuset.cpus.isolated` was empty and no other Julia process ran at every pre-invocation
  check. A 20-second monitor logged 343 samples, all with the performance profile, empty isolation, EPP `performance`
  and AC online. Besides Julia, the monitor's top processes were desktop processes: `firefox`, in 332 samples, at ≤ 17.9% of
  one CPU, and `gnome-shell`. A `cuda_inspect_dr` process appeared in 5 samples, each within 30 s after an `ab.jl`
  invocation started, during the precompilation that precedes the first round.
* *Pinning.* Compact (ThreadPinning.jl): 1 thread → CPU 0 (P core); 16 threads → CPUs 0–15 (6 P, 8 E, 2 LP-E).
  `JULIA_EXCLUSIVE` unset.
* *Load.* The 1-minute `loadavg_at_start` is 0.87–1.26 in the 18 kept 1-thread files and 2.60–7.29 in the 6 kept
  16-thread files.

**Clock.** The run-start reference (`lib/clock.jl`, median of 9 probes) is 196.5 µs in every kept round file, and it is
settled (probe range ≤ 2%) in all 24 kept round files. No record of the 264 in these files has `clock_state` =
deviating (pre-trial `clock_probe_ratio`). The informational post-trial `clock_after_deviation` is not used.

**Results.** The columns are as in § 12.1:
* A median and B median: pooled medians over the three rounds (`compare.jl`);
* B/A: candidate / baseline, pooled and per round;
* MWU p: Mann–Whitney p;
* verdict: the `compare.jl` verdict;
* A spread and B spread: (max − min) / min of the three round medians;
* bytes: steady-state bytes per call.

Summaries: `benchmark/results/logs/ab/<label>/<label>-summary.md` (local). The raw round files are local and not
committed; their names in the table captions are relative to `benchmark/results/logs/ab/<label>/`.

*CPU, 1 thread, target cases* (`1b.3-t1-target-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-dense-n1000-a4` | `solve_cs_stationary` | 657.93 ms | 358.32 ms | 0.545 | 0.543, 0.542, 0.547 | 5.1e-09 | speedup | 0.5% | 1.0% | 92792→92792 |
| `cs-imdp-dense-n1000-a4` | `solve_cs_timevarying` | 84.32 ms | 46.64 ms | 0.553 | 0.553, 0.552, 0.555 | 2e-60 | speedup | 0.3% | 0.9% | 134600→134600 |
| `imdp-dense-n1000-a1` | `bellman` | 1.56 ms | 606.79 µs | 0.388 | 0.368, 0.393, 0.389 | 0 | speedup | 1.0% | 5.8% | 0→0 |
| `imdp-dense-n1000-a1` | `solve_rvi` | 127.12 ms | 49.34 ms | 0.388 | 0.371, 0.393, 0.389 | 2.1e-45 | speedup | 1.1% | 4.9% | 40656→40656 |
| `imdp-dense-n1000-a4` | `bellman` | 8.42 ms | 4.61 ms | 0.548 | 0.549, 0.553, 0.537 | 0 | speedup | 1.0% | 2.4% | 0→0 |
| `imdp-dense-n1000-a4` | `solve_rvi` | 657.25 ms | 360.52 ms | 0.549 | 0.548, 0.548, 0.548 | 5.1e-09 | speedup | 0.4% | 0.2% | 88688→88688 |
| `imdp-dense-n4000-a1` | `bellman` | 36.66 ms | 20.99 ms | 0.572 | 0.572, 0.574, 0.571 | 1.5e-202 | speedup | 0.4% | 0.5% | 0→0 |
| `imdp-dense-n4000-a1` | `solve_rvi` | 2.931 s | 1.685 s | 0.575 | 0.575, 0.576, 0.575 | 3.4e-06 | speedup | 0.4% | 0.3% | 160592→160592 |
| `imdp-dense-n4000-a4` | `bellman` | 147.13 ms | 84.96 ms | 0.577 | 0.578, 0.578, 0.576 | 1.5e-52 | speedup | 0.1% | 0.1% | 0→0 |
| `imdp-dense-n4000-a4` | `solve_rvi` | 11.691 s | 6.676 s | 0.571 | 0.571, 0.571, 0.571 | 3.4e-06 | speedup | 0.1% | 0.1% | 352624→352624 |
| `product-imdp-dense-n1000-a1-dfa4` | `bellman` | 6.21 ms | 2.34 ms | 0.378 | 0.382, 0.379, 0.368 | 0 | speedup | 1.7% | 5.8% | 0→0 |
| `product-imdp-dense-n1000-a1-dfa4` | `solve_dfa` | 902.23 ms | 340.01 ms | 0.377 | 0.383, 0.379, 0.370 | 2.9e-08 | speedup | 1.2% | 4.7% | 96808→96808 |
| `product-imdp-dense-n1000-a4-dfa4` | `bellman` | 33.50 ms | 18.14 ms | 0.541 | 0.535, 0.549, 0.540 | 0 | speedup | 1.4% | 1.6% | 0→0 |
| `product-imdp-dense-n1000-a4-dfa4` | `solve_dfa` | 4.115 s | 2.229 s | 0.542 | 0.539, 0.544, 0.541 | 3.4e-06 | speedup | 0.7% | 0.8% | 144840→144840 |

*CPU, 1 thread, IVI solves of the dense target IMDPs* (`1b.3-t1-ivi-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `imdp-dense-n1000-a1` | `solve_ivi` | 187.89 ms | 72.89 ms | 0.388 | 0.388, 0.389, 0.383 | 2.6e-31 | speedup | 0.5% | 1.5% | 60904→60904 |
| `imdp-dense-n1000-a4` | `solve_ivi` | 613.36 ms | 327.13 ms | 0.533 | 0.536, 0.531, 0.530 | 7.9e-10 | speedup | 0.6% | 0.7% | 108936→108936 |
| `imdp-dense-n4000-a1` | `solve_ivi` | 3.957 s | 2.203 s | 0.557 | 0.558, 0.557, 0.556 | 3.4e-06 | speedup | 0.1% | 0.2% | 240808→240808 |
| `imdp-dense-n4000-a4` | `solve_ivi` | 10.264 s | 5.831 s | 0.568 | 0.569, 0.568, 0.567 | 3.4e-06 | speedup | 0.1% | 0.5% | 432840→432840 |

*CPU, 1 thread, regression cases* (`1b.3-t1-regr-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `imdp-dense-n100-a1` | `bellman` | 15.77 µs | 5.03 µs | 0.319 | 0.318, 0.319, 0.319 | 0 | speedup | 0.6% | 0.5% | 0→0 |
| `imdp-dense-n100-a1` | `solve_ivi` | 1.91 ms | 647.47 µs | 0.339 | 0.340, 0.340, 0.339 | 0 | speedup | 0.3% | 0.6% | 7168→7168 |
| `imdp-dense-n100-a1` | `solve_rvi` | 1.32 ms | 423.22 µs | 0.322 | 0.321, 0.322, 0.322 | 0 | speedup | 0.3% | 0.4% | 4832→4832 |
| `imdp-dense-n100-a4` | `bellman` | 62.41 µs | 19.22 µs | 0.308 | 0.308, 0.302, 0.340 | 0 | speedup | 0.1% | 12.8% | 0→0 |
| `imdp-dense-n100-a4` | `solve_ivi` | 4.97 ms | 1.71 ms | 0.343 | 0.343, 0.343, 0.344 | 0 | speedup | 0.1% | 0.3% | 11888→11888 |
| `imdp-dense-n100-a4` | `solve_rvi` | 4.50 ms | 1.39 ms | 0.310 | 0.309, 0.309, 0.310 | 0 | speedup | 0.2% | 0.1% | 9552→9552 |
| `imdp-sparse-n10000-nnz10-a1` | `bellman` | 1.16 ms | 1.17 ms | 1.013 | 0.990, 1.002, 1.029 | 4.9e-67 | no change | 0.8% | 3.4% | 0→0 |
| `imdp-sparse-n10000-nnz10-a1` | `solve_ivi` | 152.60 ms | 149.44 ms | 0.979 | 0.964, 0.999, 0.991 | 0.00059 | no change | 2.0% | 2.8% | 521112→521112 |
| `imdp-sparse-n10000-nnz10-a1` | `solve_rvi` | 116.38 ms | 117.25 ms | 1.007 | 1.020, 1.002, 1.024 | 0.71 | no change | 3.3% | 1.4% | 320896→320896 |
| `real-multiObj_robotIMDP` | `bellman` | 14.13 µs | 14.03 µs | 0.992 | 0.988, 1.007, 0.989 | 3.1e-15 | no change | 1.5% | 1.2% | 0→0 |
| `real-multiObj_robotIMDP` | `solve_cs_stationary` | 1.11 ms | 1.11 ms | 1.001 | 1.001, 0.997, 1.003 | 0.41 | no change | 0.4% | 0.9% | 18512→18512 |
| `real-multiObj_robotIMDP` | `solve_rvi` | 1.21 ms | 1.21 ms | 0.999 | 1.004, 0.998, 0.995 | 0.021 | no change | 1.1% | 0.1% | 17584→17584 |

*CPU, 16 threads, target cases* (`1b.3-t16-r{1,2,3}-{A,B}.json`):

| case | entry | A median | B median | B/A | per-round B/A | MWU p | compare.jl verdict | A spread | B spread | bytes A→B (r1..r3) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cs-imdp-dense-n1000-a4` | `solve_cs_stationary` | 202.50 ms | 138.27 ms | 0.683 | 0.641, 0.696, 0.690 | 1.4e-24 | speedup | 8.0% | 1.8% | 668856→668856 |
| `cs-imdp-dense-n1000-a4` | `solve_cs_timevarying` | 26.76 ms | 18.11 ms | 0.677 | 0.645, 0.687, 0.683 | 2.8e-169 | speedup | 6.9% | 0.8% | 210184→210184 |
| `imdp-dense-n1000-a1` | `bellman` | 926.21 µs | 451.87 µs | 0.488 | 0.486, 0.491, 0.486 | 0 | speedup | 1.2% | 2.1% | 7104→7104 |
| `imdp-dense-n1000-a1` | `solve_rvi` | 76.70 ms | 47.30 ms | 0.617 | 0.613, 0.626, 0.613 | 2e-65 | speedup | 1.4% | 1.3% | 617584→617584 |
| `imdp-dense-n1000-a4` | `bellman` | 2.50 ms | 1.69 ms | 0.676 | 0.688, 0.675, 0.668 | 0 | speedup | 1.6% | 1.6% | 7104→7104 |
| `imdp-dense-n1000-a4` | `solve_rvi` | 202.26 ms | 140.31 ms | 0.694 | 0.704, 0.702, 0.676 | 2.9e-25 | speedup | 3.5% | 1.9% | 644784→644784 |
| `imdp-dense-n4000-a1` | `bellman` | 11.09 ms | 6.79 ms | 0.613 | 0.617, 0.616, 0.608 | 0 | speedup | 0.6% | 2.0% | 7104→7104 |
| `imdp-dense-n4000-a1` | `solve_rvi` | 891.02 ms | 538.49 ms | 0.604 | 0.615, 0.609, 0.600 | 3.6e-07 | speedup | 0.3% | 2.5% | 730416→730416 |
| `imdp-dense-n4000-a4` | `bellman` | 40.89 ms | 25.85 ms | 0.632 | 0.621, 0.630, 0.641 | 1.6e-175 | speedup | 3.2% | 0.2% | 7104→7104 |
| `imdp-dense-n4000-a4` | `solve_rvi` | 3.186 s | 2.017 s | 0.633 | 0.615, 0.636, 0.633 | 3.4e-06 | speedup | 4.0% | 1.0% | 915824→915824 |
| `product-imdp-dense-n1000-a1-dfa4` | `bellman` | 3.89 ms | 2.13 ms | 0.547 | 0.544, 0.534, 0.565 | 0 | speedup | 3.6% | 2.1% | 30464→30464 |
| `product-imdp-dense-n1000-a1-dfa4` | `solve_dfa` | 524.04 ms | 307.43 ms | 0.587 | 0.594, 0.578, 0.585 | 8.3e-11 | speedup | 1.3% | 3.0% | 4485112→4485112 |
| `product-imdp-dense-n1000-a4-dfa4` | `bellman` | 10.09 ms | 6.92 ms | 0.686 | 0.706, 0.684, 0.671 | 0 | speedup | 0.8% | 4.3% | 30464→30464 |
| `product-imdp-dense-n1000-a4-dfa4` | `solve_dfa` | 1.245 s | 860.74 ms | 0.691 | 0.697, 0.698, 0.686 | 3.4e-06 | speedup | 1.1% | 1.6% | 3985272→3985272 |

**Allocations.** Steady-state `bellman!` bytes are unchanged on every measured entry:
* 1 thread: 0 → 0.
* 16 threads: 7104 → 7104 (dense IMDP) and 30 464 → 30 464 (dense product).
* Solve entries: allocate the same on both sides.

A 4-thread `@allocated` check once showed 1824 vs 1936 bytes for `imdp-dense-n4000-a4`. That was a warm-up artefact of
the minimum-of-5 measurement taken after 2 warm-up calls: it appeared on the B side on 2026-10-28 and on the A side on
2026-11-03. Over 200 calls after 5 warm-ups, the minimum and median are 1824 bytes per call on both refs for every dense
IMDP case, and 7808 bytes for every dense product case. Occasional 1936–2016-byte calls appear on both refs (scheduler
noise), so H6 changes nothing.

**Evidence check (Phase 1 rule, § 10.1).**
* *1 thread (target, IVI, regression).* Every round settled and every A-side spread ≤ 5%. Every dense entry is a
  speedup, with B/A ≤ 0.95 in each round.
* *16 threads.* Every round settled. The A-side spread is above 5% for `cs-imdp-dense-n1000-a4`/`solve_cs_stationary`
  (8.0%) and `/solve_cs_timevarying` (6.9%), so those two entries are not evidence; their per-round B/A are 0.641–0.696.
  The other 12 entries have A-side spread ≤ 5% and are speedups.

**Verdict: accepted.** At 1 thread H6 is a speedup on every target entry: B/A 0.377–0.577, i.e. 1.73–2.65×. The
prediction was 1.3–2× for n ≥ 1000. `imdp-dense-n1000-a1` and `product-imdp-dense-n1000-a1-dfa4` (B/A
0.377–0.388) exceed it. The IVI solves are at B/A
0.388–0.568, and the n = 100 cases, where small-n blocking overhead was the risk, at B/A 0.308–0.343. At 16 threads
the target entries are at B/A 0.488–0.694, a smaller gain, as predicted. No measured entry regresses: the sparse and
real-model sanity entries are "no change" (B/A 0.979–1.013). No `T-` Finding.

**Proof scope and limitations.** No VI/Bellman semantics changed, so no new theorem is needed. The Lean
results (`omax_eq_sSup`, `omax_eq_sInf`, …) are about the sequential loop transcribed as `gapValue`. That
`blocked_gap_value` equals that loop in exact arithmetic is argued in the code comment and checked by the tests (exactly
for `Rational{BigInt}`), but it is not proved in Lean. The Lean docstrings and README now say so. Floating-point
reassociation (the `@simd` block sums) changes results by at most 2.33e-15 on the measured cases.

**Findings (1b.3).** None (`S-`, `I-`, `T-`, `B-`). Values are within the tolerances, iteration counts and strategies
are identical, and the changed names (`state_action_bellman`, the new `blocked_gap_value` and
`DENSE_GAP_BLOCK_SIZE`) are internal (tier 3). No tier-1 or tier-2 interface changed. *Observation:* the line numbers
cited for the sparse `gap_value(Vp, budget)` in `OMax.lean` ("lines 536–571", "555–571") were already stale on `9216278`
(the function was at line 593) and are not changed here.

## 13. Phase 1 summary (`1c` close)

Sub-phase `1c` closes Phase 1 (single-threaded CPU). It makes no optimisation and no `src/`/`ext/` change. It measures
the phase head `004c270` against the merge base `bcbf0df` (`git merge-base origin/main HEAD`) over the full CPU matrix
(40 cases, 131 entries) at 1 and 16 threads. All raw files are local (gitignored).

Four measurement sessions contribute, and numbers from different sessions are never pooled; every number below names
its session:

* **S1** — Dev cycle 1, 2026-11-04 23:56 UTC to 2026-11-05 08:40 UTC, before the host upgrade to Fedora 45 (kernel
  7.3.6). Labels `1c-t1-full`, `1c-t16-full`, `1c-t1-recheck`, `1c-t16-recheck`.
* **S2** — QE cycle 1, 2026-12-03 20:07 UTC to 2026-12-04 05:13 UTC, after the upgrade. Labels `qe1c-t1-full`,
  `qe1c-t16-full`, `qe1c-t1-recheck`, `qe1c-t16-recheck`.
* **S3** — Dev cycle 2, 2026-12-04 07:57–11:01 UTC (settled A/B chain), after the upgrade, same boot as S2. Labels
  `1c2-t1-omax-AB`, `1c2-t1-omax-AQ`, `1c2-t1-omax-AC`, `1c2-t16-ws` (§ 13.2, T-1 in § 13.5).
* **S4** — QE cycle 2, 2026-12-04 21:58–22:50 UTC, after the upgrade: QE's independent A/B of the factored O-max cases
  with freshly built package images, 1 thread, 3 interleaved rounds, every round settled at the first attempt (0
  retries). Label `qe1c3-t1-omax` (§ 13.2, T-1 in § 13.5).

### 13.1 Experiments of the phase

| Sub-phase | Hypothesis | Change | Verdict | Sub-phase evidence (B/A, 1 thread; § 12) | Phase-level B/A (`1c`, 1 thread / 16 threads; session) |
|---|---|---|---|---|---|
| `1b.1` | H1 — type-stable ordering in the sparse O-max sort | `283e66c` | **accepted** | k = 10 targets 0.385–0.431, real model `bellman` 0.091, `solve_rvi` 0.094 (§ 12.1) | S1: sparse k = 10 IMDP and sparse product targets 0.356–0.457 / 0.378–0.640; real model 0.094–0.103 / 0.491–0.528. S2: targets 0.397–0.471 / 0.333–0.636; real model 0.100–0.109 / 0.481–0.504 |
| `1b.2` | H7 — sparse O-max column order from a global rank of `V` | none (reverted) | **rejected** | k = 100 `bellman` 0.809–0.831, but real model +22.6–24.8% and every 16-thread k = 10 entry 1.053–2.448 (§ 12.2) | not in the phase head |
| `1b.3` | H6 — blocked budget walk in the dense O-max step, `DENSE_GAP_BLOCK_SIZE = 4` (sweep: `benchmark/results/1b.3-sweep.md`) | `332aa2e` | **accepted** | targets 0.377–0.577, n = 100 0.308–0.343 (§ 12.3) | S1: dense targets (IMDP n ∈ {1000, 4000}, product, control synthesis) 0.386–0.584 / 0.497–0.696; n = 100 (`bellman`, `solve_rvi`, `solve_ivi`) 0.307–0.344 / 0.898–0.996. S2: dense targets 0.385–0.582 / 0.486–0.690; n = 100 (`bellman`, `solve_rvi`, `solve_ivi`) 0.314–0.349 / 0.887–0.992 |

The two accepted changes touch disjoint code paths (H1: sparse `state_action_bellman` and the `omax_state_loop!`
barrier; H6: dense `state_action_bellman`), so the phase-level ratio on each change's target cases is that change's
effect. Every target entry with A-side spread ≤ 5% and no CLOCK verdict is a speedup at both thread counts, in both
sessions. S1: 1 thread H1 15 of 15 synthetic plus 3 of 3 real-model entries, H6 13 of 13; 16 threads H1 16 of 16 plus
3 of 3, H6 14 of 14. The S1 excluded target entries are `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`bellman` at 1
thread (A-side spread 5.5%, B/A 0.440) and `imdp-dense-n4000-a4`/`solve_rvi` at 1 thread (CLOCK, B/A 0.567). S2: 1
thread H1 16 of 16 plus 3 of 3, H6 14 of 14; 16 threads H1 13 of 13 plus 3 of 3, H6 14 of 14. The S2 excluded target
entries are `imdp-sparse-n100000-nnz10-a1`/`bellman` and `/solve_rvi` and `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`solve_dfa` at
16 threads (A-side spreads 5.9%, 6.4%, 6.2%; B/A 0.473, 0.459, 0.434). The phase numbers support both "accepted"
verdicts.

The phase does **not** meet the no-regression criterion as measured in S2: every factored O-max `bellman`/`solve_rvi`
entry regresses at 1 thread there (B/A up to 1.190; § 13.2). S3 shows that this follows one precompiled package image of
the head, not the phase's source: with freshly built package images the same entries are "no change", in S3 and in
QE's independent A/B (S4). This is raised as **T-1 (1c)** (§ 13.5), which the operator accepted on 2026-12-04; the
factored path is deferred to `4b.3`.

### 13.2 Net effect per case family

**Session S1.** Source: `benchmark/results/logs/ab/1c-t1-full/` and `1c-t16-full/` (3 interleaved rounds each; `compare.jl` summary
`<label>-summary.{md,json}`, spreads `<label>-spread-{A,B}.{md,json}`), aggregated by
`benchmark/results/logs/ab/1c-summary/1c-agg.{md,json}` (local). B/A = pooled median ratio, head / merge base.
Cells: B/A range over the family's `bellman`/`solve_*` entries [verdicts]. The `workspace` entries (workspace
construction, code the phase did not change) are listed separately.

| family | entries | 1 thread | 16 threads |
|---|---:|---|---|
| dense IMDP (n = 100, 1000, 4000) | 18 | 0.307–0.584 [17 speedup, 1 CLOCK] | 0.497–0.996 [15 speedup, 3 no change: `imdp-dense-n100-a1`] |
| sparse IMDP (k = 10 and k = 100) | 24 | 0.356–0.884 [20 speedup, 4 CLOCK] | 0.378–0.873 [24 speedup] |
| product, dense | 4 | 0.386–0.547 [4 speedup] | 0.521–0.696 [4 speedup] |
| product, sparse | 8 | 0.411–0.457 [8 speedup] | 0.411–0.640 [8 speedup] |
| control synthesis (dense and sparse) | 4 | 0.545–0.900 [4 speedup] | 0.688–0.871 [4 speedup] |
| real model (`real-multiObj_robotIMDP`) | 3 | 0.094–0.103 [3 speedup] | 0.491–0.528 [3 speedup] |
| factored IMDP (O-max, McCormick, vertex; unchanged code) | 32 | 0.930–1.033 [8 speedup, 22 no change, 1 regression, 1 CLOCK] | 0.956–1.033 [32 no change] |
| `workspace` (all families; unchanged code) | 38 | 0.753–1.079 [5 speedup, 28 no change, 5 regression] | 0.875–1.206 [2 speedup, 33 no change, 3 regression] |

**Session S2** (QE; `qe1c-t1-full/`, `qe1c-t16-full/`, 3 rounds each, same layout; aggregated with
`benchmark/results/logs/qe1c-state/qe1c-agg.py`). Same cells; all entries, with the CLOCK and A-side-spread exclusions
in the text below:

| family | entries | 1 thread | 16 threads |
|---|---:|---|---|
| dense IMDP (n = 100, 1000, 4000) | 18 | 0.314–0.582 [18 speedup] | 0.486–0.992 [15 speedup, 3 no change: `imdp-dense-n100-a1`] |
| sparse IMDP (k = 10 and k = 100) | 24 | 0.397–0.883 [24 speedup] | 0.356–0.867 [23 speedup, 1 CLOCK] |
| product, dense | 4 | 0.394–0.548 [4 speedup] | 0.516–0.690 [4 speedup] |
| product, sparse | 8 | 0.425–0.471 [8 speedup] | 0.333–0.636 [8 speedup] |
| control synthesis (dense and sparse) | 4 | 0.545–0.893 [4 speedup] | 0.676–0.877 [4 speedup] |
| real model (`real-multiObj_robotIMDP`) | 3 | 0.100–0.109 [3 speedup] | 0.481–0.504 [3 speedup] |
| factored IMDP (O-max, McCormick, vertex; unchanged code) | 32 | 0.977–1.061 [16 no change, 16 regression: factored O-max, T-1] | 0.865–1.003 [25 no change, 7 speedup] |
| `workspace` (all families; unchanged code) | 38 | 0.857–1.071 [36 no change, 2 regression] | 0.794–1.097 [33 no change, 3 speedup, 2 regression] |

The S1 CLOCK verdicts (6 at 1 thread, all speedups in changed code: `imdp-dense-n4000-a4`/`solve_rvi`,
`imdp-sparse-n100000-nnz10-a4`/`solve_ivi`, `imdp-sparse-n100000-nnz100-a1`/`solve_ivi`,
`imdp-sparse-n100000-nnz100-a4`/`bellman` and `/solve_rvi`, and the factored `fimdp-sparse-v3-d20-k5-a1-omax`/`solve_rvi`
at 0.930) are not evidence either way.

**Regression check (criterion: no case > 3% slower).**

*Session S1.* The full-matrix run gives 6 regression verdicts at 1 thread and 3 at
16 threads. Every one is in code the phase did not change: workspace construction (`construct_workspace`,
`src/workspace.jl`, unchanged) and the factored vertex-enumeration solve (`fimdp-sparse-v2-d10-k4-a4-vertex`/`solve_rvi`,
B/A 1.033). A focused 5-round re-check of the 6 affected cases (all entries; `1c-t1-recheck`, `1c-t16-recheck`, every
round settled) gives:

* *1 thread:* all 6 entries are "no change". `fimdp-sparse-v2-d10-k4-a4-vertex`/`solve_rvi` 0.997, and the five
  `workspace` entries 0.985–1.021. Two of these five have an A-side spread above 5% and are not evidence:
  `fimdp-dense-v2-d10-a4-omax`/`workspace` (1.008, A spread 6.6%) and `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`workspace`
  (0.985, A spread 5.1%). The other three are 1.000–1.021 with A spreads 1.7–3.8%. No entry of the 6 cases has a
  regression verdict in the 1-thread re-check.
* *16 threads:* 2 regression verdicts remain, both `workspace` entries with an A-side spread far above 5%:
  `fimdp-dense-v2-d10-a4-omax`/`workspace` B/A 1.035 (per round 0.804–1.933, A spread 48.5%) and
  `fimdp-sparse-v2-d10-k4-a4-vertex`/`workspace` 1.037 (0.705–1.473, A spread 47.9%). In the full-matrix run the three
  16-thread `workspace` regressions also had A-side spreads above 5% (8.1%, 6.3%, 14.6%). Under the evidence rule these are
  not evidence (UNAVAILABLE, 1c Finding F-1); they are 1.1–42 µs constructions of unchanged code (medians on both refs, full matrix and re-check).

S1 therefore has 5 regressions with evidence (A-side spread ≤ 5%, every round settled, no CLOCK), all at 1 thread in
the full matrix and all in unchanged code: `fimdp-sparse-v2-d10-k4-a4-vertex`/`solve_rvi` 1.033 (A spread 3.1%) and
four `workspace` entries, `fimdp-dense-v2-d10-a4-omax` 1.054 (4.3%), `fimdp-sparse-v2-d50-k10-a4-omax` 1.041 (2.7%),
`imdp-sparse-n10000-nnz10-a4` 1.046 (1.0%) and `product-imdp-sparse-n10000-nnz10-a4-dfa4` 1.062 (1.6%). The sixth
1-thread regression verdict, `fimdp-sparse-v2-d10-k4-a4-vertex`/`workspace` 1.079, has A spread 6.1% and is not
evidence. S1's re-check refutes three of the five with evidence: `fimdp-sparse-v2-d10-k4-a4-vertex`/`solve_rvi` 0.997
(A spread 4.8%), `fimdp-sparse-v2-d50-k10-a4-omax`/`workspace` 1.007 (3.8%) and `imdp-sparse-n10000-nnz10-a4`/`workspace`
1.021 (1.7%). S1 does not refute the other two, `fimdp-dense-v2-d10-a4-omax`/`workspace` and
`product-imdp-sparse-n10000-nnz10-a4-dfa4`/`workspace`: their re-check values (1.008 with A spread 6.6%; 0.985 with A
spread 5.1%) are not evidence. In S2 (not pooled), `fimdp-dense-v2-d10-a4-omax`/`workspace` is 1.024 in the full matrix
(A spread 4.1%, no change), and `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`workspace` is 1.008 in the re-check (A
spread 4.6%, no change; 1.048 in the S2 full matrix). Both entries measure workspace construction (`construct_workspace`),
code the phase did not change. At 16 threads S1 has no regression with evidence. The 20 factored O-max `bellman`/`solve_rvi`
entries at 1 thread are 0.930–0.999 in unchanged code in S1, with 8 "speedups" of 5.0–6.1% (B/A 0.939–0.950, e.g.
`fimdp-dense-v3-d10-a1-omax`/`bellman` 0.946), 11 no change and 1 CLOCK (0.930): the opposite sign of S2.

*Session S2 (QE).* 1 thread, full matrix: 18 regression verdicts, all in code the phase did not change. 16 are factored
O-max `bellman`/`solve_rvi` entries (B/A 1.032–1.061, A spread 0.1–3.0%). The other 2 are `workspace` entries,
`product-imdp-sparse-n1000-nnz10-a1-dfa4` 1.071 and `product-imdp-sparse-n10000-nnz10-a4-dfa4` 1.048. In QE's 5-round
re-check (`qe1c-t1-recheck`, filter `^(fimdp-.*-omax|product-imdp-sparse-n1000-nnz10-a1-dfa4|product-imdp-sparse-n10000-nnz10-a4-dfa4)$`,
every round settled), those two `workspace` entries are "no change" (1.011, 1.008). All 20 factored O-max
`bellman`/`solve_rvi` entries regress, B/A 1.050–1.190 (per round 1.021–1.249, 97 of 100 round ratios above 1.03; 18 of
20 with A spread ≤ 5%; e.g.
`fimdp-dense-v2-d10-a4-omax`/`bellman` 1.190). Two factored O-max `workspace` entries also regress there:
`fimdp-sparse-v2-d50-k10-a1-omax` 1.038 (A spread 1.6%) and `fimdp-sparse-v3-d20-k5-a1-omax` 1.114 (A spread 66.1%,
not evidence). At 16 threads the factored entries show no regression (0.865–1.003). The two 16-thread regression
verdicts are both `workspace` entries. `fimdp-sparse-v3-d10-k3-a1-vertex` is at 1.044 with A spread 9.2%, so it is not
evidence. `imdp-sparse-n100000-nnz10-a4` is at 1.097 with A spread 1.6%. QE's 16-thread re-check of that entry gave
0.901 with A spread 32.7%.

*Session S3 (Dev cycle 2; factored O-max and the open 16-thread entry).* All rounds are settled, and all entries are
valid (correctness `pass`):

| label | A | B | rounds | factored O-max `bellman`/`solve_rvi` (20 entries) | factored O-max `workspace` (10) |
|---|---|---|---:|---|---|
| `1c2-t1-omax-AB` | `bcbf0df` | `004c270`, freshly built package image | 3 | 0.995–1.014 [20 no change] | 0.973–1.010 over the 8 with A spread ≤ 5% [no change] |
| `1c2-t1-omax-AQ` | `bcbf0df` | `004c270`, QE's package image (§ 13.5 T-1) | 3 | 1.060–1.217 [20 regression; per round 1.023–1.225, 59 of 60 round ratios above 1.03] | 1 regression with evidence: `fimdp-dense-v2-d10-a4-omax` 1.055 (A spread 0.3%) |
| `1c2-t1-omax-AC` | `bcbf0df` | `283e66c` (1b.1 only) | 3 | 0.981–0.999 [20 no change] | 0.998–1.016 over the 5 with A spread ≤ 5% [no change] |
| `1c2-t16-ws` | `bcbf0df` | `004c270`, fresh | 6 | — | — |

For `1c2-t16-ws`, `imdp-sparse-n100000-nnz10-a4`/`workspace` at 16 threads gives B/A 1.051, per round 0.966–1.170, with
A spread 14.4%. It is not evidence (F-1). This 54 ms construction of unchanged code (`construct_workspace`) has now had
three 16-thread measurements: 1.097 (S2, A spread 1.6%), 0.901 (S2, A spread 32.7%) and 1.051 (S3, A spread 14.4%).
They have no common direction, and the two re-checks are noise-dominated.

*Session S4 (QE cycle 2; factored O-max, fresh package images).* `qe1c3-t1-omax`: A `bcbf0df`, B `004c270`, each with a
freshly built package image, 1 thread, the 10 factored O-max cases (30 entries), 3 interleaved rounds, 2026-12-04
21:58–22:50 UTC. Every round settled at the first attempt (0 retries; reference 196.5 µs), and every entry is valid
(correctness `pass`, or `not-applicable` for `workspace`). The 20 `bellman`/`solve_rvi` entries are 0.991–1.019 [20 no
change]. Over all 30 entries there are 0 regression verdicts (29 no change, 1 speedup). The 24 entries with evidence
have a maximum B/A of 1.023 (`fimdp-dense-v2-d10-a1-omax`/`workspace`, A spread 3.8%).

Result, by session. Regressions with evidence (A-side spread ≤ 5%, every round settled, no CLOCK); all are in code the
phase did not change:

* *S1:* the 5 1-thread full-matrix entries listed above, none at 16 threads. S1's re-check refutes three with
  evidence. For `fimdp-dense-v2-d10-a4-omax`/`workspace` and `product-imdp-sparse-n10000-nnz10-a4-dfa4`/`workspace` the
  S1 re-check is not evidence either way; S2 gives "no change" for both (1.024 full matrix; 1.008 re-check).
* *S2:* the 16 factored O-max `bellman`/`solve_rvi` entries of the full matrix and 18 of 20 in the re-check (T-1). Three
  full-matrix `workspace` entries: the two product entries at 1 thread, which are "no change" in S2's own re-check
  (1.011, 1.008), and `imdp-sparse-n100000-nnz10-a4`/`workspace` at 16 threads (1.097), whose two re-checks (S2 0.901
  with A spread 32.7%; S3 1.051 with A spread 14.4%) are not evidence either way (F-1). The S2 re-check adds one
  factored O-max `workspace` entry, `fimdp-sparse-v2-d50-k10-a1-omax` 1.038 (A spread 1.6%), which is 0.995 (A spread
  0.4%, no change) in the S2 full matrix.
* *S3:* none in AB, AC and `1c2-t16-ws`. In AQ (QE's package image), 19 of the 20 factored O-max `bellman`/`solve_rvi`
  entries (T-1; the twentieth, `fimdp-dense-v2-d10-a4-omax`/`solve_rvi` 1.147, has A spread 5.3%) and `fimdp-dense-v2-d10-a4-omax`/`workspace` 1.055 (A spread 0.3%).
* *S4:* none.

The factored O-max regression of S2 is not reproduced with freshly built package images (S3 AB; S4, QE's own run), and
neither is it at the 1b.1 commit (S3 AC). It is reproduced only with the package image QE's S2 run built for the head
(S3 AQ); see T-1 (1c).

**Correctness.** S1: every entry of all 32 kept processes (12 full-matrix, 20 re-check) has `valid = true`, with correctness
`pass` (or `not-applicable` for `workspace`), 0 invalid. The largest |ΔV| against the stored `bcbf0df` references over
all checks is 2.33e-15 (the reassociation of the H6 block sums, § 12.3). S3: every entry of all 30 kept processes
(`1c2-*`) has `valid = true`.

**Allocations (steady-state `bellman!`).** Measured with a pre-built workspace and strategy cache on both refs for every `bellman` case of the
registry and all four `upper_bound`/`maximize` modes (`@allocated`; 1 thread: 25 calls after 5 warm-ups; 16 threads: 200
calls after 5 warm-ups; worktrees `bcbf0df` and `004c270`). No case and mode allocates more on the head, by minimum or by
median, at either thread count. Bytes per call for the 38 `bellman` cases of the full suite (range over cases and
modes; minimum = median in every family):

| family | 1 thread, `bcbf0df` → head | 16 threads, `bcbf0df` → head |
|---|---|---|
| dense IMDP, dense product | 0 → 0 | 7 104 → 7 104 (IMDP); 30 464 → 30 464 (product) |
| sparse IMDP | 640 000–25 600 000 → 0 | 968 128–38 408 128 → 8 128 |
| sparse product | 256 000–10 240 000 → 0 | 418 560–15 394 560 → 34 560 |
| real model | 52 992 → 0 | 87 872 → 8 384 |
| factored IMDP (unchanged code) | 70 400–471 064 000 → identical | 113 728–471 076 480 → identical |

The decrease is the 1b.1 change (no dynamic ordering and no per-column allocation in the sparse sort). Under 16
threads, the per-call bytes of the threaded factored O-max path differ between processes on both refs. In the
full-matrix files, `bellman` of the factored O-max cases records 1.5× the bytes in round r3-B only (e.g.
`fimdp-dense-v2-d10-a1-omax` 113 728 vs 78 528). The separate 200-call check measures 113 728 bytes on both refs for that
case, so this is process-to-process scheduling variance, not a change of the head. Outlier calls above the minimum occur
on both refs (5 case-mode rows on `bcbf0df`, 6 on the head, over the 38 full-suite cases at 16 threads).

### 13.3 Environment and clock

| Item | Value |
|---|---|
| Session | S1: 2026-11-04 23:56 UTC to 2026-11-05 07:30 UTC (full matrix: 1 thread then 16 threads, one session); re-check 07:31–08:40 UTC. The rest of this table describes S1. S2 (QE): 2026-12-03 20:07 UTC to 2026-12-04 05:13 UTC with QE's driver `qe1c-driver.py`. S3: 2026-12-04 07:57–11:01 UTC with a copy of that driver (`benchmark/results/logs/1c2-state/1c2-driver.py`, chain `1c2-chain.sh`), same command per process. S3 used the same environment checks before every process and every 30 s. Retries: 2 `NOT settled` attempts each in AB and AQ, 4 in AC and 1 in `1c2-t16-ws`, all killed after the reference line and repeated. Kept references settled at 196.5 µs with a probe range of 0.0–2.0%. S2 and S3 ran after the host upgrade to Fedora 45, kernel 7.3.6, in the same boot (2026-12-01 13:35 UTC). S4 (QE cycle 2): 2026-12-04 21:58–22:50 UTC, after the upgrade, 6 processes, each settled at the first attempt (0 retries), reference 196.5 µs with a probe range of 0.0–0.5% |
| Power | `platform_profile` `performance`, EPP and governor `performance`, `no_turbo` 0, AC online, `cpuset.cpus.isolated` empty, no foreign Julia process, before every timed process and in every post-run check (`1c-envcheck.sh`); AC and profile also checked every 30 s during each run. 1-minute load average 0.21–2.45 at the passing pre-run checks (the check requires < 2.5; after a 16-thread process the driver waited while the load was 2.53–9.81). A desktop session with Firefox (≤ 8.8% CPU) was open |
| CPU / Julia | Intel Core Ultra 7 255H, Julia 1.13.1, compact pinning (ThreadPinning.jl, thread i → CPU i−1) |
| Clock | Every kept process logged a settled reference of 196.5 µs (reference-probe range 0.0–0.9% at 1 thread, 0.0–1.5% at 16 threads, over all 32 kept processes: 16 per thread count, full matrix and re-check). Processes whose reference was `NOT settled` were killed right after the reference and repeated: 10 at 1 thread and 2 at 16 threads (full matrix), 5 at 1 thread and 0 at 16 threads (re-check) |
| Command per process | `julia -C native -J…/sys.so -g1 --color=no --project=<wt>/benchmark --threads=T <wt>/benchmark/run.jl --suite full --backend cpu --filter F --entries workspace,bellman,solve_rvi,solve_ivi,solve_dfa,solve_cs_stationary,solve_cs_timevarying --out <round file>`, the per-round command of `ab.jl` (`run_cmd`) plus `--color=no`. Worktrees: `bcbf0df` and `004c270` with the harness of the invoking checkout overlaid, as `ab.jl` does. Each process ran on a pseudo-terminal so that the clock-reference line reached the log before the run ended (1c Finding F-2) |
| Filters | full matrix `.` (labels `1c-t1-full`, `1c-t16-full`); re-check `^(fimdp-dense-v2-d10-a4-omax\|fimdp-sparse-v2-d10-k4-a4-vertex\|fimdp-sparse-v2-d50-k10-a4-omax\|imdp-sparse-n10000-nnz10-a4\|product-imdp-sparse-n10000-nnz10-a4-dfa4\|fimdp-sparse-v3-d10-k3-a1-vertex)$`, 5 rounds (labels `1c-t1-recheck`, `1c-t16-recheck`) |
| Discarded | An earlier session (2026-11-04 11:23–20:23 UTC) was discarded completely: AC was lost during its rounds r2A/r2B (from 15:51 UTC), its rounds would have spanned two sessions, and the driver then stopped on the 15-minute environment bound. Its files and every killed or `NOT settled` attempt are in `benchmark/results/logs/1c-discarded/` (local) |

Raw files (local): `benchmark/results/logs/ab/1c-t1-full/`, `1c-t16-full/`, `1c-t1-recheck/`, `1c-t16-recheck/`
(`<label>-r<i>-{A,B}.{json,log}`, summaries and spreads), and `benchmark/results/logs/ab/1c-summary/1c-agg.{md,json}`.

### 13.4 Interface, modularity, formatting, Lean, GPU

* **Interface.** `git diff bcbf0df 004c270 -- src ext` touches only `src/bellman.jl`. No export, `public` name, docstring
  or tier-1/tier-2 signature changed. `_bellman_helper!` keeps its signature and keywords. The new names
  (`OMaxWorkspace`, `ThreadedOMaxWorkspace`, `omax_state_loop!`, `omax_ordering`, `blocked_gap_value`,
  `DENSE_GAP_BLOCK_SIZE`) are internal (tier 3). No public API change.
* **Modularity.** Choices are made by dispatch: `omax_state_loop!` per workspace kind, `omax_ordering(::Val)`, and
  `Val(DENSE_GAP_BLOCK_SIZE)`. There is no size or thread branch in the hot loops. The one heuristic constant,
  `DENSE_GAP_BLOCK_SIZE`, is defined once and links to `benchmark/results/1b.3-sweep.md`. `src/` has no CUDA code.
  There are no copy-paste variants: `blocked_gap_value` finishes with the shared `gap_value`. JET
  (`report_opt(...; target_modules = (IntervalMDP,))` on `bellman!` for every `bellman` case of the registry, 4 modes, 1
  thread) reports 0 issues on both refs, and the unfiltered report counts are identical. `julia_format.py check --base bcbf0df`:
  `RESULT: PASS`.
* **Lean.** `lake build` (pinned `v4.33.0-rc2`) passes and `check_julia_refs.py` reports 0 offenders. `AxiomCheck.lean`
  uses only `propext`, `Classical.choice` and `Quot.sound`. `1c` updated the stale `src/bellman.jl` line numbers in
  `lean/IntervalMDPProofs/OMax.lean` and the description of the sparse sort call (now `omax_ordering`), in docstrings
  only (§ 12.3 observation).
* **GPU.** No change of the phase is called by the CUDA path. `ext/` defines its own `_bellman_helper!` methods for
  `Cu*Workspace` types and calls none of `state_action_bellman`, `gap_value`, `blocked_gap_value`, `omax_ordering` or
  `omax_state_loop!` (`git grep` over `ext/`; the `gap_value` names in `ext/cuda/bellman/sparse.jl` are local
  variables). `git diff bcbf0df 004c270 -- ext` is empty. GPU tests not required.
* **Docs.** `docs/src/developer.md` gained a "CPU implementation" subsection (O-max ordering, dense blocked budget walk,
  sparse stable sort with `omax_ordering`, threading). The docs build has the same two pre-existing doctest failures on
  `bcbf0df` and on the head (`docs/src/usage.md:92-131`, `src/robust_value_iteration.jl:98-112`). A build without
  doctests passes on both with the same single warning.

### 13.5 Findings of the phase

| Finding | Status after `1c` |
|---|---|
| Phase 0 B-1 (strategy cache) | fixed earlier (`1fc44d3`) |
| Phase 0 B-2 (IVI on CUDA), B-3 (CUDA sparse-marginal fIMDP), B-4 (CUDA coverage) | open, assigned to `3f.1`–`3f.3` |
| 1a F-1 (wider noise-check entry set) | closed (accepted deviation) |
| 1a F-2 (no CUDA adapt rule for `ProductProcess`) | open, part of B-4 (`3f.3`) |
| 1a F-3 (`CLOCK_REF_INFO` not in the result JSON) | open. `1c` again detected `NOT settled` from the log text; see 1c F-2 |
| 0r F-1 (`profile.jl` one run per `--out`) | open (tooling) |
| 0r F-2 (GPU power cap 6 W of 35 W) | open (firmware/environment); no CUDA timing in Phase 1 |
| 0r F-3 (environment checked only before and after a run) | open in the committed harness; the `1c` scratch driver checks AC and profile every 30 s during a run |
| 1b.1 F-1 (1-thread regression check UNAVAILABLE) | closed by QE (§ 12.1), and covered again by the settled `1c` 1-thread matrix |
| 1b.1 F-2 (`ab.jl` does not repeat `NOT settled` rounds) | open follow-up: a `--retry-not-settled N` option. Not implemented in `1c` (no new work in a close sub-phase); `1c` used a scratch driver |
| 1b.3 observation (stale line numbers in `OMax.lean`) | resolved in `1c` (docstring-only change; needs a Formal Verification run) |
| Inventory row 1 should name `blocked_gap_value` | resolved in `1c`: rows 1 and 2 of `harness/specs/inventory-intervalmdp.md` updated (doc fix) |

New in `1c`: one trade-off Finding, T-1, **accepted by the operator on 2026-12-04; the factored path is deferred to
`4b.3`**. There is no `S-`, `I-` or `B-` Finding.

* **T-1 (1c) — 1-thread factored O-max regression in S2 follows one package-image build of the head, not the phase's
  source.**
  * *Evidence.* In S2 (QE), every factored O-max `bellman`/`solve_rvi` entry regresses at 1 thread: 16 of 20 in the
    full matrix (B/A 1.032–1.061) and 20 of 20 in the 5-round re-check (1.050–1.190; 97 of 100 round ratios above
    1.03). There is no regression at 16 threads (S2 full matrix, the 20 factored O-max `bellman`/`solve_rvi`
    entries: 18 no change, 2 speedup).
  * *Source.* The phase does not touch the factored O-max path. `git diff bcbf0df 004c270 -- src` leaves
    `_bellman_helper!`, `state_bellman!`, `state_action_bellman` and `orthogonal_inner_bellman!` for
    `FactoredIntervalOMaxWorkspace`, and the sparse `gap_value(Vp, budget)` they call, byte-identical. The 1b.1 merge
    of `_bellman_helper!` covers only the IMDP O-max workspaces (`OMaxWorkspace`, `ThreadedOMaxWorkspace`).
  * *Generated code and JET.* The tree of non-inlined callees of factored `bellman!` (44 method instances) is identical
    on both refs. Its `code_native` is identical up to embedded constants and stack-slot offsets. JET `report_opt`
    reports 0 on both refs, also with a run-time `upper_bound::Bool`.
  * *S3, fresh builds.* With freshly built package images, A/B `bcbf0df` vs `004c270` gives 20 of 20 "no change",
    0.995–1.014 (`1c2-t1-omax-AB`). The bisect to `283e66c` gives 0.981–0.999 (`1c2-t1-omax-AC`). Single-case
    localisation runs (`fimdp-dense-v2-d10-a1-omax`, `workspace,bellman`, not evidence) at three other worktree paths
    with fresh images, one of the same length as QE's, give `bellman` on B within 1% of A.
  * *S3, QE's build.* Recreating the worktree at QE's path made Julia reuse the package image QE's run had built
    for the head (`~/.julia/compiled/v1.13/IntervalMDP/2ljWd_ZAHVU.so`, built 2026-12-03 20:01 UTC). That reproduces
    the regression: 20 of 20, 1.060–1.217, with 59 of 60 round ratios above 1.03 (`1c2-t1-omax-AQ`). A fresh image of the same source at
    a path of the same length (`2ljWd_99nGB`) gives `fimdp-dense-v2-d10-a1-omax`/`bellman` 195.0–195.4 µs. QE's image
    gives 233.6–238.2 µs (4 processes), and `bcbf0df` 194.5–194.6 µs (2 processes each; localisation runs).
  * *S4, QE's independent fresh-image A/B.* QE's own A/B with freshly built package images on both sides
    (`qe1c3-t1-omax`, 2026-12-04 21:58–22:50 UTC, 3 rounds, every round settled with 0 retries) gives the 20 factored
    O-max `bellman`/`solve_rvi` entries 0.991–1.019, all "no change", and 0 regression verdicts over all 30 entries. The
    maximum B/A over the 24 entries with evidence is 1.023 (`fimdp-dense-v2-d10-a1-omax`/`workspace`).
  * *Cause.* The cause is a build-instance effect of one compiled package image, not of the source. The factored code
    that the two processes generate differs only in alignment padding and branch-label layout inside `Base.Sort`'s
    `ScratchQuickSort` `_sort!` kernel, which the factored sort calls. The micro-architectural mechanism was not
    established further.
  * *Other sessions.* S1 shows the opposite sign in the same unchanged code (factored O-max 1-thread "speedups", e.g.
    0.946).
  * *Magnitude.* Up to +19% (S2) and +21.7% (S3, QE's image) on 1-thread factored O-max `bellman`/`solve_rvi`. With
    a fresh image there is none (S3 AB, S4). There is none at 16 threads (S1, S2).
  * *Recommendation.* **Accept** — accepted by the operator 2026-12-04; factored path deferred to `4b.3`. No change to the phase's code can remove an effect its source does not cause. A
    source-level fix in the factored path would be the factored O-max `Val`/ordering rework planned for `4b.3`,
    which is out of scope here. Carry two notes to `4b.3`. First, measure the factored path there with freshly built
    package images on both sides. Second, as a harness follow-up, have `ab.jl` (and the drivers) build a fresh
    package image per side and run (or compare two independently built images per side), so that build-instance
    effects are detected and not attributed to a change.

* **F-1 — 16-thread `workspace` entries are too noisy to be evidence.** S1: at 16 threads the flagged workspace-construction
  entries of the factored cases have A-side spreads of 6.3–48.5% over the rounds (full matrix and re-check). Their
  regression verdicts (B/A 1.035–1.206, unchanged code) are therefore UNAVAILABLE under the evidence rule. At 1 thread the
  same entries are "no change" in the re-check. `imdp-sparse-n100000-nnz10-a4`/`workspace` at 16 threads is in the
  same state: 1.097 (S2 full matrix, A spread 1.6%), 0.901 (S2 re-check, A spread 32.7%) and 1.051 over 6 settled rounds
  (S3, per round 0.966–1.170, A spread 14.4%). It is not evidence either way. A larger budget for these entries would
  make them usable.
* **F-2 — the clock-reference line reaches a redirected log only at process exit.** `run.jl`'s stderr is block-buffered
  when it is redirected to a file, so a driver (and `ab.jl`) can only see `NOT settled` after a whole run. One
  21-minute process (the first attempt of the discarded session) was wasted this way before `1c` switched to a pseudo-terminal. A `flush(stderr)` after the
  reference in `lib/clock.jl`, together with the `ab.jl` retry option (1b.1 F-2), would make early retries possible
  from the committed harness.
* **F-3 — AC loss during a timed run is invisible to `ab.jl`.** In the discarded first session, AC was lost during two
  rounds and was noticed only at the post-run check (see 0r F-3).
