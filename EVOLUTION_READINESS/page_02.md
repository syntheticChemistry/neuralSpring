# EVOLUTION READINESS — page 2 of 2

### Session 113 — Cross-Spring S86 Evolution Benchmark (March 2, 2026)

Full cross-spring evolution validation and benchmarking of ToadStool S86 surface.

| Area | Details |
|------|---------|
| **validate_modern_cross_spring** | 57 → **68/68 PASS**: +11 checks for S80 nautilus (brain/observe/drift/bridge), S81 hydrology (5 ET₀ methods), S86 ComputeDispatch |
| **bench_cross_spring_modern** | 10 → **14/14 PASS**: +hydrology (5 ET₀ sub-µs), +nautilus (brain 8.6µs, drift 0.5µs, bridge 950ms) |
| **Provenance tracking** | 6 source springs documented: hotSpring, wetSpring, airSpring, groundSpring, bingoCube, neuralSpring |
| **Cross-spring shaders** | 844+ WGSL in ToadStool, 41 in metalForge, 15+ neuralSpring→ToadStool absorbed |
| **Quality gates** | fmt ✓ · clippy ✓ (0 warnings) · 861/861 lib ✓ · 208/208 validate_all ✓ |

|| Session 113: Cross-Spring S86 Evolution | validate_modern_cross_spring 68/68, bench_cross_spring_modern 14/14, 6-spring provenance, 208/208 validate_all | **ALL GREEN** |

### Session 119 — Deep Lint Evolution + Shared Helpers (March 3, 2026)

Full `#[allow(` → `#[expect(` migration across entire codebase. 4 shared validation
helpers extracted (max_abs_diff_f64, bench_once, bench_median, median_duration_us).
13 bin files migrated to shared helpers. 8 new tests.

| Action | Detail |
|--------|--------|
| **Bin #![allow( → #![expect(** | 208 module-level + 31 inline → `#![expect(` with reasons. 477+ unfulfilled expectations resolved |
| **Lib #![allow( → #![expect(** | 28 remaining module-level converted. Only 6 `#[allow(` remain (all `#[cfg(test)]`) |
| **Zero lib warnings** | 28 warnings fixed (GPU ops, Anderson, triangle, geography, registry) |
| **Shared helpers** | `max_abs_diff_f64`, `bench_once`, `bench_median`, `median_duration_us` extracted to validation module |
| **13 bin migrations** | 3 max_diff + 4 bench_once + 6 median → shared helpers |
| **Tests** | 869 lib tests (up from 861 — 8 new for shared helpers) |
| **Quality gates** | fmt ✓ · clippy ✓ (0 lib/0 bin/0 unfulfilled) · doc ✓ · 869/869 lib ✓ |

||| Session 119: Deep Lint Evolution | 239 allow→expect, 477+ unfulfilled resolved, 4 shared helpers, 13 migrations, 869 lib tests | **ALL GREEN** |

### Session 121 — SimpleMlp Rewire + HMM f64 ComputeDispatch (March 4, 2026)

WDM surrogates rewired to `barracuda::nn::SimpleMlp`, eliminating local `MlpLayer`
(~300 LOC). HMM Viterbi chain rewired from per-step f32 Tensor loop to single f64
`barracuda::ops::bio::hmm_viterbi` ComputeDispatch. Cross-spring modern benchmark
documents provenance across 5 springs.

| Action | Detail |
|--------|--------|
| **WDM EOS + Transport** | `wdm_surrogate.rs` + `wdm_transport.rs` → `barracuda::nn::SimpleMlp` with `DenseLayer` format, domain normalization preserved |
| **HMM Viterbi chain** | `gpu_ops/bio/hmm.rs` → `barracuda::ops::bio::hmm_viterbi` (f64 log-domain `ComputeDispatch`) |
| **GPU validation binaries** | `validate_barracuda_wdm_eos.rs` + `validate_barracuda_wdm_transport.rs` updated for `SimpleMlp` layer iteration |
| **New: S121 rewire validator** | `validate_barracuda_s121_rewire` — 80/80 PASS (SimpleMlp EOS/Transport + HMM Viterbi/forward) |
| **New: modern bench** | `bench_cross_spring_modern` — 28/28 PASS (5-spring provenance) |
| **Upstream rewires** | 44 → **46** (SimpleMlp + hmm_viterbi) |
| **Quality gates** | fmt ✓ · clippy ✓ (0 warnings) · test ✓ (869/869 lib) · doc ✓ |

### S121 Current State (March 4, 2026)

| Metric | Value |
|--------|-------|
| validate_all | **230/230 PASS** |
| Binaries | 234 |
| Library tests | 869 |
| Latest handoff | **V81** (S121) |
| Sessions covered | 44–121 |
| Upstream rewires | 46 |
| Dispatch parity | 53/53 |
| ComputeDispatch bridge | 14/14 |
| NUCLEUS PCIe | 38/38 |
| `#[allow(` in lib (non-test) | **0** |
| `#[allow(` in bins | **0** |
| S121 rewire validation | 80/80 |
| Cross-spring modern bench | 28/28 |

---

### Benchmark Coverage (S123)

| Comparison | Coverage | Location |
|------------|----------|----------|
| **Python ↔ BarraCUDA CPU** | 15 domains | `validate_barracuda_cpu_bench` + 15 `control/*/bench_*.py` scripts |
| **Python ↔ CPU ↔ GPU** (3-way) | MLP/Transformer scaling | `metalForge/fossils/bench/bench_scaling.{py,rs}` |
| **Paper 026 BarraCUDA promotion** | CPU (11) + GPU (14) = 25/25 | `validate_barracuda_glucose_prediction` — LSTM Tensor matmul, GPU↔CPU parity ≤1.07e-6 |
| **Kokkos ↔ BarraCUDA GPU** | External only | `wateringHole/BARRACUDA_KOKKOS_GPU_BENCHMARK_RESULTS_MAR04_2026.md` |
| **Kokkos scripts in neuralSpring** | None | Kokkos benchmarks live in wateringHole as handoff docs |

Python ↔ BarraCUDA CPU benchmarks exist for all 14 Phase 0++ domains (pairwise L2,
Jaccard, Hill gate, multi-objective fitness, commutator, swarm NN, Anderson IPR,
eco batch fitness, NK fitness, RK4 GRN, HMM forward, replicator dynamics, Hamming
distance, global FST).

Kokkos comparison data (BarraCUDA WGSL vs Kokkos CUDA) is documented in wateringHole
handoff docs. No Kokkos benchmark scripts live in neuralSpring — Kokkos serves as
an external Tier 1 performance baseline per `BARRACUDA_KOKKOS_VALIDATION_BASELINE_NOTICE`.

*Evolution readiness tracker — following the hotSpring pattern for ToadStool absorption.*
