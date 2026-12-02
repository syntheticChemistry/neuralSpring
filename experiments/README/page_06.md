# README — page 6 of 7

## Experiment 081: Cross-Spring S86 Evolution Benchmark + Modern Validation (S113)

**Date**: March 2, 2026
**Session**: S113
**ToadStool**: `2fee1969` (S86)

### Motivation

With ToadStool S86 absorbed and nautilus rewired, we need comprehensive validation and benchmarking that exercises the full cross-spring evolution surface — tracking which springs contributed what to the shared compute infrastructure and benchmarking the modern capabilities.

### Procedure

1. Surveyed all local impls vs upstream barracuda (RK4, eigh, FFT, stats, shaders)
2. Surveyed cross-spring shader provenance: 692+ WGSL in ToadStool, 41 in metalForge, 15+ neuralSpring→ToadStool absorbed
3. Extended `validate_modern_cross_spring.rs` (57→68 checks):
   - S80 nautilus brain/observe/DriftMonitor via barracuda::nautilus
   - S80 SpectralNautilusBridge train+predict roundtrip
   - S81 hydrology absorption: thornthwaite, hamon, makkink, turc ET₀
   - S86 ComputeDispatch 144 ops tracking
   - Updated provenance summary to S112 state
4. Extended `bench_cross_spring_modern.rs` (10→14 checks):
   - S81-86 hydrology benchmark: 5 ET₀ methods
   - S80 nautilus benchmark: brain, observe, shell, drift, bridge
   - Updated cross-spring provenance summary
5. Updated `bench_modern_rewire.rs` ToadStool references (1dd7e338→2fee1969 S86, 703→692+)
6. Full quality gate: fmt ✓, clippy ✓ (0 warnings), 861 lib tests ✓, 208/208 validate_all ✓

### Results

| Metric | Value |
|--------|-------|
| `validate_modern_cross_spring` | **68/68 PASS** (was 57) |
| `bench_cross_spring_modern` | **14/14 PASS** (was 10) |
| Cross-spring provenance chains | 6 springs (hS, wS, aS, gS, nS, bC) |
| Hydrology ET₀ methods benchmarked | 5 (sub-µs each) |
| Nautilus brain create | 8.6µs |
| DriftMonitor 20-gen cycle | 0.5µs |
| SpectralNautilusBridge full roundtrip | ~950ms (ESN training inside) |

### Cross-Spring Provenance Map

| Source | → ToadStool | → neuralSpring |
|--------|-------------|----------------|
| hotSpring | DF64, Fp64Strategy, brain arch, split_workgroups | eigh, spectral, NautilusBrain |
| wetSpring | Shannon, Bray-Curtis, HMM, NMF, diversity fusion | alpha_diversity, HMM dispatch |
| airSpring | regression, hydrology (5 ET₀ methods), metrics | fit_linear, soil_water, ET₀ |
| groundSpring | bootstrap, multinomial, MC, jackknife | norm_cdf/pdf, kimura, CI |
| bingoCube | Nautilus brain/shell/drift | → absorbed into barracuda::nautilus S80 |
| neuralSpring | batch_fitness, pairwise, eigh, swarm_nn, chi²/KL | full roundtrip via SpectralNautilusBridge |

### Findings

- Most math is already rewired to barracuda. Only `primitives::rk4_step` remains as a local single-step RK4 (barracuda provides adaptive RK45 which is a different algorithm, appropriate for full ODE integration).
- Cross-spring shader provenance is well-tracked: 15+ neuralSpring shaders absorbed into ToadStool, 3 explicitly credited in barracuda source comments.
- Hydrology functions are pure math — sub-microsecond execution. Perfect for CPU-side pre-processing before GPU pipelines.
- The nautilus evolutionary reservoir is fast (brain+observe in ~16µs total) but the SpectralNautilusBridge full roundtrip is ~950ms due to internal ESN training — a good candidate for GPU acceleration via BatchedEncoder in future.

**Status**: COMPLETE

---

## Experiment 082: Pure GPU Pyramid Complete — 15/15 Phase 0++ (S114)

**Date**: March 2, 2026
**Session**: S114
**ToadStool**: `2fee1969` (S86)

### Motivation

The validation pyramid had 3 gaps in the Pure GPU tier: papers 015 (Swarm), 020 (Regulatory), and 021 (Signal) were not included in `validate_gpu_pure_workload_all`. All GPU shaders existed upstream (`SwarmNnGpu`, `Rk45AdaptiveGpu`, `HillGateGpu`), they just needed wiring into the comprehensive pure GPU validator.

### Procedure

1. Surveyed full validation pyramid per paper — identified 3 gaps in Pure GPU tier
2. Added `SwarmNnGpu` domain (Paper 015): NeuralNet controllers dispatched to GPU, action distribution validated
3. Added `Rk45AdaptiveGpu` domain (Paper 020): Dormand-Prince f64 ODE step via typed GPU op, endpoint state validated
4. Added `HillGateGpu` domain (Paper 021): two-input Hill function f64 grid, GPU mean vs CPU reference with 1e-6 tolerance
5. Added `GPU_HILL_GATE_F64` tolerance constant (1e-6)
6. Full quality gate: fmt ✓, clippy ✓ (0 warnings), 861 lib tests ✓, 208/208 validate_all ✓
7. Confirmed all pyramid tiers independently: CPU bench 31/31 (39.0×), cross-system 46/46, mixed hardware 47/47

### Results

| Tier | Before | After |
|------|--------|-------|
| Python controls | 15/15 | 15/15 |
| Pure Rust (Rs) | 15/15 | 15/15 |
| BarraCUDA CPU bench | 31/31 (39.0× geomean) | 31/31 (39.0× geomean) |
| BarraCUDA GPU dispatch | 15/15 | 15/15 |
| **Pure GPU workload** | **10/10 (9 domains)** | **13/13 (12 domains)** |
| metalForge mixed hardware | 46+47/93 | 46+47/93 |
| validate_all | 208/208 | **208/208** |

### Findings

- `SwarmNnGpu` dispatch produces identical action distributions to CPU for NeuralNet controllers
- `Rk45AdaptiveGpu` f64 pipeline produces finite, positive ODE solutions matching the adaptive Dormand-Prince integration
- `HillGateGpu` f64 grid matches CPU `two_input_hill` to 1e-6 precision — transcendental `pow` in WGSL f64 is well-behaved
- The full validation pyramid is now complete: every Phase 0++ paper (011-025) is validated at all 6 tiers

**Status**: COMPLETE

---

## Experiment 083: CPU↔GPU Dispatch Parity + ComputeDispatch + NUCLEUS PCIe Bypass (S115)

**Date**: March 2, 2026
**Session**: S115
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Extend CPU↔GPU dispatch parity to full Dispatcher API coverage, prove Dispatcher↔barracuda::dispatch bridge for ToadStool ComputeDispatch absorption, and validate NUCLEUS atomics with PCIe bypass + biomeOS graph coordination.

**Procedure**:
1. Extended `validate_barracuda_dispatch_parity` with 8 uncovered ops: multi_obj_fitness, swarm_nn_forward, integrate_ode_batch, inter_population_af_variance, hmm_backward_step, hmm_viterbi_step, hmm_chain, detect_introgression
2. Created `validate_compute_dispatch_evolution` proving Dispatcher → barracuda::dispatch bridge (9 ops + threshold routing + determinism)
3. Created `validate_nucleus_pcie_mixed_pipeline` validating NUCLEUS Tower→Node→Nest chain, PCIe bypass cost model, NPU routing decisions, GPU→NPU science pipeline, and biomeOS multi-stage graph coordination

**Key Findings**:
- `validate_barracuda_dispatch_parity`: 30 → **53/53 PASS** — all Dispatcher GPU ops have proven CPU↔GPU parity
- `validate_compute_dispatch_evolution`: **14/14 PASS** — Dispatcher math is bit-identical to barracuda::dispatch (ready for ToadStool ComputeDispatch absorption)
- `validate_nucleus_pcie_mixed_pipeline`: **38/38 PASS** — PCIe bypass cost model, multi-hop chaining, NPU routing (5 substrate decisions), GPU↔NPU science pipeline, NUCLEUS Tower→Node→Nest provenance, biomeOS graph pipeline with dispatch↔CPU parity
- multi_obj_fitness uses f32 GPU path → 2e-3 max diff (within TENSOR_MATMUL_F32 tolerance)
- ODE batch integration: GPU↔CPU parity at 1.5e-7 (within GPU_RK4_F32 tolerance)
- All HMM ops (backward, Viterbi step, chain, introgression) GPU↔CPU parity proven
- biomeOS graph: spectral → population → information pipeline preserves IPR and entropy parity across substrates
- **210/210 validate_all PASS**, 861 lib tests, 0 clippy, 0 fmt

**Status**: COMPLETE

---

## Experiment 084: ToadStool S87 Sync — Deep Debt Evolution (S116)

**Date**: March 2, 2026
**Session**: S116
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Sync neuralSpring to ToadStool S87 (`2dc26792`), which includes deep debt evolution (FHE shader fixes, async-trait reclassification, unsafe audit, gpu_helpers refactor, CPU module ungating). Validate seamless upgrade and create S87-specific sync validator.

**Procedure**:
1. Pulled ToadStool HEAD: 2 commits since S86 (S87 deep debt + CPU ungating fix)
2. Reviewed all barracuda API changes: no breaking changes found
3. Built neuralSpring against S87 — clean build, 0 clippy, 861/861 lib tests
4. Ran full validate_all against S87 — 210/210 PASS (all existing validators)
5. Created `validate_toadstool_s87_sync` testing: CPU module accessibility (stats, diversity), BarracudaError evolution (is_device_lost, io variant), nautilus S87 compat, Dispatcher core ops, barracuda::dispatch bridge
6. Updated all pin references from S86 (2fee1969) to S87 (2dc26792)

**Key Findings**:
- `validate_toadstool_s87_sync`: **18/18 PASS** — all S87 APIs work correctly
- barracuda::stats::correlation::variance uses sample variance (ddof=1), not population
- CPU modules (stats, diversity, correlation) properly accessible without GPU feature gate
- BarracudaError::is_device_lost() and BarracudaError::io() work as expected
- Nautilus brain/drift/shell APIs unchanged from S86
- Dispatcher and barracuda::dispatch bridge produce identical results on S87
- ToadStool S87: 844+ WGSL shaders (up from 692+), 37 DF64 (up from 26)
- **211/211 validate_all PASS**, 861 lib tests, 0 clippy, 0 fmt

**Status**: COMPLETE

---

## Experiment 085: Cross-Spring Shader Evolution & Provenance Benchmark (S117)

**Date**: March 2, 2026
**Session**: S117
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Validate and benchmark the full cross-spring evolution chain, proving that operations contributed by each spring (hotSpring precision, wetSpring bio, neuralSpring ML, groundSpring uncertainty, airSpring hydrology) converge correctly through ToadStool S87's 844+ WGSL shaders. Track provenance — when and where each operation was absorbed.

**Procedure**:
1. Surveyed rewire opportunities: local CPU refs (softmax, gelu, sigmoid, rk4_step) vs barracuda equivalents
2. Created `validate_cross_spring_shader_evolution` — 42 checks across 5 spring origins
3. Created `bench_cross_spring_shader_evolution` — 15 harness checks + timing for all springs
4. Proved 3-tier parity: local CPU ref == barracuda::dispatch == Dispatcher GPU
5. Benchmarked per-operation with provenance tracking (T0 local → T1 bc::dispatch → T2 GPU)
6. Full quality gate: cargo fmt, clippy, 861/861 lib tests, 212/212 validate_all

**Key Findings**:

*neuralSpring origins*:
- softmax: local CPU == Dispatcher == barracuda::dispatch (exact f64 parity)
- gelu: local CPU == Dispatcher == barracuda::dispatch (exact f64 parity)
- matmul: Dispatcher == barracuda::dispatch (64x64, 1614µs GPU vs 1903µs dispatch overhead)
- softmax GPU speedup: 2.08x vs local CPU (256 elements)
- sigmoid: local CPU reference validated; GPU path via sigmoid_f64.wgsl
- RK4: 1000-step energy conservation < 1e-6; GPU batch via rk4_parallel.wgsl

*wetSpring origins*:
- Shannon/Simpson/chao1/pielou/Bray-Curtis: all functional via barracuda::stats
- HMM forward: Dispatcher == barracuda::dispatch (exact parity)
- shannon_from_frequencies: uniform = ln(4) exact

*hotSpring origins*:
- eigensolve: 32x32 symmetric via Dispatcher eigh (11.2ms)
- spectral: level_spacing_ratio, bandwidth, condition_number, classify_phase — all functional
- pearson: 512 pairs in 0.7µs
- variance: Dispatcher == barracuda::dispatch (exact parity)

*groundSpring origins*:
- bootstrap CI: 200 pts × 500 reps in 235µs
- jackknife: 200 pts in 14.6µs
- kimura fixation: N=1000, prob in (0,1)
- norm_cdf: Φ(0) = 0.5 exact

*airSpring origins*:
- All 6 ET₀ methods functional (Hargreaves, Thornthwaite, Hamon, Makkink, Turc, FAO-56 batch)
- Hargreaves batch: 365 days in 0.7µs

*Convergence*:
- Full pipeline (variance+mean+frobenius): 3.4µs for 2048 elements
- All Dispatcher paths produce identical results to barracuda::dispatch
- **212/212 validate_all PASS**, 861 lib tests, 0 clippy, 0 fmt, 232 binaries

**Status**: COMPLETE

---

## Experiment 086: Deep Lint Evolution & Shared Validation Helpers (S119)

**Date**: March 3, 2026
**Session**: S119
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Evolve codebase to modern idiomatic Rust by migrating all `#[allow(` suppressions to precise `#[expect(` with reasons, extract shared validation helpers to reduce duplication across 232 binaries, and achieve zero production lint suppressions.

**Procedure**:
1. Converted 208 module-level `#![allow(` in `src/bin/` to `#![expect(` with reasons
2. Converted 31 inline `#[allow(` in `src/bin/` to `#[expect(` with reasons
3. Ran `cargo clippy` to identify 477+ unfulfilled expectations — removed over-suppressed lints
4. Converted 28 remaining lib `#![allow(` to `#![expect(`, resolved 29 unfulfilled
5. Identified 6 `#[allow(` in `#[cfg(test)]` that must remain (expect_used/unwrap_used don't fire in test context)
6. Extracted 4 shared helpers: `max_abs_diff_f64`, `bench_once`, `bench_median`, `median_duration_us`
7. Migrated 13 bin files to use shared helpers
8. Added 8 tests for shared helpers (861→869 lib tests)
9. Full validation: fmt, check, clippy (0/0/0), doc, 869 lib tests

**Findings**:
- Over-suppression is rampant: of 271 `#[allow(` conversions, 477+ individual lint entries were unfulfilled — the original `#[allow(` blocks suppressed lints that never fired. `#[expect(` catches this immediately.
- `clippy::expect_used` and `clippy::unwrap_used` do not fire in `#[cfg(test)]` modules. This is a known clippy behavior — test code is exempt from these lints. Must use `#[allow(` in test contexts.
- `clippy::wildcard_imports` fires inconsistently across lib/test compilation contexts for `use super::*` in test modules. Pragmatic: use `#[allow(` for these.
- `max_abs_diff_f64` was duplicated in 3 different forms plus ~25 inline usages.
- `median_duration_us` was independently implemented 6 times with subtle differences (midpoint rounding, integer vs float division).

**Key Results**:
- **0** `#[allow(` in production lib code (was 28 module-level + 4 inline)
- **0** `#[allow(` in bin code (was 208 module-level + 31 inline)
- **0** clippy warnings (pedantic + nursery) for lib and bin
- **0** unfulfilled lint expectations
- **869/869** lib tests PASS
- **212/212** validate_all PASS
- **4** shared helpers extracted, **13** bin files migrated

**Surprises**:
- The iterative nature of `#[expect(` migration: converting `#[allow(` to `#[expect(` is not a simple find-replace — each conversion requires a clippy run to identify which specific lints actually fire for that code. Automated Python scripts were essential for the 208-file bin pass.
- Some `#[allow(` blocks contained 4-5 lints, of which only 1-2 were actually firing. The `#[expect(` migration effectively performed a precise lint audit of the entire codebase.

**Status**: COMPLETE

---

### Experiment 087: Session 120 — Deep Debt Audit + CI Hardening + Idiomatic Evolution

**Date**: March 3, 2026
**Session**: 120
**Type**: Audit + Infrastructure

**Objective**: Comprehensive codebase audit against wateringHole standards, CI hardening, and final idiomatic evolution pass.

**Method**:
1. Full audit of all quality gates: lint, fmt, clippy (pedantic+nursery), doc, test coverage, file size, license, provenance, safety, data sources
2. Fixed production `clippy::suboptimal_flops` warning in `anderson_localization.rs` — `f64::from(i).mul_add(1.5, 0.5)` replaces `0.5 + f64::from(i) * 1.5`
3. Resolved 18 test warnings across 6 modules with targeted `#[expect(` + reason strings
4. Converted last 6 test-module `#[allow(` to `#[expect(` or removed (2 unfulfilled in `tests_cpu.rs`/`tests_gpu.rs`)
5. Hardened CI: `.github/workflows/rust.yml` clippy step → `--all-targets --all-features -- -D warnings -W clippy::pedantic -W clippy::nursery`
6. Aligned Makefile and justfile `lint-rust` targets with `--all-features` and `RUSTDOCFLAGS="-D warnings"`
7. BarraCUDA evolution review: documented 4 local shaders, absorption candidates, evolution blockers, Tier A/B/C readiness
8. V80 handoff crafted with full barraCuda usage inventory and CI hardening recommendations
9. Root docs updated: CHANGELOG, README, CONTROL_EXPERIMENT_STATUS, EVOLUTION_READINESS
10. V78 archived (superseded by V79 → V80)

**Findings**:
- Zero `#[allow(` remaining in entire codebase — first Spring to achieve this
- CI was missing `--all-features` flag — `primal` feature-gated `rpc_service` was never linted in CI
- `mul_add` FMA fusion opportunity was the only production clippy finding (single line, `anderson_localization.rs`)
- All 337 files have SPDX-License-Identifier headers
- All files under 1000 lines (max 953 in `tolerances/mod.rs`)
- 41 provenance records with full Python trace (script, commit, date, command)
- 139+ named tolerances with mathematical derivations
- Zero TODO/FIXME, zero unsafe, zero production mocks, zero hardcoded paths

**Key Results**:
- **0** `#[allow(` in entire codebase
- **0** clippy warnings (pedantic + nursery, all-features)
- **0** doc warnings
- **869/869** lib tests PASS
- **212/212** validate_all PASS
- **337/337** SPDX headers verified
- CI, Makefile, justfile now identical quality gates

**Status**: COMPLETE

---

### Exp 082: Session 121 — SimpleMlp Rewire + HMM f64 ComputeDispatch (March 4, 2026)

**Objective**: Rewire WDM surrogates to upstream `barracuda::nn::SimpleMlp` and HMM Viterbi chain to f64 `barracuda::ops::bio::hmm_viterbi` ComputeDispatch. Benchmark cross-spring evolution with 5-spring provenance.

**Method**:
1. Replaced local `MlpLayer` in `wdm_surrogate.rs` and `wdm_transport.rs` with `barracuda::nn::SimpleMlp` (~300 LOC eliminated)
2. Adapted JSON weight loading to bridge Python flat row-major → `DenseLayer` `Vec<Vec<f64>>` format
3. Rewired `hmm_viterbi_chain_gpu` from per-step f32 `Tensor` loop to single f64 `barracuda::ops::bio::hmm_viterbi` ComputeDispatch
4. Handled linear→log domain conversion at call site (`log_trans`, `log_init`, `log_emit` pre-extraction)
5. Updated 4 GPU/CPU validation binaries for `SimpleMlp` structure changes
6. Created `validate_barracuda_s121_rewire` (80 checks) and `bench_cross_spring_modern` (28 checks)
7. Documented cross-spring provenance: hotSpring (precision), wetSpring (bio), neuralSpring (domain), groundSpring (spectral), airSpring (hydrology)

**Findings**:
- `SimpleMlp::forward()` produces identical results to hand-rolled matmul loops (determinism confirmed)
- f64 Viterbi ComputeDispatch strictly better precision than f32 per-step Tensor approach
- `log_emit` layout `[T*S]` (pre-extracted per timestep) was non-obvious — required reading `hmm_viterbi_f64.wgsl` shader source
- Cross-spring provenance tracking reveals rich bidirectional flow: innovations from any spring benefit all through barraCuda absorption

**Key Results**:
- **80/80** `validate_barracuda_s121_rewire` PASS (SimpleMlp + HMM)
- **28/28** `bench_cross_spring_modern` PASS (5-spring provenance)
- **46** total upstream rewires (up from 44)
- **~300 LOC** local MLP code eliminated
- **0** clippy warnings, **869/869** lib tests, **212/212** validate\_all
- V81 handoff crafted

**Status**: COMPLETE

---

## 089 — wgpu 28 Migration + BarraCUDA v0.3.3 Sync (Session 125)

**Date**: March 5, 2026
**Hardware**: RTX 4070 + TITAN V
**Session**: 125

**Objective**: Synchronize with upstream BarraCUDA v0.3.3 and ToadStool S94b, absorbing the wgpu 22→28 migration.

**Method**:
1. Bumped `wgpu` from 22 to 28, `tokio` to 1.49 in both `Cargo.toml` and `metalForge/forge/Cargo.toml`
2. Migrated 66 wgpu API call sites: `Maintain::Wait` → `PollType::Wait`, `push_constant_ranges` → `immediate_size`, `entry_point` → `Option`, `set_bind_group` → `Option`, `Instance::new(&desc)`, async `enumerate_adapters`, `DeviceDescriptor` new fields
3. Removed `Arc` wrappers on `Device`/`Queue` (wgpu 28 internal refcount), removed `unidirectional` feature
4. Added `pollster = "0.4"` to metalForge for sync async bridging
5. Resolved clippy unfulfilled `#[expect]` attributes (lints changed between Rust versions)

**Findings**:
- 12 GPU Tensor-based tests SIGSEGV — upstream BarraCUDA/wgpu 28 runtime issue on llvmpipe
- Non-GPU tests unaffected; issue confirmed by running barracuda's own tests directly
- wgpu 28 `DeviceDescriptor` now requires `experimental_features` and `trace` fields

**Key Results**:
- **871/883** lib tests pass (12 upstream GPU SIGSEGV)
- **218/218** validate\_all
- **0** clippy warnings, **0** doc warnings
- V83 handoff crafted

**Status**: COMPLETE

---

## 090 — Cross-Spring Fused Op Absorption (Session 126)

**Date**: March 5, 2026
**Hardware**: RTX 4070 + TITAN V
**Session**: 126

**Objective**: Absorb new BarraCUDA v0.3.3 fused operations and create cross-spring provenance benchmarks.

**Method**:
1. Upgraded `variance_gpu` from `VarianceReduceF64` to `VarianceF64` (fused single-pass Welford WGSL)
2. Added `mean_variance_gpu` (fused mean+variance), `correlation_full_gpu` (CorrelationResult), `correlation_matrix_gpu` (n×p → p×p Pearson)
3. Created `validate_toadstool_s94b_wgpu28.rs` — validates wgpu 28 API + fused ops
4. Created `bench_cross_spring_evolution.rs` — benchmarks 13 cross-spring evolved ops with provenance tracking
5. Added 3 new lib tests for fused operations

**Findings**:
- CorrelationResult from single dispatch: mean_x, mean_y, var_x, var_y, pearson_r — massive host round-trip reduction
- Cross-spring provenance: hotSpring (Welford, logsumexp, eigensolve), wetSpring (Shannon, diversity, correlation), neuralSpring (chi-squared, KL, pairwise L2), airSpring/groundSpring (matrix correlation)

**Key Results**:
- **883** lib tests (871 pass, 12 upstream GPU SIGSEGV)
- **240** binaries, **218/218** validate\_all
- **0** clippy, **0** doc warnings
- V84 handoff crafted

**Status**: COMPLETE

---

## 091 — Paper 026 Full-Tier Validation + Baseline Closure (Session 127)

**Date**: March 5, 2026
**Hardware**: RTX 4070 + TITAN V
**Session**: 127

**Objective**: Close the last validation gap — promote Paper 026 (Chuna LSTM glucose prediction) to all 4 cross-cutting validation tiers.

**Method**:
1. Created `bench_glucose_lstm.py` — Python LSTM reservoir + autocorrelation micro-benchmark
2. Added 15th domain (LSTM glucose) to `validate_barracuda_cpu_bench` — Rust LSTM reservoir + autocorrelation vs Python timing
3. Extended `generate_cpu_references.py` with `gen_glucose_lstm()` — autocorrelation + R² reference data
4. Added 10th kernel (glucose_lstm) to `validate_cpu_math_parity` — cross-language parity for autocorrelation + R²
5. Added 13th domain (LSTM glucose) to `validate_gpu_pure_workload_all` — GPU Tensor matmul gate projection
6. Added 55th check (glucose variance + pearson) to `validate_barracuda_dispatch_parity` — CGM-scale data
7. Added Paper 026 to `run_all_baselines.sh` — all 26 papers in unified baseline runner
8. Added `GPU_LSTM_GLUCOSE_F32` tolerance (0.05) to centralized registry

**Findings**:
- LSTM per-step Tensor matmul gate projection accumulates f32 rounding through sigmoid/tanh transcendentals — 0.05 tolerance adequate for 12-step chain
- Autocorrelation and R² are CPU-only; fused LSTM cell WGSL shader is a natural ToadStool streaming candidate

**Key Results**:
- **15** CPU benchmark domains (was 14)
- **10** CPU parity kernels (was 9)
- **13** GPU pure-workload domains (was 12)
- **55** dispatch parity checks (was 53)
- **218/218** validate\_all, **0** clippy, **0** doc warnings
- V87 handoff crafted

**Status**: COMPLETE

---

## Experiment 092 — Session 134: Deep Debt Resolution

**Date**: 2026-03-09
**Session**: S134

### Summary

Deep code quality audit and debt resolution:
- Consolidated 7 duplicate activation functions (sigmoid, gelu, relu, softmax) 
  into `primitives.rs` with 9 new tests (957 → 966 lib tests)
- Promoted 16+ inline tolerance literals to 5 new named constants in `tolerances/`
  (150+ total named tolerances in registry)
- Fixed 6 clippy pedantic errors, achieved zero clippy with `--pedantic --nursery`
- Added provenance triplets to 5 validation binary docblocks
- Made coralReef namespace discovery capability-based via `BIOMEOS_NAMESPACES` env
- Line coverage: 91.66% (above 90% target)
- All builds green: `cargo fmt`, `cargo clippy --pedantic --nursery`, `cargo doc`, 966 tests PASS

### Key Metrics

| Metric | Before | After |
|--------|--------|-------|
| Lib tests | 957 | 966 |
| Clippy pedantic | 6 errors | 0 errors |
| Named tolerances | 145 | 150+ |
| Line coverage | ~90% | 91.66% |
| Inline activation duplicates | 14 | 0 |

---

## Experiment 093 — Session 136: Deep Audit + Evolution

**Date**: 2026-03-10
**Session**: S136

### Summary

`PetalTonguePushClient::headless()` eliminates socket hardcoding. `Gpu::read_buffer_u32`
wired to upstream parity. `validate_gpu_pure_workload_all` refactored (976→940 LOC, raw wgpu
eliminated). Industry GPU parity gap documented in `specs/BENCHMARK_ANALYSIS.md`.
Kokkos/Polybench/cuBLAS gap formally requested in V92 handoff. All casts audited.
968 lib tests (+2 headless client).

---

## Experiment 094 — Session 137: Upstream Rewire + Deep Debt

**Date**: 2026-03-10
**Session**: S137

### Summary

Reviewed 27+ Mar 8–9 wateringHole handoffs. Hardcoded `256` → `WORKGROUP_SIZE_1D`
(library+forge, 15 sites). 7 WGSL shader absorption statuses updated. toadStool S139
`pipeline_graph` absorption acknowledged. `gpu_or_exit()` async helper eliminates GPU init
boilerplate (~75 binaries). Duplicate `max_abs_diff` in `validate_gpu_promotion` eliminated.
Full audit: zero unsafe, zero TODOs, zero mocks, all files < 800 LOC. 968 lib + 71 forge tests.

---

## Experiment 095 — Session 138: Industry Gap Closure

**Date**: 2026-03-10
**Session**: S138

### Summary

Streaming I/O parsers for bioinformatics: FASTA (16 tests), FASTQ (13 tests), VCF (10 tests) —
O(record_size) memory. CPU-reference BLAST-like search pipeline: `search/kmer_index` (k-mer
seed index), `search/seed_extend` (ungapped extension + Smith-Waterman scoring, 19 tests).
`bench_kokkos_parity` GPU benchmark harness (9 ops × production scale). New specs:
`INDUSTRY_TOOL_GAP_ANALYSIS.md`, `BLAST_LIKE_SEARCH_SCOPE.md`, `MSA_PIPELINE_SCOPE.md`.

### Key Metrics

| Metric | Value |
|--------|-------|
| Streaming parser tests | 39 (16 FASTA + 13 FASTQ + 10 VCF) |
| Search pipeline tests | 19 |
| Kokkos benchmark ops | 9 |
| Lib tests | 968 |

---

## Experiment 096 — Session 139: Visualization Evolution + Deep Debt

**Date**: 2026-03-10
**Session**: S139

### Summary

4 new petalTongue scenario builders: search results (runs BLAST pipeline, visualizes alignment
scores), streaming I/O quality (runs parsers, shows quality distributions), Kokkos GPU parity
(timing comparison heatmap), industry coverage (tool status overview). `full_study()` expanded
12→16 tracks. New binary `neuralspring_ecosystem_dashboard` renders all tracks + streams live
gauges. Deep debt: `config.rs` centralizes primal identity, env var names, petalTongue config.
`LINE_BUF_CAPACITY`/`VCF_LINE_BUF_CAPACITY` replace magic numbers. `StreamSession::BACKPRESSURE_THRESHOLD`
named constant. `db_encoded.clone()` eliminated via reordering. Hardcoded strings replaced with
config constants across ipc_push, gpu, validation/env modules.

### Key Metrics

| Metric | Before | After |
|--------|--------|-------|
| Lib tests | 968 | 1048 |
| Scenario tracks | 12 | 16 |
| Binaries | 232 | 233 |
| Hardcoded env var strings | 6+ | 0 |
| Hardcoded primal names | 3+ | 0 |

---

## Experiment 097 — Session 143: Digester×Anderson Coupling (Extension P17)

**Date**: 2026-03-10
**Session**: S143

### Summary

First novel composition experiment. Composes ESN digester prediction (Paper 027)
with Anderson localization analysis (Paper 023) to show that disorder in
operational parameters correlates with prediction degradation. When process
conditions are disordered (high W), the ESN reservoir enters a localized regime
and prediction accuracy drops. R(W, accuracy) ≈ -0.87.

### Key Metrics

| Metric | Value |
|--------|-------|
| Python checks | 17/17 PASS |
| Rust CPU checks | 55/55 PASS |
| BarraCUDA GPU checks | 22/22 PASS |
| New Rust module | `digester_anderson.rs` |
| New control | `control/digester_anderson/` |

---

## Experiment 098 — Session 143: Isomorphic Reservoir Ensemble (Extension P18)

**Date**: 2026-03-10
**Session**: S143

### Summary

Composes ESN (digester), LSTM (glucose prediction), and LSTM (weather
forecasting) to demonstrate spectral universality. All three recurrent
architectures from unrelated domains produce weight matrices with nearly
identical spectral profiles: effective dimension CV = 0.003, mean IPR CV = 0.003,
level spacing ratios in [0.48, 0.50] (Wigner-like). Strongest validation of the
isomorphic thesis: the same spectral DNA appears across domains.

### Key Metrics

| Metric | Value |
|--------|-------|
| Python checks | 17/17 PASS |
| Rust CPU checks | 35/35 PASS |
| BarraCUDA GPU checks | 13/13 PASS |
| New Rust module | `isomorphic_reservoir.rs` |
| New control | `control/isomorphic_reservoir/` |

---

## Experiment 099 — Session 143: WDM Ensemble Quorum Sensing (Axis 2)

**Date**: 2026-03-10
**Session**: S143

### Summary

Treats an ensemble of WDM surrogates as a "quorum" where disagreement (variance
in predictions) maps to Anderson disorder. The disorder drives a Snowdrift game
where cooperation depends on the perceived environment: low-disorder conditions
(agreement among surrogates) promote cooperation, high-disorder conditions promote
defection. Demonstrates surrogate ensemble → physics → game theory composition.

### Key Metrics

| Metric | Value |
|--------|-------|
| Python checks | 11/11 PASS |
| Rust CPU checks | 81/81 PASS |
| BarraCUDA GPU checks | 7/7 PASS |
| New Rust module | `wdm_ensemble_qs.rs` |
| New control | `control/wdm_ensemble_qs/` |

---

## Experiment 100 — Session 143: HMM Introgression on NN Layers (Axis 2)

**Date**: 2026-03-10
**Session**: S143

### Summary

Applies the PhyloNet-HMM introgression detection algorithm (originally for
genomic analysis) to detect anomalous layers in neural network weight matrices.
Treats NN layers as "genomic loci" and weight statistics as observations. Achieves
TPR = 0.97, FPR = 0, positive LLR (2-state model is better fit than null). A
direct demonstration of the isomorphic thesis at the algorithm level: a genomics
tool works for neural network diagnostics without modification.

### Key Metrics

| Metric | Value |
|--------|-------|
| Python checks | 11/11 PASS |
| Rust CPU checks | 15/15 PASS |
| BarraCUDA GPU checks | 6/6 PASS |
| New Rust module | `introgression_nn.rs` |
| New control | `control/introgression_nn/` |

---

## Experiment 101 — Session 143: Attention Anderson Spectral (Axis 2)

**Date**: 2026-03-10
**Session**: S143

### Summary

Investigates Anderson localization properties in self-attention weight matrices.
Generates synthetic attention matrices with controllable "quality" (sharpness)
and analyzes their spectral properties. Higher-quality attention has lower IPR
(more delocalized eigenstates — information distributed across all positions),
while lower-quality attention localizes. Correlates quality ↔ entropy ↔ IPR ↔
participation number ↔ localization length.

### Key Metrics

| Metric | Value |
|--------|-------|
| Python checks | 10/10 PASS |
| Rust CPU checks | 34/34 PASS |
| BarraCUDA GPU checks | 6/6 PASS |
| New Rust module | `attention_anderson.rs` |
| New control | `control/attention_anderson/` |

---

---

## Experiment 102 — Session 144: petalTongue Composition Visualization + NUCLEUS Pipeline

**Date**: 2026-03-10
**Session**: S144

### Summary

Makes the 5 novel composition experiments (Exp 097–101) visually accessible via
petalTongue. Each experiment gets a dedicated scenario builder that calls real
neuralSpring computation and packages results as typed `DataChannel` payloads.
A `composition_study()` combiner merges all 5 into a single graph with
cross-experiment edges highlighting shared Anderson physics, spectral analysis,
and NN–universality connections. The `full_study()` combiner grows from 16 to
21 tracks with cross-track edges connecting composition experiments to their
foundation tracks.

On the biomeOS/NUCLEUS side, a `composition_pipeline()` DAG in metalForge
defines a 6-stage execution graph (eigensolve → digester_anderson →
isomorphic_reservoir / wdm_ensemble_qs / introgression_nn → attention_anderson).
The `nucleus_pipeline.rs` module implements the Tower→Node→Nest dispatch
pattern: Tower resolves capability strings to local functions, Node executes
with real computation, Nest records substrate/timing provenance.

### Key Metrics

| Metric | Value |
|--------|-------|
| New scenario builders | 5 (digester_anderson, isomorphic_reservoir, wdm_ensemble_qs, introgression_nn, attention_anderson) |
| New Rust module | `nucleus_pipeline.rs` |
| New metalForge pipeline | `composition_pipeline()` (6 stages, 6 edges) |
| New tests | 27 (18 visualization + 9 nucleus pipeline) |
| Lib tests | 1085 → 1112 |
| Forge tests | 71 → 73 |
| Modules | 46 → 47 |
| Clippy | 0 |

---

## Session 145 — barraCuda v0.3.5 Sync, Workload Rewires, NUCLEUS GPU Dispatch, GPU Experiments

**Date**: 2026-03-11
**Session**: S145

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | barraCuda v0.3.5 sync: ESNConfig SGD fields, ReduceScalarPipeline f64 fix, BatchedComputeDispatch |
| **Phase 2** | 5 workload rewires (chi², KL, HMM backward, HMM Viterbi, pairwise L2 matrix) — absorbed 20→25, local 6→1 |
| **Phase 3** | NUCLEUS pipeline GPU dispatch evolution: eigensolve and attention_anderson via Dispatcher, mixed-substrate routing |
| **Phase 4** | 4 GPU experiments (Exp 103–106): GPU-accelerated eigensolve pipeline, batched spectral analysis, sovereign compile validation, mixed-hardware composition pipeline |
| **Upstream** | toadStool S146, coralReef Iter 33 |

### Key Metrics

| Metric | Value |
|--------|-------|
| Lib tests | 1112 → 1115 |
| Binaries | 254 → 258 |
| Absorbed workloads | 20 → 25 |
| Local workloads | 6 → 1 |

---

## Session 146 — Industry GPU Parity Benchmarks + Deep Audit + Doc Evolution

**Date**: 2026-03-12
**Session**: S146

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | Deep audit: provenance accuracy, tolerance tightening, visualization refactor, Clippy pedantic clean |
| **Phase 2** | Industry GPU benchmark validators: 4 Python control scripts (cuBLAS, cuDNN, cuFFT, FlashAttention) + 1 Rust binary |
| **Phase 3** | Doc evolution: root docs, CHANGELOG, experiments journal, wateringHole handoff, whitePaper/baseCamp update |

### Key Metrics

| Metric | Value |
|--------|-------|
| Lib tests | 1115 (unchanged) |
| Binaries | 258 → 260 (+`bench_industry_gpu_parity`) |
| Industry benchmark kernels | 31 (9 GEMM + 18 cuDNN + 10 FFT + 3 MHA) |
| BarraCUDA wins vs CUDA | 9/31 kernels (FFT + GEMM at select scales) |

### Industry GPU Parity Results (RTX 4070, Vulkan vs CUDA)

| Category | BarraCUDA wins | Notable |
|----------|---------------|---------|
| **GEMM** | 5/6 scales | 0.16× at 2048², dispatch overhead at 512² |
| **FFT** | 4/5 scales | 0.19× at 256, WGSL butterfly beats cuFFT |
| **RFFT** | 0/5 | Structural gap (delegates to Fft1D + copy) |
| **cuDNN ops** | 0/12 | Dispatch overhead dominates small vectors |
| **MHA** | 0/3 | FlashAttention fused kernel ~30× faster |

### Exp 107 — Industry GPU Parity Benchmark

**Date**: 2026-03-12
**Hardware**: RTX 4070 (Vulkan) vs RTX 4070 (CUDA via PyTorch 2.9.0+cu128)
**Motivation**: Quantify BarraCUDA WGSL competitiveness against industry-standard CUDA libraries
**Procedure**: Python control scripts invoke PyTorch (cuBLAS/cuDNN/cuFFT) on same GPU; Rust binary runs BarraCUDA equivalents; compare timings and numerical parity
**Findings**: FFT is a genuine win (WGSL butterfly structure); GEMM competitive at most scales; cuDNN dispatch overhead gap is the primary upstream evolution target

---

## Session 152 — Deep Debt Execution: Tolerance Centralization, Capability Discovery, Shared Infrastructure

**Date**: 2026-03-15
**Session**: S152

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | Comprehensive audit of entire codebase against ecosystem standards (wateringHole), sibling springs, and all quality dimensions |
| **Phase 2** | Deep debt execution: tolerance centralization, capability-based discovery, shared validation infrastructure |
| **Phase 3** | Doc evolution: root docs, CHANGELOG, experiments journal, handoff, archive cleanup |

### Key Metrics

| Metric | Value |
|--------|-------|
| Tolerance literals centralized | 15+ (across 9 binaries) |
| New tolerance constant | `IPR_CROSS_PYTHON` (0.005, spectral category) |
| New shared helpers | `validate_tensor_binary`, `BinaryTensorInputs`, `gen_test_f64` |
| Capability-based discovery | `PrimalClient`, `CoralCompiler::discover_socket()` |
| Named constants added | `BIOMEOS_SOCKET_SUBDIR`, `PRIMAL_SOCKET_HINT`, `DISCOVERY_CAPABILITY`, `F32_SOFTMAX_SUM`, `F16_EXACT` |
| Clippy warnings fixed | 3 pre-existing `single_match` in playGround |
| Lib tests | 1115 (unchanged) |
| Forge tests | 73 (unchanged) |
| playGround tests | 61 (unchanged) |

### Exp 108 — Deep Debt Execution

**Date**: 2026-03-15
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Execute all findings from comprehensive ecosystem audit — evolve hardcoded patterns to agnostic, capability-based, and centralized idioms
**Procedure**: Systematic replacement of hardcoded tolerances, primal names, and socket paths; capability-first discovery; shared validation helpers; doc/handoff evolution
**Findings**: The codebase was already in excellent shape (A overall). Execution focused on refinement: single-source-of-truth for tolerances, self-knowledge-only discovery, and reusable validation patterns. The `#[allow(clippy::wildcard_imports)]` in `tolerances/registry.rs` is correct — the lint doesn't fire in this configuration, so `#[expect]` produces an unfulfilled warning. Python-vs-barraCuda-CPU benchmarks exist but route through direct Rust calls, not barraCuda dispatch. Kokkos parity data is placeholder — needs real Kokkos-CUDA runs on matching hardware.

### Benchmark Gap Analysis

| Category | Status | Gap |
|----------|--------|-----|
| Python vs Rust CPU | 20 `bench_*.py`, 178.5× geomean | No dedicated barraCuda-dispatch-routed CPU benchmark |
| Industry GPU parity | cuBLAS/cuDNN/cuFFT/FlashAttention | Complete (S146) |
| Kokkos GPU parity | 9 ops scaffolded | Placeholder data; needs real Kokkos-CUDA runs |
| TensorSession fused | playGround only (7–45× speedup) | Main library uses per-op dispatch |

---

## Session 154 — Niche Deployment Architecture + Cross-Spring Absorption

**Date**: 2026-03-15
**Session**: S154

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | Cross-spring review: pulled 6 springs + 7 primals, reviewed latest handoffs and evolution status |
| **Phase 2** | Niche deployment: `src/niche.rs` (airSpring pattern), `graphs/neuralspring_deploy.toml` (groundSpring pattern) |
| **Phase 3** | Hardcoding elimination: 5-tier socket resolution, 3 name hint constants, zero inline primal names |
| **Phase 4** | Doc evolution: V105 handoff, all root docs updated, baseCamp + experiments journal |

### Key Metrics

| Metric | Value |
|--------|-------|
| Niche capabilities | 22 (science + provenance + cross-primal + compute) |
| Deploy graph phases | 5 (Tower → ToadStool/NestGate → neuralSpring → health → provenance) |
| Hardcoded primal names eliminated | 4 (biomeOS.sock, toadstool, coralreef, squirrel) |
| Config constants added | 6 (BIOMEOS_*, *_NAME_HINT) |
| New tests (niche module) | 7 |
| Cross-spring patterns absorbed | 5 (airSpring niche.rs, groundSpring deploy graph, wetSpring tolerance naming, hotSpring sovereign dispatch, healthSpring tissue context) |
| Lib tests | 1126 (+7 niche) |
| Total tests | 1297 |

### Exp 110 — Niche Deployment Architecture

**Date**: 2026-03-15
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Implement biomeOS BYOB niche deployment (Steps 1–4 of 7) following airSpring/groundSpring patterns identified during cross-spring review
**Procedure**: Created `src/niche.rs` with self-knowledge (capabilities, dependencies, costs, semantic mappings). Created `graphs/neuralspring_deploy.toml` with 5-phase capability-based deployment. Evolved hardcoded primal names and socket paths to centralized config constants with runtime discovery.
**Findings**: The deploy graph pattern from groundSpring translates directly — `by_capability` resolution for all primal dependencies with `fallback = "skip"` for optional dependencies (ToadStool, NestGate). The airSpring `niche.rs` pattern provides clean separation between capability advertising and science logic. Remaining niche deployment steps (5–7: provenance trio, cross-spring time series, workflow graphs) need IPC wiring to the provenance primals.

---

