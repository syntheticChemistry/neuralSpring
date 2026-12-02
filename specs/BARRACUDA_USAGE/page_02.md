# BARRACUDA USAGE — page 2 of 2

## Session 68 — Deep Debt Audit: BarraCUDA Integration Health

### Audit Findings

Full barracuda usage sweep across 60+ files, ~90 import sites:

- **~25+ barracuda submodules** actively consumed (device, tensor, ops::bio, ops::mha,
  ops::linalg, ops::fft, ops::fused_map_reduce_f64, ops::variance_reduce_f64,
  ops::correlation_f64_wgsl, ops::logsumexp, ops::rk_stage, stats, special,
  spectral, dispatch, pipeline, staging, numerical, linalg::graph, unified_hardware,
  nn::simple_mlp, esn_v2)
- **Zero barracuda-related TODO/FIXME** in src/
- **Zero duplicate math** — all identified overlaps are intentional:
  - `cpu_fallback::variance` uses population (÷N) vs barracuda sample (÷(N-1))
  - `primitives.rs` kept as independent CPU reference for validation independence
  - `spectrum_chi_squared` derives expected from fractions (variant API, not duplicate)
- **GPU test serialization**: Added crate-level `test_gpu_lock` and shared `Gpu`
  instance to prevent wgpu device contention — pattern recommended for upstream

### Quality Gates (Session 68)

| Gate | Result |
|------|--------|
| `cargo fmt --all -- --check` | **PASS** |
| `cargo clippy --all-targets -D warnings` | **0 warnings** |
| `cargo test --lib` | **604/604 PASS** |
| `cargo test --test integration` | **9/9 PASS** |
| `cargo doc --no-deps` | **0 warnings** |
| `cargo llvm-cov --lib` | **90.43% line coverage** |
| Named tolerances | **104+** |
| Ad-hoc magic numbers | **0** |

---

## Session 69 — Validator Shader Rewiring + Cross-Spring Benchmarks

### Shader Source Rewiring

6 validator binaries rewired from local `include_str!` to upstream barracuda shader
constants. Same shader content, but source-of-truth now lives in barracuda:

| Validator | Old | New |
|-----------|-----|-----|
| `validate_gpu_rk4` | `include_str!("metalForge/shaders/rk4_parallel.wgsl")` | `barracuda::ops::rk_stage::WGSL_RK4_PARALLEL` |
| `validate_gpu_rk45` | `include_str!(rk45_adaptive.wgsl)` | `barracuda::ops::rk45_adaptive::WGSL_RK45_ADAPTIVE` |
| `validate_gpu_stateful_pipeline` | `include_str!(rk4_parallel.wgsl)` | `barracuda::ops::rk_stage::WGSL_RK4_PARALLEL` |
| `validate_gpu_pure_workload` | `include_str!(batch_fitness_eval.wgsl)` | `barracuda::ops::bio::batch_fitness::WGSL_BATCH_FITNESS_EVAL` |
| `validate_gpu_logsumexp` | `include_str!(logsumexp_reduce.wgsl)` | `barracuda::ops::logsumexp::LogSumExp::WGSL_LOGSUMEXP_REDUCE` |
| `validate_gpu_pipeline_swarm` | `include_str!(swarm_nn_scores.wgsl)` | `barracuda::ops::bio::swarm_nn::WGSL_SWARM_NN_SCORES` |

### Remaining Local Shaders

| File | Shader | Reason |
|------|--------|--------|
| `validate_gpu_pure_workload.rs` | `mean_reduce.wgsl` | No public upstream `WGSL_MEAN_REDUCE` constant |
| `validate_mha_gpu.rs` | `head_split.wgsl`, `head_concat.wgsl` | No upstream equivalent |
| `bench_upstream_vs_local.rs` | 10 shaders | Intentional: benchmarks local vs upstream dispatch |

### Upstream vs Local Benchmark (RTX 4070, --release)

| Kernel | Origin | Local (µs) | Upstream (µs) | Overhead |
|--------|--------|-----------|--------------|----------|
| BatchFitness 10k×32 | nS 011-015 | 1,840 | 2,060 | 12% ~ |
| Hamming 200×500 | nS 017 | 1,807 | 1,947 | 8% ≈ |
| Jaccard 100×500 | nS 024 | 1,972 | 1,849 | −6% ≈ |
| LocusVariance 50×500 | nS 025 | 2,035 | 2,043 | <1% ≈ |
| SpatialPayoff 256² | nS 019 | 1,903 | 1,890 | −1% ≈ |
| BatchIPR 1k×256 | nS 022-023 | 1,909 | 2,301 | 21% ~ |
| HillGate 100² | nS 021 | 2,101 | 2,003 | −5% ≈ |
| MultiObjFitness 5k×4 | nS 014 | 1,978 | 1,943 | −2% ≈ |
| PairwiseL2 200×50 | nS 012 | 2,031 | 1,940 | −4% ≈ |
| SwarmNN 500×20 | nS 015 | 1,990 | 1,999 | <1% ≈ |

### BarraCUDA Consumption Summary (S109)

| Category | Count |
|----------|-------|
| Barracuda submodules consumed | ~25+ |
| Barracuda functions imported | ~60+ |
| Functions rewired to upstream | 44 |
| Validator shader sources rewired | 6 |
| Upstream GPU typed ops validated | 18+ bio + f64 HMM + Gillespie + wetSpring trio + chi² |
| Total barracuda import sites | ~90 across 60+ files |
| Upstream API coverage | 117+ APIs exercised |

---

## Session 73 — Cross-Spring Rewiring (February 26, 2026)

### 4 New Upstream Tensor API + Bio Rewires

| API | Where Used | Purpose |
|-----|------------|---------|
| `Tensor::argmax_dim(0)` | `gpu_ops/bio.rs::hmm_viterbi_step_gpu` | Viterbi psi extraction — replaces CPU argmax loop over readback scores. Available since `ToadStool` S60 (commit `0c998992`). |
| `Tensor::softmax_dim(1)` | `gpu_dispatch/dispatch_ops.rs::Dispatcher::softmax_row_wise` | Row-wise softmax for attention/PGM transition matrices. Available since `ToadStool` S60. |
| `barracuda::ops::bio::fst_variance_decomposition` | `meta_population::fst_single_locus`, `pairwise_fst_full` | Weir-Cockerham single-locus decomposition for full F-statistics (θ, f_is, f_it). From wetSpring S53 population genetics. |

### Cross-Spring Evolution Validator

| Gate | Before S73 | After S73 |
|------|------------|-----------|
| `validate_cross_spring_evolution` | 22/22 PASS | **39/39 PASS** |

## Session 74 — Pure GPU All-Domains + Cross-System Dispatch (February 26, 2026)

### New Binaries

| Binary | Type | Result | BarraCUDA Usage |
|--------|------|--------|-----------------|
| `validate_gpu_pure_workload_all` | Validation | 10/10 PASS | 9 typed GPU ops: `BatchFitnessGpu`, `MultiObjFitnessGpu`, `HmmBatchForwardF64`, `SpatialPayoffGpu`, `BatchIprGpu`, `PairwiseHammingGpu`, `PairwiseL2Gpu`, `PairwiseJaccardGpu`, `LocusVarianceGpu` |
| `validate_cross_system_dispatch` | Validation | 46/46 PASS | `VarianceReduceF64`, `CorrelationF64`, `shannon_entropy_gpu` via mixed dispatch; `Dispatcher::mixed_dispatch()` with metalForge cost model |
| `bench_evolution_tiers` | Benchmark | 8 domains | CPU vs GPU portability: HMM, fitness, Hamming, L2, Jaccard, spatial, Hill, commutator |

### Key Findings

- **f32/f64 type boundary**: f64 for HMM/fitness/locus variance (log-space accumulation); f32 for IPR/L2/Hamming/Jaccard/spatial (GPU shader precision sufficient)
- **Pre-normalization**: `BatchIprGpu` requires unit-norm eigenvectors
- **Upper-triangle output**: `PairwiseJaccardGpu` returns flat upper triangle
- **GPU dispatch overhead**: ~186µs per `queue.submit()` (structural floor)
- **CPU→GPU crossover**: ~1946µs compute (below this, CPU is faster)

### Validation

| Gate | Result |
|------|--------|
| `validate_all` | **150/150 PASS** |
| `validate_gpu_pure_workload_all` | **10/10 PASS** |
| `validate_cross_system_dispatch` | **46/46 PASS** |
| `validate_cross_spring_evolution` | **52/52 PASS** |
| `bench_cross_spring_evolution` | **28/28 PASS** |
| `cargo test --lib` | 604 PASS |
| `cargo test -p neural-spring-forge --lib` | 43 PASS |

---

## Session 80 — Comprehensive Debt Audit (February 26, 2026)

### Audit Results

Full barracuda usage audit confirmed: 25+ submodules consumed, 205 files with barracuda imports,
zero duplicate math. Every barracuda primitive that exists is used where applicable.

### Changes

| Change | BarraCUDA Impact |
|--------|-----------------|
| 4 inline `1e-30` → `tolerances::LOG_ZERO_GUARD` | Guards in `gpu_ops/reduction.rs`, `gpu_ops/population.rs`, `wdm_surrogate.rs` now use centralized constant |
| `validate_tensor_unary` + `validate_tensor_reduction` | Shared helpers extracted to `validation.rs` — generalizes tensor validation pattern |
| `validate_barracuda_wdm_eos.rs` evolution | 16 `unwrap()` → `Result<Vec<f32>, String>` via `gpu_mlp_forward` helper |
| `validate_barracuda_tensor.rs` refactoring | 966 → 911 lines via shared validation helpers |
| Coverage expansion | `wdm_surrogate.rs` 43→98%, `basecamp.rs` 49→91% (604 lib tests total) |

### Identified Gaps for `BarraCUDA`

| # | Gap | Priority |
|---|-----|----------|
| 1 | `barracuda::nn::SimpleMLP` (JSON weight loading + forward pass) | High |
| 2 | `validate_tensor_unary` / `validate_tensor_reduction` in `barracuda::validation` | Medium |
| 3 | ~~`variance(data, ddof)`~~ — population vs sample in one API | **CLOSED** (`ToadStool` S66: `variance_ddof(data, ddof)`) |
| 4 | `harness.check_abs_result()` — Result-aware validation check | Low |

### Validation

| Gate | Result |
|------|--------|
| `cargo test --lib` | **604 PASS** |
| `cargo test -p neural-spring-forge --lib` | **43 PASS** |
| Coverage | **93.5%** (target 90%) |
| Inline magic numbers | **0** |
| `unwrap()` in non-test | **0** |

---

### Session 81: Deep Debt Evolution

| Change | Detail |
|--------|--------|
| `spectral_entropy` → `barracuda::stats::shannon_from_frequencies` | 39th function rewire. Last duplicate math eliminated |
| 25 new named tolerances | `tolerances/{mod,gpu}.rs` — spectral, population genetics, game theory, quantization, hardware |
| 21 validation binaries updated | ~50 inline magic numbers → named constants |
| Cross-platform probe | `metalForge/forge/src/probe.rs` Linux-gated |
| PyTorch seeding | 7 scripts fully deterministic |

### Validation

| Gate | Result |
|------|--------|
| `cargo test --lib` | **604 PASS** |
| `cargo test -p neural-spring-forge --lib` | **43 PASS** |
| Coverage | **93.5%** (target 90%) |
| Named tolerances | **129+** (was 107+) |
| Inline magic numbers | **0** |
| `unwrap()` in non-test | **0** |
| Duplicate math | **0** |

---

### Session 82: Titan V Pure Rust Pipeline Validation

| Change | BarraCUDA Impact |
|--------|-----------------|
| `batched_eigh_nak_optimized_f64.wgsl` fix | `fma(f64)` → `a * b + c`; Sovereign Compiler re-fuses at IR level |
| Explicit f64 float literals | `select()` + division contexts typed for f64 compatibility |
| Full Titan V sweep | 33 binaries, **384/384 GPU checks PASS** on NVK GV100 (Volta SM70) |
| RTX 4070 regression | Zero regressions after shader fix |

### Findings

- naga rejects `fma()` for f64 operands (WGSL spec: f32/f16 only). Sovereign Compiler bridges gap via IR-level FMA fusion
- Titan V full-rate FP64 (1:2 ratio) confirmed working for all scientific compute shaders
- NVK pipeline cache compilation ~145s on first run; instant via `wgpu::PipelineCache` thereafter

### Validation

| Gate | Result |
|------|--------|
| `cargo test --lib` | **604 PASS** |
| Titan V GPU checks | **384/384 PASS** |
| RTX 4070 regression | **0 regressions** |

---

### Session 83: `ToadStool` S68 Universal Precision Sync

`ToadStool` evolved from `17932267` (S65) to `1dd7e338` (S70+++) — 22 commits. The
S70+++ precision evolution eliminated all f32-only shaders, converting 700 WGSL
shaders to f64 canonical with runtime downcast via `LazyLock<String>`.

| Change | BarraCUDA Impact |
|--------|-----------------|
| 3 shader constants privatized | `WGSL_PAIRWISE_JACCARD`, `WGSL_SPATIAL_PAYOFF`, `WGSL_PAIRWISE_HAMMING` → local copies |
| `WGSL_LOCUS_VARIANCE` removed | Switched to `WGSL_LOCUS_VARIANCE_F64` (new f64 pub const) |
| `rk4_parallel.wgsl` → `rk4_parallel_f64.wgsl` | f64 requires polyfill injection; local f32 copy retained |
| `WGSL_BATCH_IPR` type change | `pub const &str` → `pub static LazyLock<String>`; local copy |
| `WGSL_SWARM_NN_SCORES` privatized | Rewired to `forge::shaders::SWARM_NN_SCORES` (local copy) |
| `LogSumExp::WGSL_LOGSUMEXP_REDUCE` renamed | Rewired to `forge::shaders::LOGSUMEXP_REDUCE` (local copy) |
| `variance_ddof(data, ddof)` upstream | Gap #3 closed — population vs sample in single API |

### New `BarraCUDA` S66–S70+++ APIs Available

| API | Status |
|-----|--------|
| `stats::mae` | Already rewired (S75) |
| `stats::hill`, `stats::monod` | Already rewired (S75) |
| `stats::spearman_correlation` | Already used (S79) |
| `stats::regression::fit_linear` | Already used (S79) |
| `stats::regression::{fit_quadratic, fit_exponential, fit_logarithmic}` | Available, not needed |
| `stats::hydrology::*` | Available, not needed |
| `stats::moving_window_f64::*` | Available, not needed |
| `stats::bootstrap::rawr_mean` | Available, not needed |
| `barracuda::validation::ValidationHarness` | Upstream absorbed from neuralSpring; keeping local for resilience |

### Validation

| Gate | Result |
|------|--------|
| `cargo test --lib` | **604 PASS** |
| `cargo test -p neural-spring-forge --lib` | **43 PASS** |
| `cargo clippy --all-targets -D warnings` | **0 warnings** |
| `validate_all` | **150/150 PASS** |
| `validate_basecamp_gpu` | **14/14 PASS** |
| `validate_gpu_rk4` | **8/8 PASS** |
| `validate_gpu_logsumexp` | **5/5 PASS** |
| `validate_gpu_pipeline_swarm` | **5/5 PASS** |

---

### Session 84–85: Cross-Spring Benchmark + Doc Sweep

**bench_cross_spring_evolution** extended with 5 modern S70+++ APIs: `fit_quadratic`,
`fit_exponential`, `fit_all`, `spearman_correlation`, `rawr_mean` — all benchmarked
with five-spring provenance (hotSpring/wetSpring/neuralSpring/airSpring/groundSpring).
GPU Dispatcher provenance benchmarks added: variance 10.4ms, pearson 9.2ms, shannon
4.5ms, matmul 200×200 2.5ms (all N=50,000).

**Known anomaly — Hamming 20.85× regression**: `bench_upstream_vs_local` shows
`PairwiseHammingGpu` 200×500 at 50,060µs upstream vs 2,401µs local (20.85× slower).
Cause: upstream f64 path on small sizes vs local f32. Investigation target for
`ToadStool` — consider size-based f32/f64 routing or public f32 constant.

**Session 85 doc sweep**: All stale validation counts updated (580→604, 163→166,
107→129+ tolerances, V43→V48 refs). baseCamp sub-theses updated through S85.
CROSS_SPRING_SHADER_LINEAGE expanded to five-spring model.

---

## Session 109 — Deep Debt Resolution (March 2, 2026)

### New Since Previous Update

| Change | Detail |
|--------|--------|
| **Tolerances** | `tolerances` module documents precision expectations for `barracuda::ops::bio::fst_variance_decomposition` (FST_IDENTICAL_POP_TOL, FST_ESTIMATOR_AGREEMENT, GPU_FST_PAIRWISE_F32) |
| **Dispatcher** | Exposes `fp64_strategy()`, `needs_pow_workaround()`, `bandwidth_tier()`, `check_allocation_safe()` — all delegate to `GpuDriverProfile` / `BandwidthTier` |
| **Nautilus bridge** | Integration via `bingocube-nautilus` crate: `SpectralNautilusBridge` maps weight spectral features to Nautilus evolutionary reservoir; `DriftMonitor` for training observation |

### Usage summary (Session 145 — historical snapshot, March 11, 2026)

*The table below records metrics as of Session 145. For the current barraCuda pin and workspace counts, see the document header above.*

| Metric | Value |
|--------|-------|
| Barracuda submodules | ~25+ |
| Barracuda functions imported | ~60+ |
| Import sites | ~90 across 60+ files |
| Upstream rewires | 44 |
| Barracuda crate | 0.3.5 (0649cd0), 767 WGSL shaders (standalone primal) |
| Feature | `unidirectional` |
| Lib tests | 1115 |
| Binaries | 258 |
| Absorbed workloads | 25 |

---

## Session 145 — GPU Dispatch Evolution & Sovereign Compute Readiness (March 11, 2026)

### 5 Newly Rewired Workloads

| Workload | Domain | Purpose |
|----------|--------|---------|
| `FusedChiSquaredGpu` | Pangenome / stats | Chi-squared hypothesis testing |
| `FusedKlDivergenceGpu` | Stats / divergence | KL divergence |
| `hmm_backward` | HMM phylo | HMM backward pass |
| `hmm_viterbi` | HMM phylo | Viterbi decoding |
| `PairwiseL2Gpu` (matrix) | MODES novelty | Pairwise L2 distance for matrix |

### New APIs Available

| API | Purpose |
|-----|---------|
| `BatchedComputeDispatch` | Batched compute dispatch pattern |
| `ReduceScalarPipeline` f64 fix | Scalar-only readback for f64 |
| `tridiag_eigh_gpu` | Tridiagonal eigensolve on GPU |
| `GpuBackend` trait | Unified GPU backend abstraction |
| `CoralReefDevice` | Sovereign compiler device integration |

### nucleus_pipeline GPU Dispatch Evolution

`nucleus_pipeline` executor evolved to support GPU dispatch for composition DAG nodes, advancing sovereign compute readiness. GPU routing integrated with metalForge substrate selection.

---

*Historical footnote — March 11, 2026 (Session 145): 25 absorbed workloads, 258 binaries, 1115 lib tests. barraCuda v0.3.5 (0649cd0). New APIs: BatchedComputeDispatch, ReduceScalarPipeline f64, tridiag_eigh_gpu, GpuBackend, CoralReefDevice. nucleus_pipeline GPU dispatch evolution. V97 handoff.*
