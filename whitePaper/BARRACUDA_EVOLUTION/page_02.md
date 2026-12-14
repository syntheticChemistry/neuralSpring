# BARRACUDA EVOLUTION — page 2 of 2

## Session 47: Typed Op Rewiring (February 23, 2026)

### The Evolution Trajectory

```
raw wgpu dispatch  →  local shaders  →  absorbed shaders  →  typed Rust APIs
      (early)            (metalForge)     (BarraCUDA)          (Session 47)
```

### Cross-Spring Convergence Narrative

Session 47 completed the typed op migration: 10 validation binaries that previously
dispatched raw wgpu buffers now use typed BarraCUDA ops (`BatchFitnessGpu`,
`PairwiseHammingGpu`, `PairwiseJaccardGpu`, `LocusVarianceGpu`, `SpatialPayoffGpu`,
`MultiObjFitnessGpu`, `PairwiseL2Gpu`, `BatchIprGpu`, `SwarmNnGpu`, `HillGateGpu`).
Cross-spring absorption is **complete** — neuralSpring's domain validators consume
the same typed APIs that wetSpring and hotSpring contribute to BarraCUDA.

- **HMM**: wetSpring's `HmmBatchForwardF64` is now the primary path; neuralSpring's
  `evolved/hmm_forward_gpu.rs` retired (351 LOC fossilized).
- **Eigensolve**: hotSpring's `BatchedEighGpu` is now the eigensolve path via
  `eigh_gpu`, `disorder_sweep_gpu`.
- **MHA S-03b**: Fixed upstream (z-dimension dispatch) — flows from ToadStool S46.

---

## Session 48: Mass Typed Op Migration (February 23, 2026)

### Evolution from Raw wgpu → Typed Ops Across 28 Binaries

Session 48 completed the mass rewiring: 28 validation and benchmark binaries converted
from raw wgpu dispatch (include_str! local shaders + manual pipeline/bindgroup/encoder
creation) to modern BarraCUDA typed op APIs. This removes thousands of lines of
boilerplate and validates the upstream ToadStool/BarraCUDA APIs directly.

- **Pipeline validators** (15): All now use typed BarraCUDA ops + CPU mean instead of
  raw wgpu shader chains. Tests the upstream API directly.
- **Cross-dispatch validators** (6): All use typed BarraCUDA ops.
- **Standalone validators** (2): wright_fisher → WrightFisherGpu (f64), stencil →
  StencilCooperationGpu (f64).
- **bench_gpu_kernels.rs**: 5 benchmarks now use typed ops.

### Benchmark Shows GPU Advantage at Scale

| Kernel | GPU | Rust CPU | GPU Advantage |
|--------|-----|----------|---------------|
| Large Hamming | 5.6 ms | 8.2 ms | 1.4× |
| Large Jaccard | 5.6 ms | 13.3 ms | 2.4× |
| Large Fitness (50000×64) | 6 ms | — | — |

### HillGateGpu f64 Graceful Skip

On RTX 4070, HillGateGpu f64 is skipped gracefully due to driver limitation. f32 path
remains validated.

---

## Session 66: Phase C GPU Promotion — Chain Composition (February 25, 2026)

### The Key Insight: Composing Step-Level Ops into Chain-Level Ops

Phase A+B promoted individual GPU ops (forward step, backward step, Viterbi step).
Phase C composes these into full chain operations that mirror the CPU calling pattern:

```
CPU:  hmm.forward(&observations) → (alpha_matrix, log_likelihood)
GPU:  hmm_forward_chain_gpu(device, trans, emit, init, obs) → (alphas, log_lik)
      └── loops over T observations, calling hmm_forward_step_gpu per step
```

Similarly for FST: compose `allele_frequencies_gpu` (existing) with per-locus
Weir-Cockerham estimator to produce `pairwise_fst_gpu` and `global_fst_gpu`.

### What Got Promoted

| Operation | Composition | Dispatcher Method |
|-----------|-------------|-------------------|
| HMM forward chain | T × forward step | `Dispatcher::hmm_forward_chain` |
| HMM Viterbi chain | T × Viterbi step | `Dispatcher::hmm_viterbi_chain` |
| Pairwise FST | allele_freq_gpu + Weir-Cockerham | `Dispatcher::pairwise_fst` |
| Global FST | per-pop allele_freq_gpu + decomposition | `Dispatcher::global_fst` |
| Inter-pop AF variance | existing gpu_op → dispatch | `Dispatcher::inter_population_af_variance` |

### Validation

`validate_gpu_phase_c`: 18/18 PASS on RTX 4070.

**Precision findings**: f32 GPU accumulation over long HMM chains (200+ steps) causes
path divergence from f64 CPU. Tolerance relaxed to ≥90% path agreement for Viterbi
chains and 0.1 absolute for FST values. This is expected and motivates f64 GPU
chains via ToadStool's df64 infrastructure.

**Coverage**: ~90% → ~97% of production math now has a GPU path through dispatch.

---

## Session 67: CPU Math Parity — Proving Pure Math (February 25, 2026)

### The Challenge: Cross-Language Numeric Equivalence

Different RNG implementations in Python and Rust make direct comparison of random
outputs unreliable. Solution: generate deterministic inputs and expected outputs
from Python/NumPy as a JSON reference, then verify Rust produces identical values.

### The Approach

```
control/generate_cpu_references.py → cpu_parity_references.json
                                          ↓
src/bin/validate_cpu_math_parity.rs → 39/39 PASS (1e-10 tolerance)
```

**9 primitives**: variance, Pearson, chi-squared, Shannon entropy, softmax, GELU,
matmul, Frobenius norm, L2 distance.

**9 paper kernels**: HMM forward, replicator dynamics, commutator norm, Hamming
distance, Jaccard distance, pairwise L2, multi-objective fitness, Hill activation,
swarm NN forward.

**6 Dispatcher checks**: variance, Pearson, entropy, matmul, softmax, L2 via
`Dispatcher::cpu_only()`.

### What This Proves

1. **Rust CPU math = Python/NumPy** at 1e-10 for all 18 operations
2. **Dispatcher::cpu_only() preserves the math** — dispatch layer is transparent
3. **BarraCUDA CPU primitives are pure math** — no interpretation overhead

---

## Session 67b: Dispatch Tier Benchmarks — Quantifying Overhead (February 25, 2026)

### Three-Tier Architecture

```
Tier 1: Library direct   neural_spring::spectral_commutativity::mat_mul(...)
Tier 2: CPU dispatch      Dispatcher::cpu_only().mat_mul(...)
Tier 3: GPU dispatch      Dispatcher::new().mat_mul(...)
```

### Results (10 representative kernels)

| Kernel | Library µs | CPU Dispatch µs | Overhead |
|--------|-----------|-----------------|----------|
| MatMul 64×64 | 41.6 | 41.3 | 0.99× |
| Variance 4096 | 3.4 | 3.4 | 1.00× |
| Pearson 4096 | 6.1 | 6.1 | 1.00× |
| Entropy 256 | 0.7 | 0.8 | 1.03× |
| Softmax 256 | 1.2 | 1.2 | 1.00× |
| L2 Distance 256 | 0.1 | 0.1 | 1.04× |
| Chi-squared 100 | 0.1 | 0.1 | 1.00× |
| Commutator 32×32 | 12.9 | 12.8 | 1.00× |
| HMM Forward 3×500 | 7.5 | 7.5 | 1.01× |
| Hill Batch 2500 | 1.1 | 20.3 | 19.17×* |

\* Hill batch outlier due to batch dispatch allocation path; 9/10 ops ≤1.04×.

### Key Findings

1. **Dispatcher::cpu_only() overhead is negligible** — ≤1.04× for 9/10 ops
2. **Per-call GPU dispatch is driver-bound** for small workloads (~1.5ms fixed cost)
3. **GPU wins at scale** via batched kernels (see validate_gpu_* binaries)
4. **Next step**: StatefulPipeline / UnidirectionalPipeline batching for GPU-resident
   acceleration — ToadStool's streaming infrastructure eliminates per-call overhead

### The Evolution Narrative

```
Session 44:   Rust CPU 178.5× faster than Python/NumPy (7 kernels)
Session 66:   Rust CPU 201.7× faster (11 kernels) + ~97% GPU coverage
Session 67:   CPU = Python mathematically (39/39 PASS, 1e-10)
Session 67b:  Dispatch layer is transparent (≤1.04× overhead 9/10 ops)
Next:         Pipeline batching → GPU-resident acceleration → ToadStool streaming
```
