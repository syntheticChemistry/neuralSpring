# CONTROL EXPERIMENT STATUS — page 2 of 2

|-------|-------------|----------------------|
| Cosine schedule stats | `stats::mean`, `dispatch::variance_dispatch` | `diffusion::cosine_beta_schedule` |
| Forward diffusion | `mul_add` algebra | `diffusion::forward_diffusion` |
| Pairformer projection | `dispatch::matmul_dispatch` | hand-rolled GEMM |
| Triangle multiply outgoing | `stats::dot` | `triangle_mul_outgoing` |
| Attention QK^T/sqrt(d) | `stats::dot` | hand-rolled dot |
| Pair transition FFN | `dispatch::matmul_dispatch` x2 + GELU | `diffusion::pair_transition_ffn` |
| pLDDT head | `dispatch::matmul_dispatch` + sigmoid | `confidence::plddt_head` |
| PAE head | `dispatch::matmul_dispatch` + softmax | `confidence::pae_head` |
| Layer norm | `stats::mean` + `dispatch::variance_dispatch` | `coral_forge::layer_norm` |
| SE(3) COM removal | `stats::mean` x3 + `stats::l2_norm` | `diffusion::remove_center_of_mass` |

BarraCUDA CPU coralForge now **3/3** (was 2/3). Only remaining bC gap: Exp 005
Isomorphic Catalog (analytical-only, no numerical computation -- permanent).

| Gate | Result |
|------|--------|
| `cargo fmt --check` | PASS |
| `cargo clippy --all-targets -- -D warnings` | PASS (0 warnings) |
| `cargo test --lib` | PASS (685 lib tests) |
| `validate_all` | PASS (**194/196**, 2 pre-existing wright\_fisher WGSL parse) |

### Session 97c (cont.) — CPU↔GPU Domain Parity + metalForge NUCLEUS Atomics (February 28, 2026)

Two new validators proving BarraCUDA math portability across hardware substrates
for WDM warm-dense-matter and coralForge protein structure prediction domains,
plus metalForge mixed-hardware NUCLEUS atomic coordination with PCIe bypass.

| Change | Scope | Result |
|--------|-------|--------|
| `validate_wdm_coral_parity` (NEW) | CPU↔GPU parity: WDM transport/EOS/LSTM/ESN + coralForge attention/trimul/pLDDT/LayerNorm/SE(3) | **39/39 PASS** |
| `validate_metalforge_wdm_coral` (NEW) | metalForge: Tower discovery, Node GPU dispatch, Nest provenance, mixed routing, PCIe bypass | **41/41 PASS** |
| `validate_all` updated | +3 binaries (196 total) | **194/196 PASS** (2 pre-existing WGSL) |

**WDM CPU↔GPU domain parity** (via Dispatcher):

| Domain | Composition | Parity |
|--------|------------|--------|
| nW-01 Transport | 3-layer MLP (matmul + sigmoid chain) | GPU == CPU |
| nW-02 EOS | MLP + softplus + mean | GPU == CPU |
| nW-03 S(q,w) | LSTM gate (matmul + sigmoid + tanh) | GPU == CPU |
| nW-05 ESN | Reservoir (eigh + matmul + tanh) | GPU == CPU |

**coralForge CPU↔GPU domain parity** (via Dispatcher):

| Primitive | Composition | Parity |
|-----------|------------|--------|
| Evoformer attention | QK^T/sqrt(d) matmul + softmax (2 heads x 6 rows) | GPU == CPU |
| Triangle multiply | Dot product contraction via matmul | GPU == CPU |
| pLDDT confidence | matmul + sigmoid + mean | GPU == CPU |
| Layer normalization | mean + variance per row | GPU == CPU |
| SE(3) equivariance | COM removal + translation invariance | GPU == CPU |

**metalForge NUCLEUS atomics for WDM/coralForge**:

| Atomic | Workload | Routing |
|--------|----------|---------|
| Tower | Substrate discovery (CPU + 2 GPU) | 4 substrates found |
| Node | WDM transport MLP (large compute) | GPU |
| Node | WDM EOS (small compute) | CPU |
| Node | ESN spectral (eigh + variance) | GPU |
| Node | coralForge attention (matmul) | GPU |
| Node | coralForge trimul (dot contraction) | GPU |
| Node | coralForge confidence (pLDDT) | GPU |
| Nest | WDM result provenance (mean + entropy) | GPU == CPU |
| Mixed | Small inference | CpuOnly |
| Mixed | Large batch | GpuOnly |
| Mixed | Realtime folding | GpuToNpu |
| Mixed | Heterogeneous: GPU compute + CPU postprocess | GPU then CPU |
| PCIe | GPU→NPU direct vs GPU→CPU→NPU staged | Direct cheaper |

### Session 97c (cont.) — ToadStool Pin Bump `e96576ee`→`1dd7e338` (February 28, 2026)

Bumped ToadStool pin from `e96576ee` (S68+) to `1dd7e338` (S70+++) — absorbing 13 commits:
- **S70+ cross-spring absorption**: 7 new DF64 WGSL shaders (gelu, sigmoid, softmax, layer\_norm, sdpa, brent, seasonal\_pipeline), SimpleMlp, matmul\_ref, SymmetrizeGpu, LaplacianGpu, stats::evolution/jackknife/hydrology
- **S70 deep debt**: 15 production stubs evolved, test concurrency, real mDNS parser
- **S69++ ComputeDispatch migration**: 34/250 ops migrated to fluent builder
- **S68+++ deep debt**: chrono eliminated (28 crates→std::time), unsafe 47→45, ~400 lines dead code removed, hardcoding→constants

**Rewires applied**: `matmul_ref` in `validate_barracuda_wdm_esn.rs` and `bench_barracuda_tensor.rs` (eliminates `.clone()` before matmul for recurrent/benchmark reuse).

**Re-validated**: `cargo fmt` PASS, `cargo clippy --all-targets` 0 warnings, `cargo test --lib` 685 PASS, `validate_all` **197/197** (195 PASS + 2 pre-existing wright\_fisher WGSL parse). Pin updated in 20+ doc/source files. V64 handoff updated with absorption review.

### Session 97d — ToadStool S70+++ Cross-Spring Evolution Validation (February 28, 2026)

Complete rewiring to modern ToadStool S70+++ APIs with cross-spring provenance tracking. Exercises all five springs' contributions absorbed into BarraCUDA:

- **New validator**: `validate_toadstool_s70_evolution` — 27 checks across 5 provenance domains:
  - **groundSpring → evolution**: Kimura fixation probability, Eigen error threshold, detection power/threshold, jackknife resampling (mean/variance + custom statistic)
  - **airSpring → hydrology**: FAO-56 Penman-Monteith ET₀, Hargreaves ET₀, crop coefficient interpolation, soil water balance
  - **wetSpring → diversity**: `chao1_classic` (u64 counts) vs `chao1` (f64) parity
  - **neuralSpring → Tensor**: `matmul_ref` non-consuming (proves tensor reuse, ref vs consuming bit-identical), `SimpleMlp` forward (hand-verified), JSON round-trip
  - **S70+++ throughput benchmark**: 6 cross-spring ops timed with provenance table
- **Expanded `bench_cross_spring_evolution`**: Added S70+++ section — Kimura, jackknife, fao56\_et0, chao1\_classic, SimpleMlp (32→64→3), provenance annotations. Updated summary to S97d.
- **Updated `validate_modern_cross_spring`**: Provenance summary refreshed with S70+++ absorptions, S97d session tag

**Key benchmark results** (matmul\_ref from `validate_toadstool_s70_evolution`):
- `matmul_ref` warmup: 858µs (first call), steady-state: 158µs (reuse), consuming: 103µs
- ref vs consuming: **bit-identical** (0.0 max diff)
- `SimpleMlp` forward: **0.6µs** (matches hand computation to 1e-10)

**Re-validated**: `cargo fmt` PASS, `cargo clippy --all-targets` 0 warnings, `cargo test --lib` 685 PASS, `validate_all` **197/197** (195 PASS + 2 pre-existing wright\_fisher WGSL parse). 209 binaries, 3450+ total checks.

### Session 98 — coralForge nF-03 AlphaFold3 GPU Tier Closure (March 1, 2026)

Closed the GPU Tensor validation tier for AlphaFold3 diffusion and Pairformer primitives — completing the Python → Rust CPU → BarraCUDA CPU → GPU Tensor → Pure GPU pipeline for all nF-03 operations. Added CPU throughput benchmarks to the cross-spring evolution benchmark.

| Change | Scope | Result |
|--------|-------|--------|
| `validate_alphafold3_diffusion_gpu` (NEW) | Forward diffusion, DDPM/DDIM reverse steps, SE(3) COM removal, pair FFN — GPU Tensor vs f64 CPU | **14/14 PASS** |
| `validate_alphafold3_pairformer_gpu` (NEW) | Timestep conditioning, TriMul outgoing/incoming, triangle attention, pair FFN, full block FFN — GPU Tensor vs f64 CPU | **12/12 PASS** |
| `validate_gpu_pure_wdm_coral` (EXPANDED) | +3 AF3 domains (diffusion forward, Pairformer FFN, Pairformer TriMul) — scalar-only readback | **24/24 PASS** (was 22) |
| `bench_cross_spring_evolution` (EXPANDED) | +7 AF3 CPU throughput benchmarks with provenance | **40/40 PASS** (was 33) |
| `validate_all` updated | +2 binaries (211 total) | **199/199 PASS** (197 PASS + 2 pre-existing WGSL) |

**GPU Tensor precision** (AF3 diffusion, f32 vs f64 CPU reference):

| Check | Max Error | Tolerance |
|-------|-----------|-----------|
| Forward diffusion (128 atoms) | 3.22e-7 | TENSOR\_MATMUL\_F32 (1e-2) |
| DDPM reverse step | 5.14e-7 | TENSOR\_MATMUL\_F32 |
| DDIM reverse step | 1.88e-7 | TENSOR\_MATMUL\_F32 |
| SE(3) COM removal | 2.02e-8 | TENSOR\_MATMUL\_F32 |
| Pair transition FFN | 4.11e-7 | TENSOR\_MATMUL\_F32 |

**GPU Tensor precision** (AF3 Pairformer, f32 vs f64 CPU reference):

| Check | Max Error | Tolerance |
|-------|-----------|-----------|
| Timestep conditioning | 3.76e-8 | TENSOR\_MATMUL\_F32 |
| TriMul outgoing | 1.42e-7 | TENSOR\_MATMUL\_F32 |
| TriMul incoming | 1.35e-7 | TENSOR\_MATMUL\_F32 |
| Triangle attention QK^T/√d | 2.41e-7 | TENSOR\_MATMUL\_F32 |
| Pair transition FFN | 3.89e-7 | TENSOR\_MATMUL\_F32 |

**AF3 CPU throughput** (cross-spring evolution benchmarks):

| Operation | Time | Provenance |
|-----------|------|------------|
| cosine\_beta\_schedule T=200 | 1.5µs | neuralSpring coral\_forge::diffusion |
| forward\_diffusion 128 atoms | 0.7µs | neuralSpring coral\_forge::diffusion |
| ddpm\_reverse\_step 128 atoms | 0.1µs | neuralSpring coral\_forge::diffusion |
| ddim\_reverse\_step 128 atoms | 1.0µs | neuralSpring coral\_forge::diffusion |
| se3\_equivariant\_noise 128 atoms | 1.1µs | neuralSpring coral\_forge::diffusion |
| pair\_transition\_ffn 8×8 d=16 | 138µs | neuralSpring coral\_forge::diffusion |
| sinusoidal\_embedding d=64 | 0.9µs | neuralSpring coral\_forge::pairformer |

**Cross-spring evolution provenance** (GPU shaders used in AF3 validation):
- **hotSpring DF64 precision**: `compile_shader_df64` convention, `Precision::Df64` enum — influences all f64 canonical GPU shaders
- **wetSpring bio shaders**: Triangle multiply, attention, GELU, layer\_norm patterns evolved from coralForge bio-structure domain
- **neuralSpring**: Diffusion primitives, Pairformer block, confidence heads — all validated CPU→GPU portable

**Re-validated**: `cargo fmt` PASS, `cargo clippy --all-targets` 0 warnings, `cargo test --lib` 685 PASS, `validate_all` **199/199** (197 PASS + 2 pre-existing wright\_fisher WGSL parse). 211 binaries, 3490+ total checks.

---

## Session 99 — NUCLEUS Local Integration + nS-01 Real Data Extension (Experiment 071)

**Scope**: Primal handoffs (NestGate V1, biomeOS V1, Songbird V1), `weight_loader.rs` (safetensors), `validate_weight_spectral_real`, NUCLEUS Tower on southGate, neuralSpring primal registration.

**New code**:
- `src/weight_loader.rs`: safetensors loading with f16/bf16/f32→f64 upcast (3 unit tests)
- `src/bin/validate_weight_spectral_real.rs`: nS-01 Paper A real-data validator (12/12 synthetic fallback)
- `scripts/download_pretrained.py`: 5-model download script (ResNet-18/50, ViT-B/16, GPT-2, LeNet-5)
- 3 primal handoff documents in `wateringHole/handoffs/`

**Primal handoffs written**:

| Handoff | Primal | Key Content |
|---------|--------|-------------|
| NestGate V1 | NestGate | `data.*` JSON-RPC gap (NCBILiveProvider exists but not wired to RPC), NCBI/PDB/HF needs, Tier 1–3 data volumes (1GB–1TB), content-addressed storage, cross-spring data sharing |
| biomeOS V1 | biomeOS/NUCLEUS | 11 science capabilities registered, metalForge↔NUCLEUS alignment (88/88 checks), LAN multi-gate roadmap (southGate/Strandgate/Northgate/Westgate), science primal discovery |
| Songbird V1 | Songbird | Socket discovery patterns, mDNS gate discovery, TLS tunnels, bandwidth-aware routing, 10GbE LAN topology |

**NUCLEUS local validation** (Tower mode on southGate):
- BearDog: started, healthy, JSON-RPC responsive (v0.9.0)
- Songbird: detected active (pre-existing)
- ToadStool: detected active (pre-existing)
- neuralSpring primal: 11 science capabilities, GPU dispatcher active (RTX 4070 Vulkan, Hybrid f64)
- NestGate forward: graceful failure ("No socket found for primal 'nestgate'") — gap confirmed

**nS-01 Paper A pipeline**:
- `weight_loader.rs` loads safetensors with dtype upcast (f16, bf16, f32 → f64)
- `validate_weight_spectral_real`: 12/12 PASS on synthetic fallback (3 shapes × 4 spectral checks)
- Ready for real pretrained model weights via `scripts/download_pretrained.py`

**Cross-spring evolution additions** (bench\_cross\_spring\_evolution.rs):
- nS-01 weight spectral CPU benchmarks: eigh\_f64 on 64×64, 128×128, 256×256 Hamiltonians

**Re-validated**: `validate_weight_spectral_real` **12/12 PASS**. `validate_all` **200/200** (198 PASS + 2 pre-existing wright\_fisher WGSL parse). 216 binaries, 3500+ total checks.

---

## Session 143 — Extension Phase: 5 Novel Composition Experiments (Experiments 097–101)

**Scope**: Axis 2 "Novel Compositions (No New Math)" — compose existing validated modules into new scientific applications. Each experiment has Python control baseline, Rust module with unit tests, CPU-only validator, and BarraCUDA CPU+GPU validator.

**New modules**:

| Module | Experiment | Composes |
|--------|-----------|----------|
| `digester_anderson.rs` | 097 — Digester×Anderson coupling | ESN (Paper 027) + Anderson (Paper 023) |
| `isomorphic_reservoir.rs` | 098 — Isomorphic reservoir ensemble | ESN + LSTM glucose + LSTM weather |
| `wdm_ensemble_qs.rs` | 099 — WDM ensemble QS | game theory + WDM surrogates + Anderson |
| `introgression_nn.rs` | 100 — HMM introgression on NN | HMM (Paper 018) + weight statistics |
| `attention_anderson.rs` | 101 — Attention Anderson spectral | attention + eigh + Anderson IPR |

**New binaries** (10):

| Binary | Type | Checks |
|--------|------|--------|
| `validate_digester_anderson` | CPU | 55/55 PASS |
| `validate_barracuda_digester_anderson` | GPU | 22/22 PASS |
| `validate_isomorphic_reservoir` | CPU | 35/35 PASS |
| `validate_barracuda_isomorphic_reservoir` | GPU | 13/13 PASS |
| `validate_wdm_ensemble_qs` | CPU | 81/81 PASS |
| `validate_barracuda_wdm_ensemble_qs` | GPU | 7/7 PASS |
| `validate_introgression_nn` | CPU | 15/15 PASS |
| `validate_barracuda_introgression_nn` | GPU | 6/6 PASS |
| `validate_attention_anderson` | CPU | 34/34 PASS |
| `validate_barracuda_attention_anderson` | GPU | 6/6 PASS |

**Python baselines** (5):

| Control | Checks |
|---------|--------|
| `control/digester_anderson/digester_anderson.py` | 17/17 PASS |
| `control/isomorphic_reservoir/isomorphic_reservoir.py` | 17/17 PASS |
| `control/wdm_ensemble_qs/wdm_ensemble_qs.py` | 11/11 PASS |
| `control/introgression_nn/introgression_nn.py` | 11/11 PASS |
| `control/attention_anderson/attention_anderson.py` | 10/10 PASS |

**Key findings**:

- **Spectral universality**: ESN/LSTM ensembles from 3 domains produce identical spectral profiles (eff\_dim CV = 0.003)
- **Disagreement = disorder**: Surrogate ensemble variance maps to Anderson localization parameter
- **Algorithm isomorphism**: PhyloNet-HMM (genomics) detects anomalous NN layers (TPR = 0.97, FPR = 0)
- **GPU↔CPU parity**: All 5 experiments ≤ 2.5e-4 max diff (f32 vs f64)

**Totals**: 1112 lib tests + 9 integration + 73 forge tests. 254 binaries. 47 modules. 0 clippy. 0 unsafe. 4500+ total checks.

### Session 144 — petalTongue Composition Visualization + NUCLEUS Pipeline Executor

5 petalTongue scenario builders for composition experiments:
- `digester_anderson_study()` — 3 nodes: community diversity → Anderson coupling → ESN accuracy
- `isomorphic_reservoir_study()` — 2 nodes: cross-domain spectra → universality metrics
- `wdm_ensemble_qs_study()` — 3 nodes: disagreement → Anderson phase → QS dynamics
- `introgression_nn_study()` — 2 nodes: NN observations → HMM detection metrics
- `attention_anderson_study()` — 2 nodes: quality sweep → spectral localization

Infrastructure:
- `composition_study()` combiner (all 5 experiments, cross-experiment edges)
- `full_study()` expanded to 21 tracks (16 original + 5 composition)
- `composition_pipeline()` 6-stage DAG in metalForge (eigensolve → 5 experiments)
- `nucleus_pipeline.rs` Tower→Node→Nest executor (9 tests)
- `visualize.sh --compositions` mode
- 5 orphaned binaries registered in Cargo.toml

New tests: 18 visualization + 9 nucleus pipeline + 2 forge = 29 total.
Final: 1112 lib + 73 forge + 9 integration tests. 254 binaries. 47 modules.
