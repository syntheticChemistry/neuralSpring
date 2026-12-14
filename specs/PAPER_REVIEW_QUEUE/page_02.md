# PAPER REVIEW QUEUE — page 2 of 2

## baseCamp Controls Verification (Sessions 50–105)

baseCamp modules (6 sub-theses, 167 checks) follow the same controls
framework. All data is in-code synthetic with deterministic seeds.

### baseCamp — BarraCUDA CPU Controls

All 6 baseCamp modules use `eigh_f64` (via `eigh.rs` → `barracuda::ops::linalg`)
for eigendecomposition. This is the same `eigh_f64` validated at 1.75e-14
accuracy (Householder+QR) in Phase 0++ papers 022–023.

| Module | BarraCUDA Primitive | Validation |
|--------|--------------------|----|
| `weight_spectral` | `eigh_f64` | Hamiltonian symmetry, ESD normalization, IPR range |
| `information_flow` | `eigh_f64` | Attention Hamiltonian spectral finiteness |
| `loss_landscape` | `eigh_f64` | Hessian spectrum matches analytical quadratic |
| `neural_pgm` | `eigh_f64` | Transition matrix spectral properties |
| `agent_coordination` | `eigh_f64` | Laplacian smallest eigenvalue ≈ 0 |
| `immunological_anderson` | `eigh_f64`, KL, Shannon | Pielou evenness, IC50, dimensional promotion |

### baseCamp — BarraCUDA GPU Promotions (Session 106 — COMPLETE)

All 4 high/medium priority GPU promotions validated via `validate_barracuda_basecamp`:

| Module | GPU Candidate | BarraCUDA Pattern | Status |
|--------|-------------|------------------|--------|
| `weight_spectral` | `weight_to_hamiltonian` | `mat_mul_gpu` (H² + eigensolve) | **DONE** — 6 checks |
| `loss_landscape` | `numerical_hessian` | `eigh_gpu` + `entropy_gpu` + `mat_mul_gpu` | **DONE** — 6 checks |
| `neural_pgm` | `belief_propagation_chain` | `hmm_forward_chain_gpu` + `mat_mul_gpu` | **DONE** — 5 checks |
| `agent_coordination` | `interaction_graph` | `pairwise_l2_matrix_gpu` + `eigh_gpu` | **DONE** — 7 checks |
| `loss_landscape` | `boltzmann_sampling` | `WrightFisherGpu` (parallel MCMC) | Low (future) |

CPU reference → GPU result → diff within tolerance. 26 total checks PASS.

### baseCamp — Full Three-Tier Hardware Validation (COMPLETE)

All baseCamp experiments validated across three hardware tiers:

1. **BarraCUDA CPU**: Pure Rust — 167/167 PASS (Sessions 50, 54, 105)
2. **BarraCUDA GPU**: Tensor API on RTX 4070 — 18/18 PASS (`validate_basecamp_gpu`)
3. **Dispatcher routing**: GPU/CPU parity — 19/19 PASS (`validate_compute_dispatch`)
4. **CPU↔GPU parity**: Cross-domain — 34/34 PASS (`validate_barracuda_parity`)
5. **metalForge mixed**: PCIe tiers + substrate selection — 36/36 PASS (`validate_metalforge_pcie`)
6. **nS-06 mixed hardware**: NUCLEUS tower/node/nest + PCIe — 7/7 PASS (`validate_mixed_hardware`)

**Total baseCamp checks**: 200+ (167 CPU + 18 GPU + 19 dispatch + 7 mH) — all PASS.

### baseCamp — Open Data Confirmation

| Source Type | Modules | License |
|-------------|---------|---------|
| In-code synthetic (seed=42) | All 6 baseCamp modules | N/A (pure math) |

**All baseCamp experiments generate synthetic data programmatically.
No model downloads. No external weights. No proprietary systems.
Deterministic seed (42) ensures exact reproducibility.**

### baseCamp Experiment-to-Paper Mapping

| Sub-thesis | Grounding Papers | Open Access | Experiment Coverage |
|:----------:|:----------------:|:-----------:|:-------------------:|
| nS-01 | Martin & Mahoney (2021), Pennington & Worah (2017), Anderson (1958) | All open | 21/21 checks (analytical + synthetic) |
| nS-02 | Schoenholz et al. (2017), Poole et al. (2016), Ganguli (2020) | All open | 22/22 checks (analytical + synthetic) |
| nS-03 | Wales (2003), Li et al. (2018), Ghorbani et al. (2019) | All open | 27/27 checks (`numerical_hessian` → upstream) |
| nS-04 | Koller & Friedman (2009), Hinton (2012), Murphy (2012) | All open | 21/21 checks (`belief_propagation_chain` → upstream) |
| nS-05 | Waters & Bassler (2005), Dolson et al. (2019), Anderson QS | All open | 23/23 checks (`graph_laplacian` → upstream) |
| nS-06 | Gonzales (2013-2024), Fajgenbaum (2019), MATRIX/ARPA-H | All open | 53/53 Rust + 187/187 Rust ext + 20/20 Py + 28/28 Py ext + 4 GPU + 3 dispatch + 7 mH |

---

## WDM Surrogate Extensions — baseCamp Sub-thesis 07

**Purpose**: Extend neuralSpring's validated surrogate learning pipeline
to warm dense matter (WDM) physics, supporting hotSpring's Tier 4 WDM
reproduction targets and baseCamp Sub-thesis 07 (Sovereign WDM on Consumer GPU).

### Surrogate Models for WDM Transport

| # | Target | Method | BarraCUDA Primitive | Status |
|---|--------|--------|-------------------|--------|
| nW-01 | WDM transport surrogate (D*, η*, λ* vs ρ, T, Z*) | MLP/RBF — extend hotSpring Paper 3 (Diaw surrogate, 9/9) to WDM parameter range | `nuclear_eos_gpu` (GPU RBF validated) | **Complete** — Py 4/4, Rs 30/30 |
| nW-02 | EOS surrogate (P, E vs ρ, T for H, He, C) | MLP trained on FPEOS tables (Militzer) — extend Exp 001 FAO-56 surrogate to physics EOS | `validate_barracuda_surrogate` (7/7) | **Complete** — Py 9/9, Rs 36/36, GPU 15/15 |
| nW-03 | S(q,ω) peak predictor | LSTM reservoir on MD density fluctuation time series — predict plasmon ω and damping γ from (ρ, T) | `validate_wdm_sqw` (27/27) | **Complete** — Py 5/5, Rs 27/27 |

### Transfer Learning: Classical → WDM

| # | Target | Method | BarraCUDA Primitive | Status |
|---|--------|--------|-------------------|--------|
| nW-04 | Classical plasma → WDM transfer | Fine-tune transport surrogate from Stanton-Murillo (Γ,κ) space to WDM (ρ,T,Z*) space — same architecture as Exp 004 (MI→NM/CA transfer, 6/6) | Transfer learning pipeline (validated) | **Complete** — Py 4/4, Rs 6/6, GPU 7/7 |
| nW-05 | WDM regime classifier | ESN classifier: given (ρ,T), predict WDM regime (classical/WDM/degenerate) — reservoir computing with ridge regression readout | `validate_wdm_esn` (39/39) | **Complete** — Py 5/5, Rs 39/39 |

**Connection to hotSpring Tier 4**: Each surrogate replaces expensive MD
runs with inference at 9,017× less energy (NPU) or ~100× less compute
(GPU RBF). Classical→WDM transfer learning exploits the fact that
Stanton-Murillo transport coefficients are continuous functions of
coupling parameters — fine-tuning bridges the regime gap.

**Connection to baseCamp Sub-thesis 07 §4**: Phase 4 (distributed
parameter sweep) generates the training data; neuralSpring surrogates
provide instant lookup for the sweep results.

---

## coralForge — Protein/RNA/DNA Structure Prediction (NEW TRACK)

**Purpose**: Port OpenFold3's Evoformer + Structure Module to BarraCUDA WGSL
shaders for sovereign structure prediction on consumer GPUs.

**Where it lives**: `neuralSpring/coral_forge/`

### Papers

| # | Paper | Journal | Year | Why | Status |
|---|-------|---------|------|-----|--------|
| nF-01 | Ahdritz et al. "OpenFold: Retraining AlphaFold2 yields new insights" | Nature Methods | 2024 | Reference implementation (Apache 2.0). Baseline for porting | **Phase B.4 DONE** — Py 25/25, Rs 67/67, GPU 37/37 (15 shaders + pipeline, all AlphaFold2 primitives) |
| nF-02 | Jumper et al. "Highly accurate protein structure prediction with AlphaFold" | Nature 596:583-589 | 2021 | Original architecture. Evoformer + IPA specification | **Phase B DONE** — Py 19/19, Rs 18/18, bC 17/17 (full Evoformer block + IPA + backbone + torsion) |
| nF-03 | Abramson et al. "Accurate structure prediction for all molecules" (AlphaFold3) | Nature 630:493-500 | 2024 | Diffusion-based extension. RNA/DNA/ligand handling | **Phase C DONE** — Py 62/62 (diffusion 29 + pairformer 14 + confidence 19), Rs 55/55 (diffusion 26 + pairformer 13 + confidence 16), bC 13/13 (matmul, dot, mean, var, l2_norm for AF3 ops), 18 unit tests |

### nF-03 Phase A+B — Diffusion + Pairformer (DONE)

Python controls:
- `control/coral_forge/alphafold3_diffusion.py` (29/29 PASS)
- `control/coral_forge/alphafold3_pairformer.py` (14/14 PASS)

Rust modules: `src/coral_forge/diffusion.rs`, `src/coral_forge/pairformer.rs`
Validators:
- `validate_alphafold3_diffusion` (26/26 PASS, max diff 1.24e-14)
- `validate_alphafold3_pairformer` (13/13 PASS, max diff 6.66e-16)

Primitives implemented:
- Cosine/linear noise schedules, forward diffusion, DDPM/DDIM reverse steps
- SE(3)-equivariant noise (COM removal, translation invariance)
- Sinusoidal timestep embedding, pair conditioning
- Pairformer block: TriMul outgoing/incoming + TriAttn + FFN + timestep conditioning
- pLDDT confidence head (Linear → sigmoid)
- PAE confidence head (pair → softmax → expected distance)

Remaining: Phase C (confidence heads integration), Phase D (multi-molecule tokenization),
Phase E (full pipeline + MSA databases via NestGate).

### Phase A — Baseline Assessment (DONE)

Evaluation script: `specs/coral_forge_assessment/openfold3_eval.py` (9/9 checks)

- RTX 4070: 12 GB VRAM, Compute 8.9, Vulkan + SHADER_F64 confirmed
- PyTorch 2.9.0+cu128 available, 316x GPU speedup on attention
- 4 of 10 required primitives already exist in BarraCUDA
- See `coral_forge/BARRACUDA_FOLDING_REQUIREMENTS.md` for full shader spec
- See `coral_forge/MSA_DATABASE_PLAN.md` for data acquisition plan

### Phase B — Complete AlphaFold2 Primitive Validation (DONE)

Python control: `control/coral_forge/evoformer_primitives.py` (25/25 checks)
Rust modules: `src/coral_forge/` (41 unit tests, 67 validation checks)
GPU validator: `validate_coral_forge_gpu` (37/37 checks on RTX 4070)

15 WGSL shaders wired and validated (38 total in shader catalog).
All shaders use **df64 core streaming**: f64 buffer I/O → df64 compute on
FP32 cores → f64 output. `Fp64Strategy::Hybrid` auto-detected on RTX 4070
(1:64 FP64:FP32 ratio). Compilation via `compile_shader_f64_hybrid` which
prepends `df64_core.wgsl` + `df64_transcendentals.wgsl`.

| Shader | Algorithm | Precision tier | Max GPU-CPU diff |
|--------|-----------|----------------|------------------|
| `gelu_f64.wgsl` | Pointwise GELU | Transcendental | 3.41e-4 |
| `triangle_mul_outgoing_f64.wgsl` | Algorithm 11 | Arithmetic | 3.10e-7 |
| `triangle_mul_incoming_f64.wgsl` | Algorithm 12 | Arithmetic | 4.66e-7 |
| `sdpa_scores_f64.wgsl` | QKᵀ/√d (pass 1) | Arithmetic | 6.76e-8 |
| `triangle_attention_f64.wgsl` | Algorithms 13-14 | Arithmetic | 1.54e-7 |
| `softmax_f64.wgsl` | Row-wise softmax (pass 2) | Transcendental | 2.92e-4 |
| `attention_apply_f64.wgsl` | Σ weights × V (pass 3) | Arithmetic | 6.89e-8 |
| `layer_norm_f64.wgsl` | LayerNorm (with `sqrt_df64`) | Arithmetic | 5.58e-7 |
| `sigmoid_f64.wgsl` | Sigmoid gate (`exp_df64`) | Transcendental | (CPU validated) |
| `outer_product_mean_f64.wgsl` | MSA → pair (OPM) | Arithmetic | 6.43e-8 |
| `msa_row_attention_scores_f64.wgsl` | Row attn + pair bias | Arithmetic | 1.06e-7 |
| `msa_col_attention_scores_f64.wgsl` | Col attn (no bias) | Arithmetic | 9.57e-8 |
| `ipa_scores_f64.wgsl` | IPA (SE(3)-equivariant) | Arithmetic | 3.40e-7 |
| `backbone_update_f64.wgsl` | Frame composition | Arithmetic | 3.59e-8 |
| `torsion_angles_f64.wgsl` | Fused `ResNet` + normalize | Arithmetic | 1.10e-7 |

#### Precision hierarchy

The df64 core streaming approach creates two distinct precision tiers, both
significantly better than pure f32 (which would give ~1e-3 to 1e-2 error):

| Tier | Operations | Tolerance | Observed range | Bottleneck |
|------|-----------|-----------|----------------|------------|
| **Arithmetic** | dot products, matrix multiply, accumulation, `sqrt_df64` (Newton-Raphson) | 1e-6 | 3.6e-8 to 5.6e-7 | f32 FMA error tracking in `two_prod`/`two_sum` |
| **Transcendental** | `exp_df64`, `tanh_df64` (degree-6 Horner polynomial) | 5e-4 | 1.7e-4 to 3.4e-4 | Polynomial approximation truncation error |

Full precision ladder (consumer GPU → data-center GPU):

| Level | Mantissa bits | Decimal digits | Source | Use case |
|-------|---------------|----------------|--------|----------|
| fp16 | 10 | ~3 | Native | Inference, training lower precision |
| bf16 | 7 | ~2 | Native | Training dynamic range |
| f32 | 23 | ~7 | Native | Standard GPU compute |
| **df64 (fp48)** | **~48** | **~14** | **Emulated (f32 pairs)** | **Scientific validation on consumer GPUs** |
| f64 | 52 | ~15.9 | Native (data-center only) | Gold standard, 1:2 FP64:FP32 GPUs |

The df64 approach achieves ~9.9x throughput vs native f64 on consumer GPUs
by leveraging the full FP32 core count (RTX 4070: 5888 FP32 cores vs 92
FP64 cores at 1:64 ratio). For scientific validation, df64/fp48 precision
(~14 digits) is sufficient — the limiting factor becomes the polynomial
approximation in transcendentals, not the arithmetic. Production ML
inference will run at f32 or lower; the f64 validation proves correctness.

**Complete AlphaFold2 primitive set**: all 9 Evoformer block operations and
all 3 Structure Module primitives (IPA scores, backbone frame update, torsion
angle prediction) have validated GPU shaders. **3-pass SDPA GPU pipeline**
(scores → softmax → apply): max diff 1.71e-4. IPA shader includes three-term
attention with SE(3)-equivariant point distance through backbone frames.
Backbone update uses quaternion-to-rotation with df64 matrix multiply.
Torsion prediction is a fused `ResNet` + unit circle normalization kernel.

CPU Rust vs Python baseline parity: max diff 3.6e-15 (machine precision).
IPA scores max diff: 3.6e-15. Backbone rotation max diff: 1.1e-16.
Torsion max diff: 1.4e-15. All unit circle constraints preserved (||(sin,cos)|| = 1).
All operations deterministic with seed=42. Open data only (synthetic).

### Phase B.2 — Remaining Evoformer Primitives (DONE)

New primitives added:
- **Outer product mean**: MSA → pair representation bridge. Converts evolutionary
  covariance (MSA sequences) into structural contact information (pair matrix).
  df64 accumulation over sequence dimension.
- **MSA row attention** (with pair bias): Per-sequence attention over residue
  positions. Pair bias from the pair representation injects structural priors.
- **MSA column attention**: Per-position attention across MSA sequences.
  Captures sequence-level relationships at each residue position.

---

## LTEE GuideStone Queue (Barrick/Lenski + Eaves/Woldring) — Superseded

> **This section is superseded by the canonical LTEE GuideStone Queue above (line ~260).**
> Kept as fossil record. The canonical table has B1 = STARTED and includes
> lithoSpore module assignments. See `infra/wateringHole/handoffs/LTEE_GUIDESTONE_SUBSYSTEM_HANDOFF_MAY11_2026.md`.
