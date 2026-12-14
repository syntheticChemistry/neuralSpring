# README — page 1 of 7

# neuralSpring — Experiment Journal

**Current state (Session S225)**: 932 workspace tests (IPC-first) + 19 certification tests (guidestone L5). 68+ modules, 269 binaries, 521+ `.rs` files, 0 clippy, 0 unsafe, 0 `#[allow()]`, 0 production panics, 0 TODO/FIXME/HACK. Wave 17+20 signal API (`primal.announce` + `nest.store` + `nest.commit` + `node.compute`). 47 capabilities (stability tiers annotated), 11 validation scenarios, 7 IPC modules. Live composition via `execute_graph_live()`. 6/6 science pipeline stages GPU-dispatchable (GpuOnly + GpuPreferred). Degradation behavior documented. Trio semantics reviewed. 27/27 papers reproduced, 397/397 Python baselines, 20 bench scripts across 15 domains. Deep debt zero-debt (7 audits: S199, S202c, S204b, S205b, S207b, S210, S223). Edition 2024. MSRV 1.87. barraCuda v0.4.0. V181 handoff. southGate deployment. Jun 6, 2026.

### Session S216 — 2026-05-23 (Post-Primordial Covalent Gate Deployment — southGate)

- **Live NUCLEUS deployment**: Full 13-primal NUCLEUS deployed on southGate (Ryzen 7 5800X3D, 128GB DDR4). 9/13 UDS, 2 TCP/abstract (skunkBat, rhizoCrypt), 2 upstream failures (loamSpine double-runtime, Squirrel abstract socket).
- **composition_nucleus.sh**: Expanded 8→13 primals with phased startup (Phase 0–4), stale socket cleanup, domain aliases, coralReef symlink fix.
- **Proto-nucleate validation**: `validate_proto_nucleate_capabilities` 2 PASS / 5 FAIL (toadStool missing `health.liveness`, Squirrel abstract socket, barraCuda `tensor.matmul` API evolution).
- **guideStone**: 30/37 PASS (6 SKIP for offline primals, 1 upstream). CHECKSUMS refreshed for 5 modified files.
- **Gap 29**: 7 upstream hand-backs documented (barraCuda API, toadStool health, Squirrel socket, rhizoCrypt TCP, loamSpine Tokio, Songbird discovery, skunkBat UDS).
- **Gate correction**: Deployment gate corrected from eastGate to southGate across all active docs.

### Session S193 — 2026-05-09 (Interstadial Eukaryotic Evolution)

- **IPC tree graduation**: `src/ipc_dispatch.rs` (401 lines) graduated to `src/ipc/` tree with 7 per-primal modules (barracuda, toadstool, beardog, squirrel, coralreef, skunkbat, nestgate). `IpcMathClient` facade with `CapabilityRouter` discovery. *S201b: `ipc_dispatch.rs` removed (zero callers). S202b: NestGate IPC wired, `CapabilityRouter` replaces hardcoded paths, 7 submodule test suites added. `capabilities.rs` (37 constants) centralizes method names.*
- **Certification organelle**: `src/certification/` with 6 layers (bare, discovery, parity, nucleus, composition, cross-spring). `certify(max_layer)` public API. *S200: expanded to L4+L5, 19 tests.*
- **Validation scenarios**: `src/validation/scenarios/` with 6 absorbed scenarios, `ScenarioMeta` provenance, `ScenarioRegistry`, two-tier execution.
- **UniBin binary**: `neuralspring_unibin` with certify/validate/serve/status/version subcommands.
- **Fossilization**: 3 pre-extinction patterns in `fossilRecord/` with provenance READMEs.
- **Deprecated migrations**: `PrimalClient`, `discover_primal()`, `discover_by_capability()` annotated with `#[deprecated]`.
- **8 new tests** (scenario registry + IPC module).

### Session S192 — 2026-05-08 (Doc Cleanup, Upstream Handoffs, Archive Sweep)

- **Doc cleanup and canonical alignment**: Root README, baseCamp, experiments, wateringHole all synchronized to S192.
  - **Stale reference cleanup**: All V137/S186 footer/table references → V142/S192. Quality gates test count 1,217 → 1,432.
  - **Upstream primal handoff**: Consolidated debt, evolution gaps, and absorption targets for primal teams.
  - **Downstream absorption review**: projectNUCLEUS + foundation pattern integration notes.
  - **Archive sweep**: Verified zero false-positive TODOs, zero orphan files, zero archivable debris.
  - **Result**: 0 clippy, 0 fmt. V142 handoff

### Session S191 — 2026-05-08 (Full Sweep: Deep Debt, Coverage, Downstream Review)

- **Exp 138 — Full sweep**: Coverage expansion + downstream alignment
  - **projectNUCLEUS + foundation review**: Both repos in `gardens/` pulled and reviewed. neuralSpring in foundation threads 5 (Evolutionary Biology) + 7 (Anderson Mathematics). projectNUCLEUS deploys 13/13 primals with BTSP Phase 3.
  - **45 new inline unit tests** across 5 library modules (error, streaming, search, provenance/references, visualization/types) — lib tests 1,234 → 1,279
  - **Liu faculty paper notebooks** (016-018, 26/26 checks): HMM, SATe, Introgression. Paper notebooks total: 8, 72/72 checks.
  - **Benchmark gap roadmap**: `BENCHMARK_ANALYSIS.md` updated with Kokkos/Polybench assessment.
  - **Tier 4 IPC audit**: 8 composition validators, 160 checks (11 skip-when-offline), documented in `experiment-catalog.json`.
  - **Result**: 0 clippy, 0 fmt. V141 handoff

### Session S190 — 2026-05-08 (Cross-Spring Composition Parity Response)

- **Exp 137 — Cross-spring parity response**: primalSpring Phase 60 audit response
  - **barraCuda `optional = true`**: IPC-first sovereign deployment. `dep:barracuda`, `dep:neural-spring-forge`, `dep:wgpu` feature-gated. 9 GPU modules conditionally compiled.
  - **Registry cross-sync test**: `registry_methods_in_primalspring_canonical()` validates neuralSpring capabilities against primalSpring's 389-method canonical registry.
  - **exp094 NUCLEUS composition parity**: Workspace experiment crate replicating primalSpring's composition test pattern (Tower + Node + Nest + Science + Cross-Atomic).
  - **3 new deploy graphs** (4 total): inference pipeline, spectral analysis, math pipeline (composition/).
  - **PRIMAL_GAPS 1-4 IMPLEMENTED**: Inference surface, barraCuda IPC migration, coralReef IPC, toadStool IPC — all validated via exp094.
  - **Result**: 0 clippy, 0 fmt, `cargo deny check` clean. V140 handoff

### Session S189 — 2026-05-07 (Paper Baseline Notebooks — Dolson Faculty)

- **Exp 136 — Paper baseline notebooks (Dolson faculty)**: 5 publishable Jupyter notebooks for papers 011-015
  - Full inline Python/NumPy implementations: counterdiabatic evolution, MODES toolbox, eco dynamics, directed evolution, swarm robotics
  - 46/46 checks PASS, matplotlib visualizations, provenance links
  - `paper-baselines.json` frozen data, `NOTEBOOK_PATTERN.md` updated, `sporeprint/validation-summary.md` updated
  - **Result**: V139 handoff → sporePrint

### Session S188 — 2026-05-07 (sporePrint Tier 2 Absorption)

- **Exp 135 — sporePrint Tier 2**: Following primalSpring/wetSpring pattern for Tier 2 sporePrint content
  - **6 frozen JSON datasets** in `experiments/results/`: validation-state, experiment-catalog, security-posture, cross-spring-matrix, benchmark-data, gap-status — capturing full validation state as frozen data for notebooks
  - **5 public notebooks** in `notebooks/`: composition-validation, benchmark-comparison, ecosystem-evidence, cross-spring-connections, btsp-security-deep-dive — matplotlib charts loading from frozen JSON, CI-executable
  - **`NOTEBOOK_PATTERN.md`**: Cell structure standard adapted from primalSpring/wetSpring — title, imports+data loading, domain cells, summary
  - **`sporeprint/validation-summary.md`**: Headline numbers (1,387 tests, 134 experiments, 269 binaries, guideStone L3 29/29, BTSP 13/13)
  - **`notify-sporeprint.yml`**: CI workflow fires on `sporeprint/`, `notebooks/`, `experiments/results/` changes
  - **Result**: 0 clippy, 0 fmt, `cargo deny check` clean. V139 handoff

### Session S187 — 2026-04-27 (Deep Debt Cleanup + Ecosystem Handoff)

- **Exp 134 — Deep Debt Cleanup**: Comprehensive code quality and architecture pass
  - **6 large-file smart refactors**: All `.rs` files >800L split into logically coherent companion modules (not arbitrary splits). `validate_barracuda_tensor` (core vs transcendental), `validate_gpu_pure_wdm_coral` (WDM vs coralForge/AF3), `validate_metalforge_wdm_coral` (NUCLEUS roles vs mixed routing), `bench_upstream_vs_local` (core bio vs extended), `bench_portability_tiers` (core tier proofs vs extended), `validate_barracuda_dispatch_parity` (original 32 vs S115/S127 expanded)
  - **Centralized discovery**: `resolve_biomeos_socket_dir()` extracted to `config.rs` — 4-tier resolution (env → XDG → `/run/user/{uid}` → temp). Two consumers now delegate to it
  - **Logging evolution**: `eprintln!` → `log::` macros in guidestone binary
  - **BarraCUDA API alignment**: 4 stale tensor method calls fixed in `extended.rs` (`tanh_wgsl→tanh`, `exp→exp_wgsl`, `log→log_wgsl`, `sqrt→sqrt_wgsl`)
  - **Full codebase audit**: zero unsafe, zero mocks in production, zero `#[allow()]`, zero TODO/FIXME, all external deps pure Rust
  - **Result**: 0 clippy, 0 fmt, `cargo deny check` clean. V138 handoff

### Session S186 — 2026-04-27 (Phase 46 Composition Explorer — Agent-Driven AI Feedback Loops)

- **Exp 133 — Phase 46 Composition Explorer**: neuralSpring's assigned lane — agent-driven composition + AI feedback loops via `neural_composition.sh`
  - **Composition tools**: Copied `nucleus_composition_lib.sh` (41 functions), `composition_template.sh`, `composition_nucleus.sh` from primalSpring into `tools/`
  - **`neural_composition.sh`**: Domain composition implementing Squirrel-mediated `inference.complete`/`inference.embed` via IPC, DAG branching for AI decisions, braid provenance audit trail (`application/x-neuralspring-agent` content-type), closed-loop feedback (act→observe→adjust via `domain_on_tick` + `check_proprioception`), petalTongue dashboard
  - **Agentic IPC patterns**: `cap_socket "ai"` → `send_rpc` for inference, `dag_append_event` with structured AI metadata (prompt, result, model, confidence), `braid_record` for decision tracing. DAG provides causal ordering; braids provide searchable payload
  - **Closed-loop feedback**: Configurable auto-reason interval (every N ticks), sensor stream integration, autonomous inference triggers
  - **Phase 45c BTSP default**: Auto-absorbed via `primalspring` path dependency — BTSP now mandatory for all 13 capabilities. No Rust code changes needed
  - **PRIMAL_GAPS Gap 14**: Squirrel discovery requires explicit `REQUIRED_CAPS="ai"`, `inference.register_provider` unverified, DAG requires rhizoCrypt (Nest atomic), recommendation for `EXTRA_PRIMALS` env var in launcher
  - **Result**: 0 clippy, 0 fmt, `cargo deny check` clean. V137 handoff

### Session S185 — 2026-04-20 (primalSpring v0.9.17 Absorption)

- **Exp 132 — v0.9.17 Absorption**: `neuralspring_guidestone` v0.3.0 absorbs `is_skip_error` from `primalspring::composition` — unified skip classification replaces 7 manual `is_connection_error()`/`is_protocol_error()` arms. guideStone standard reference v1.1.0 → v1.2.0. No new library API in v0.9.17; delta is deployment validation and operational contracts
  - **genomeBin v5.1**: 46 binaries across 6 target triples (x86_64-musl, aarch64-musl, armv7-musl, x86_64-windows, aarch64-android, riscv64-musl). Level 4 deployment path clear
  - **Operational awareness**: coralReef `--port` → `--rpc-bind` (iter84); `BEARDOG_FAMILY_SEED` required; `SONGBIRD_SECURITY_PROVIDER=beardog`; `NESTGATE_JWT_SECRET` required
  - **Ecosystem pattern**: `is_skip_error` covers connection + protocol + transport errors in one predicate; Phase 3 functions now correctly skip on protocol errors (previously only caught connection errors)
  - **Result**: 0 clippy, 0 fmt, `cargo deny check` clean. V136 handoff

### Session S184 — 2026-04-19 (guideStone Level 3 — Bare ALL PASS, BLAKE3 Checksums)

- **Exp 131 — guideStone Level 3 Evolution**: `neuralspring_guidestone` v0.2.0 upgraded from Level 2 (properties documented) to Level 3 (bare ALL PASS: 29/29 checks, P1-P5 certified)
  - **BLAKE3 CHECKSUMS**: `validation/CHECKSUMS` manifest — 15 validation-critical files checksummed via `primalspring::checksums`. P3 Self-Verifying: PARTIAL → CERTIFIED
  - **gen_checksums example**: `examples/gen_checksums.rs` generates manifest (feature-gated: `guidestone`)
  - **Structured output**: `v.section()` for Phase 1–4 headers. `print_banner()`. JSON output via `PRIMALSPRING_JSON=1`
  - **FAMILY_ID support**: Family-isolated socket discovery per v0.9.16 depot pattern
  - **Protocol tolerance**: `is_protocol_error()` classifies HTTP-on-UDS as SKIP (Songbird, petalTongue)
  - **primalSpring v0.9.16 integration**: checksums module, family-aware discovery, protocol tolerance
- 269 binaries, 0 clippy, 0 fmt, `cargo deny check` clean

### Session S181 — 2026-04-11 (Full Composition Evolution — Squirrel Routing, Tower Discovery, Tier 3 Validator)

- **30-capability surface** — `health.check`, `identity.get`, `mcp.tools.list` added to `ALL_CAPABILITIES`, niche `CAPABILITIES`, `capability_registry.toml`, and MCP tool definitions (27→30)
- **Squirrel inference routing** — `try_squirrel_route` dynamic fallback in `handlers.rs` for `inference.complete`/`embed`/`models` — discovers Squirrel via `inference.route` capability, forwards via JSON-RPC, falls back to stub on discovery failure
- **Tower Atomic startup discovery** — `tower.rs` module in `neuralspring_primal/` probes `BearDog` (security) + `Songbird` (discovery mesh) via `capability.security.attest`/`discovery.mesh.join`, reports Tower readiness at startup
- **Tier 3 `validate_composition_evolution`** — 5-phase coherence validator: capability surface completeness, deploy graph alignment, proto-nucleate IPC wiring, inference evolution readiness, health triad probes
- **`composed` feature gate** — `composed = ["primal"]` in Cargo.toml for composition-dependent validators
- **ToadStool discovery fix** — `compute.submit` → `compute.dispatch.submit` in `toadstool_client.rs`
- **Tolerance forensics** — `check_abs_or_rel` in `validation/mod.rs` now correctly records `ToleranceMode::Absolute` vs `Relative`
- **Deploy graph V131/S181** — version strings updated, `nest_atomic` in fragment list comment
- **Clippy clean** — `doc_markdown` backtick fixes in `tower.rs`, `handlers.rs`, `rpc.rs`; `equatable_if_let`, `redundant_closure_for_method_calls` in validator
- `docs/PRIMAL_GAPS.md` updated: Gap 1 (Squirrel routing wired), Gap 6 (Tower discovery wired), Gap 7 (fragment resolved)
- Full `cargo test --workspace` + `cargo clippy --workspace` green

### Session S180 — 2026-04-11 (Composition Evolution — Deployment Triad, MCP, Identity, Upstream Reconciliation)

- Full-spectrum audit against wateringHole ecosystem standards, primalSpring composition patterns, and plasmidBin deployment expectations
- **Deployment health triad** (`health.check`) per `DEPLOYMENT_VALIDATION_STANDARD.md` — combined liveness + readiness for benchScale/plasmidBin smoke tests
- **T4 discovery** (`identity.get`) per `ECOSYSTEM_COMPLIANCE_MATRIX.md` — primal name, niche, version, domain, license, capabilities
- **MCP tool listing** (`mcp.tools.list`) per hotSpring composition pattern — returns all 27 capabilities as discoverable tools
- **MCP tool parity** — `playGround/src/mcp_tools.rs` expanded from 19 to 27 definitions (added `provenance.*`, `primal.*`, `capability.list`, `compute.offload`)
- **Method normalization** — iterative multi-prefix strip (`neuralspring.`, `neural-spring.`, `neural_spring.`) per `SPRING_COMPOSITION_PATTERNS` §1
- **Deploy graph** V130/S180 — added `nest_atomic` fragment, `health.check`, `identity.get`, `mcp.tools.list` capabilities
- **primalSpring reconciliation** — pipeline graph: `neuralspring_primal` → `neuralspring`, `neural.health` → `health.liveness`; deploy graph: capability set aligned to actual 14+3 surface
- **plasmidBin refresh** — version `0.7.0` → `0.1.0`, domain `ml` → `science.learning`, capabilities from 2 stale `ml.*` to 30-capability surface
- **Clippy fix** — `#[expect(clippy::unwrap_used)]` on forge `coralreef_bridge.rs` test
- **PRIMAL_GAPS.md** — 6 new resolved items (R5–R10)
- V130 handoff

### Session S179 — 2026-04-11 (Composition Validation — Gap Reconciliation, Deploy Graph, Capability Surface)

- PRIMAL_GAPS.md reconciled (10 gaps, 4 resolved R1–R4)
- Deploy graph V129/S179 — germination nodes, bonding policy, capability expansion
- `ALL_CAPABILITIES` expanded to 26 entries, sync-tested against niche
- Version strings aligned to barraCuda v0.3.11

### Session S177–S178 — 2026-04-10 (NUCLEUS Composition Validation — Proto-Nucleate, Inference, Discovery)

- Proto-nucleate graph composition validator (`validate_nucleus_composition`) — validates bonding policy (Metallic/InternalNucleus), encryption tiers, capability coverage, 7-node proto-nucleate discovery sweep with honest skip (exit 2)
- Inference chain composition validator (`validate_inference_composition`) — validates inference.* capability registration, Squirrel discovery, neuralSpring→Squirrel→provider chain
- Capability-based primal discovery validator (`validate_primal_discovery`) — validates by_capability routing for 7 ecosystem primals, 5-tier socket discovery order
- Composition validation infrastructure (`src/validation/composition.rs`) — `discover_primal_socket()`, `json_rpc_call()`, `probe_liveness()`, `probe_capabilities()`, `call_capability()`, `BondType` enum, `exit_code_skip_aware()`, proto-nucleate node descriptor
- `inference.*` capability wiring across niche.rs, config.rs, handlers.rs, rpc_service.rs, mcp_tools.rs, capability_registry.toml
- NUCLEUS bonding policy constants in niche.rs (bond type, trust model, encryption tiers per atomic boundary)
- ecoBin build profile (release + ecobin with strip/LTO/codegen-units=1), harvest script for plasmidBin staging
- CI composition-validation job (handles exit 2 honest skip)
- barraCuda path correction (../../primals/barraCuda/) across all Cargo.toml files + CI checkout paths
- Precision enum exhaustiveness (12 tiers) in compile_shader_universal
- V127 handoff

### Session S176 — 2026-03-24 (Deep Audit — IPC Resilience, Environment Centralization, GPU Refactor)

- Clippy zero-warning gate restored: 6 test-code errors (similar_names, unwrap_used)
- Provenance environment centralization: 19 literal strings → `WDM_ENVIRONMENT` + `ANDERSON_MULTIAGENT_ENVIRONMENT`
- IPC resilience wired: RetryPolicy + CircuitBreaker → PetalTonguePushClient
- GPU module refactor: `src/gpu.rs` (714 LOC) → `src/gpu/mod.rs` (475) + `src/gpu/tests.rs` (238)
- Integration tests expanded 9→12, full 49/49 provenance coverage
- Documentation reconciliation: capabilities, pretrained models, tolerance commits, version strings, paths
- V126 handoff (V124/V125 archived)

### Session S175 — 2026-03-24 (Ecosystem Absorption — ValidationSink, Cast Deny, Provenance Integrity)

- `ValidationSink` trait + 5 implementations (StdoutSink, JsonSink, NdjsonSink, CollectingSink, SilentSink) — absorbed from wetSpring/airSpring/groundSpring convergence
- `cast_possible_truncation` + `cast_sign_loss` promoted warn → deny in workspace lints
- 4 provenance integrity tests (existence, headers, SPDX, content stability)
- Deploy graph bumped V124/S174; leverage guide refreshed
- 1,211 lib tests (+12 sink + 4 provenance), zero clippy/fmt/doc

### Session S174 — 2026-03-24 (Deep Audit Execution — Zero Debt, Provenance, Self-Knowledge)

- Zero `#[allow()]`: removed `#![allow(missing_docs)]` from error.rs, added 20 field docs; `#[allow]` → `#[expect]` in rpc.rs + 5 fossil files
- Tolerance fidelity: `check_rel` aligned with `ZERO_DETECTION`; `GPU_MULTI_OBJ_BESSEL_F64` constant; 4 upstream contract constants; `upstream_contract` registry category; centralized toadstool s93 locals; replaced all `2e-3` literals
- Self-knowledge: removed 3 dead `*_NAME_HINT` config re-exports; neutralized handler origins; gated petalTongue push behind env var; playGround clients → `primal_names::*`
- 49 Python provenance headers added to baseline scripts
- CONTRIBUTING.md + SECURITY.md created
- V124 handoff

### Session S172 — 2026-03-23 (Deep Evolution & Ecosystem Absorption)

- DeviceCapabilities migration complete (11 files, last spring to converge)
- Workspace lint inheritance: [workspace.lints] single source of truth
- 163 playGround missing-docs resolved
- normalize_method IPC absorption from barraCuda
- 3 validation binaries smart-refactored by responsibility (942→209, 913→189, 900→137 max LOC)
- Config centralization: 8 env var names in config.rs
- #[allow]→#[expect] complete across workspace
- ~1,385 tests, 0 clippy, 0 fmt, 0 doc warnings

### Session S173 — 2026-03-24 (Deep Debt: Typed Errors, Module Decomposition, CI Hardening)

- `thiserror` typed error hierarchy: `GpuError`, `TensorError`, `ParseError`, `Error`
- Migrated `gpu.rs` and `gpu_ops/reduction.rs` from `Result<T, String>` to typed errors
- Smart module decomposition: `nucleus_pipeline` (5 files), `glucose_prediction` (5 files), `immunological_anderson` (+2 submodules)
- barraCuda `default-features = false` with explicit feature selection (dropped unused domain-pde/snn/vision)
- cargo-deny supply chain audit added to CI
- IPC smoke test in CI: builds primal, sends `health.liveness` over Unix socket
- `rustfmt.toml` with explicit edition 2024 / max_width 100
- JSON-RPC dead code evolved: `INVALID_REQUEST`/`INTERNAL_ERROR` wired to dispatch
- `_jsonrpc` → `jsonrpc_version` (proper field naming)
- `Measured` visualization variant wired to env-var runtime selection
- SciPy version drift fixed (1.14.1 → 1.15.3)
- `_provenance` metadata added to `mlp_baseline.json`, `baseline_values.json`
- Coral forge shader absorption plan documented in EVOLUTION_MAPPING.md
- ~1,385 tests, 0 clippy, 0 fmt, 0 doc warnings

**Pattern**: Following hotSpring's `experiments/00X_NAME.md` convention.

Each experiment journal records: date, hardware, motivation ("why"),
procedure ("what"), findings, and surprises. This is the narrative
complement to the quantitative checks in `CONTROL_EXPERIMENT_STATUS.md`.

---

## Journal Index

| ID | Title | Date | Key Finding |
|----|-------|------|-------------|
| 001 | Phase 5a GPU Tensor Validation | Feb 21-22, 2026 | S-15/S-16 bugs in BarraCUDA |
| 002 | BarraCUDA CPU vs GPU Parity | Feb 20-21, 2026 | 7 domains, `matmul`/`transpose`/`tanh`/`add` |
| 003 | Fused Pipeline Scaling | Feb 19-20, 2026 | 46-78x speedup via single-encoder dispatch |
| 004 | GPU Dispatch Overhead Characterization | Feb 19, 2026 | 1.5ms crossover point (GPU > CPU) |
| 005 | L2 Megabatch Complexity Boundary | Feb 19, 2026 | GPU wins at 200x1000+ |
| 006 | Phase 5b Full-Stack Buildout | Feb 22, 2026 | ALL GREEN: bC 96%, gT 92%, xD 100% |
| 007 | Session 39 ToadStool Sync | Feb 22, 2026 | 5 shaders absorbed upstream, S-13 fixed, Conv2D/Pool available |
| 008 | Upstream BarraCUDA Rewiring | Feb 22, 2026 | 6 bio ops + f64 HMM wired, 0.92–1.16× overhead |
| 009 | Dual-Path Parity & Spectral Theory | Feb 22, 2026 | 6/6 bit-identical, spectral 14/14, ReduceScalarPipeline |
| 010 | Capability-Based Dispatch & Cross-Eigensolver | Feb 22, 2026 | 12 validators use `dispatch_1d`, eigh vs Sturm 2.89e-15 |
| 011 | Session 42 Deep Audit — Code Quality & Debt Resolution | Feb 22, 2026 | 264 lib + 9 integration, all fmt/clippy/doc clean, tolerances split, GPU helpers deduplicated |
| 012 | ToadStool Sync — d45fdfb3 → 5437c170 (10 commits) | Feb 22, 2026 | 10-kernel bench (0.72–1.10×), 10/10 upstream parity (3 bit-identical), LeNet-5 full bC 13/13, cross-spring lineage |
| 013 | Session 43 — Experiment Buildouts, CPU/GPU Parity, Mixed Hardware | Feb 22, 2026 | 4 new WGSL shaders (18/18), 5 upstream wrappers (41/41), CPU/GPU parity (17/17), mixed-hardware dispatch (16/16+16/16) |
| 014 | Session 44 — Multi-GPU Portability, Benchmarks, Reverse Pipeline | Feb 23, 2026 | 131/131 on RTX 4070 + TITAN V NVK, 178.5× Rust vs Python, 2 bC bugs fixed, 4 new validators (30/30) |
| 015 | Session 45 — Pure GPU Promotion Phase A | Feb 23, 2026 | 27 CPU→GPU promotions via Dispatcher, gpu_ops + gpu_dispatch modules, 27/27 PASS |
| 016 | Session 46 — Pure GPU Promotion Phase B | Feb 23, 2026 | 11 more ops: HMM backward/Viterbi, meta-pop stats, replicator, Hill activation. 20/20, ~90% GPU |
| 017 | ToadStool Sync — 5437c170 → 6ee71f07 (2 commits) | Feb 23, 2026 | SNP/ODE/Jacobi/loop_unroller fixes. Zero neuralSpring impact. 133/133 PASS. |
| 018 | Session 49 — Deep Debt Audit | Feb 23, 2026 | gpu_or_cpu dispatch helper, exit_no_gpu, baseline_path, 0 clippy/doc warnings |
| 019 | Session 50 — baseCamp Biophysical AI Interpretability | Feb 24, 2026 | 5 modules, 82/82 PASS, 459 lib tests, GPU evolution candidates identified |
| 020 | Session 51 — Code Quality Evolution & Documentation Refresh | Feb 24, 2026 | gpu_dispatch refactored, 47 float comparisons evolved, 7 inline guards centralized, 92.9% coverage |
| 021 | Session 52 — ToadStool Sync & Cross-Spring Benchmarking | Feb 24, 2026 | 6 shaders absorbed, `level_spacing_ratio` rewired, `argmax_dim`/`softmax_dim` gaps closed |
| 022 | Session 52b — S-17 HillGate f64 `pow()` Fix | Feb 24, 2026 | `pow(f64)` crashes NVVM/NAK; polyfill fix 18/18 PASS both GPUs |
| 023 | Session 54 — baseCamp Experiment Expansion & GPU Workload Validation | Feb 24, 2026 | 82→114 CPU + 14 GPU = 128/128, `validate_basecamp_gpu`, CPU↔GPU sub-epsilon parity |
| 024 | Session 55 — BarraCUDA CPU vs GPU Dispatch + metalForge Mixed Hardware | Feb 24, 2026 | `mixed_dispatch()` wired, 16/16 compute dispatch + 14/14 mixed hardware, 141/142 all green |
| 025 | Session 56 — ToadStool S53 Sync, Upstream Rewiring, Dispatch Validation | Feb 24, 2026 | 4 functions rewired, 89 new checks, metalForge PCIe tiers validated |
| 026 | Session 58 — Cross-Spring Dispatch Rewiring + GpuDriverProfile | Feb 24, 2026 | 7 Dispatcher methods rewired, GpuDriverProfile wired, 11 total rewired |
| 027 | Session 59 — S54-S59 Absorption Cycle: Library + Dispatch Rewiring | Feb 24, 2026 | 5 more rewires (ESD, MP, rank, gelu, hmm\_forward), 16 total, 3 dead WGSL removed |
| 028 | Session 60 — Cross-Spring Evolution Benchmark Validation | Feb 24, 2026 | 22/22 cross-spring checks, Variance 2.46×, Entropy 2.59×, 482 lib tests |
| 029 | Session 61 — Deep Code Quality Sweep & Barracuda Evolution Handoff | Feb 25, 2026 | 501 lib tests, 93.17% coverage, 101+ tolerances, 13 property tests, 0 clippy warnings |
| 030 | Session 62 — ToadStool S62 Sync: S-03b Resolved, 21/21 Shaders Absorbed | Feb 25, 2026 | S-03b MHA fixed upstream, evolved/mha.rs → thin wrapper, 21/21 shaders absorbed, 500 lib tests |
| 031 | Session 63 — BandwidthTier Wiring + Cross-Spring Benchmark Suite | Feb 25, 2026 | BandwidthTier + NVK guard wired, Variance 3.49×, Entropy 2.56×, 22/22 cross-spring, 145/146 validate_all |
| 032 | Session 64 — Forge Evolution: Substrate Discovery + Workload Tracking + Write-Phase Extensions | Feb 25, 2026 | forge v0.2.0: substrate/probe/inventory/workloads (hotSpring/wetSpring pattern), chi_squared_f64.wgsl + kl_divergence_f64.wgsl, 23 shaders, 43 forge tests, 20 absorbed / 6 local / 2 CPU-only |
| 033 | Session 66 — Phase C GPU Promotion: HMM Chains, FST, Introgression | Feb 25, 2026 | 6 new Dispatcher methods, 3 new gpu_ops (pairwise_fst, global_fst, HMM chains), validate_gpu_phase_c 18/18 PASS, ~97% GPU, 201.7× Python speedup, 25/25 baselines zero drift |
| 034 | Session 67 — CPU Math Parity: Rust vs Python Cross-Language Validation | Feb 25, 2026 | generate_cpu_references.py → JSON, validate_cpu_math_parity 39/39 PASS (1e-10 tol), 9 primitives + 9 paper kernels + 6 Dispatcher cpu_only, proves BarraCUDA CPU = Python/NumPy |
| 035 | Session 67b — Dispatch Tier Benchmarks: Library → CPU Dispatch → GPU | Feb 25, 2026 | bench_dispatch_tiers: 9/10 ops ≤1.04× CPU dispatch overhead, per-call GPU driver-bound for small workloads, motivates pipeline batching |
| 036 | Session 68 — Deep Debt Audit: Quality Gates, Tolerance Centralization, Module Refactoring | Feb 25, 2026 | 104+ tolerances, zero ad-hoc magic numbers, zero bare `unwrap()`, tolerances module split (CPU/GPU), gpu_dispatch test serialization, 90.43% coverage |
| 037 | Session 69 — Validator Shader Rewiring + Cross-Spring Benchmarks | Feb 25, 2026 | 6 validator shader sources → upstream constants, bench 10/10 ≈ or ~, cross-spring provenance map, V32 handoff (later superseded by V38) |
| 038 | Session 70 — Deep Audit II: Coverage Evolution, Macro Refactoring, BarraCUDA Inventory | Feb 25, 2026 | 93.5% coverage (580 tests), tolerance_registry! macro (891→257 lines), gpu_dispatch split (1332→860+483), streaming I/O, 100% SPDX, Python test fixes, V33 handoff |
| 039 | Session 71 — Deep Audit Execution: Tolerance Standardization & Smart Refactoring | Feb 25, 2026 | 150+ tolerance replacements across 21 files, gpu_dispatch/mod.rs 862→304 lines, dependency audit: all Pure Rust |
| 040 | Session 72 — ToadStool Full Sync: 47 Commits Reviewed, All Shortcomings Resolved | Feb 25, 2026 | 47-commit review (S39–S62), ALL 17 shortcomings RESOLVED upstream, 9 new APIs, V35 handoff |
| 041 | Session 73 — Cross-Spring Rewiring: Upstream Tensor APIs + Benchmarks | Feb 26, 2026 | 4 upstream rewires (softmax_dim, argmax_dim, fst_variance_decomposition), 39/39 validator PASS, cross-spring lineage benchmarks, V36 handoff |
| 042 | Session 74 — Pure GPU All-Domains + Cross-System Dispatch + Evolution Tier Benchmarks | Feb 26, 2026 | 9-domain GPU validator 10/10 PASS, cross-system dispatch 46/46 PASS, evolution-tier benchmark, 149/150 validate_all |
| 043 | Session 75 — ToadStool S60–S65 Upstream Sync: Stats Rewiring + Cross-Spring Benchmarks | Feb 26, 2026 | 4 commits reviewed (234 files), 9 functions rewired to barracuda::stats (r², rmse, nse, dot, l2\_norm, shannon), 4 validators fixed, cross-spring evolution benchmark (15/15 PASS), **150/150 validate_all**, 30 total rewires |
| 044 | Session 76 — Modern BarraCUDA Rewiring + Benchmark Validation | Feb 26, 2026 | +2 pearson\_correlation rewires (meta\_population), full benchmark sweep (10/10 upstream parity, 3.20× variance, 2.24× Shannon, 1.36× Pearson cross-spring f64), **150/150 validate_all**, 32 total rewires |
| 045 | Session 77 — WDM Surrogates + baseCamp GPU Pure + coralForge Shaders | Feb 26, 2026 | 3 WDM Python baselines (nW-01 transport, nW-02 EOS via Militzer FPEOS, nW-04 transfer learning), `wdm_surrogate.rs` module + 2 Rust validators (CPU + BarraCUDA GPU), `validate_basecamp_gpu_pure` (5/5 sub-theses on GPU with scalar readback), `bench_basecamp_gpu_pure`, 9 new f64 WGSL shaders for coralForge (layer\_norm, GELU, sigmoid, SDPA scores/softmax/apply, triangle mul outgoing/incoming, triangle attention), 604 lib tests |
| 046 | Session 78 — ToadStool S66 Absorption: Stats Rewiring + Shader Convention Alignment | Feb 26, 2026 | Deep ToadStool S66 review, 6 function rewires (mae → `barracuda::stats::mae`, shannon → `shannon_from_frequencies`, hill×2 → `barracuda::stats::hill`, l2\_distance → `l2_distance_dispatch`, complexity → `fit_linear`), all 9 metalForge f64 shaders refactored to `compile_shader_df64` convention (`Df64` struct, `df64_add`, `two_prod`), variance population/sample clarification, V42 handoff |
| 047 | Session 79 — Complete Cross-Spring Rewiring + Comprehensive Validation + V43 Handoff | Feb 26, 2026 | `validate_cross_spring_evolution` expanded to 52/52 PASS (was 39/39), `bench_cross_spring_evolution` expanded to 19/19 PASS (was 15/15), full cross-spring provenance documentation (airSpring stats, wetSpring bio, hotSpring precision, all flowing through ToadStool), V43 handoff with complete absorption story, 38 total function rewires + 6 shader sources |
| 048 | Session 80 — Comprehensive Debt Audit and Coverage Expansion | Feb 26, 2026 | 604 lib tests, 93.5% coverage, wdm_surrogate 97.6%, basecamp 90.6%, 4 magic numbers→tolerances, 16 unwrap eliminated |
| 049 | Session 81 — Deep Debt Evolution | Feb 26, 2026 | 25 new tolerances (129+), spectral_entropy→barracuda (39th rewire), cross-platform probe, PyTorch seeding |
| 050 | Session 82 — Titan V Pure Rust Pipeline Validation | Feb 26, 2026 | 384/384 GPU checks on NVK GV100, `fma(f64)` shader fix, zero RTX 4070 regressions |
| 051 | Session 83 — ToadStool S68 Universal Precision Sync | Feb 26, 2026 | 22 commits synced, 5 shader imports fixed, variance_ddof gap closed, 150/150 validators PASS |
| 052 | Session 84 — Cross-Spring Benchmark + Lineage Documentation | Feb 26, 2026 | Five-spring provenance map, 28/28 bench PASS, 5 new S68 APIs benchmarked, GPU dispatch provenance validated |
| 053 | Session 85 — Doc Sweep + V49 Handoff | Feb 26, 2026 | All stale counts fixed (580→604, 163→166, 107→129+), baseCamp sub-theses updated through S85, V49 handoff with cross-spring learnings, Hamming regression flagged |
| 054 | Session 86 — WDM Surrogate Buildout (nW-01, nW-02, nW-04) | Feb 26, 2026 | 3 WDM Python baselines + 2 Rust validators, `wdm_surrogate.rs`/`wdm_transport.rs`, 611 lib tests, 154/154 PASS |
| 055 | Session 87 — WDM Queue Closed (nW-03, nW-05) | Feb 26, 2026 | LSTM reservoir + ESN classifier, `wdm_sqw.rs`/`wdm_esn.rs`, 623 lib, 156/156 PASS |
| 056 | Session 88 — df64 Core Streaming: coralForge Evolution | Feb 27, 2026 | 15 WGSL shaders evolved to f64 buffers + df64 compute, 37/37 sovereign GPU, 158/158 validate\_all, V52 handoff |
| 057 | Session 88+ — Publication Experiments: Exp-050/052/053 | Feb 27, 2026 | Training trajectory spectral (Py 11/11, Rs 12/12), Hessian eigenanalysis (Py 8/8, Rs 14/14), Anderson multi-agent (Py 11/11, Rs 18/18). Papers A/C/D data ready. 163/163 validate\_all. V53 ToadStool absorption handoff |
| 058 | Session 88+ — Barracuda Evolution Audit & Deep Debt Reduction | Feb 27, 2026 | Barracuda usage audit (90+ imports, 39 rewires, zero duplicate math). 18 unwrap\_or\_else → expect, 11 manual loops → idiomatic iterators. Control matrix verified. V54 ToadStool handoff |
| 059 | Session 88+ — Publication Experiment GPU Buildout & Control Validation | Feb 27, 2026 | 4 new GPU validators: Exp-050 (9/9), Exp-052 (10/10), Exp-053 (11/11), Pipeline+metalForge (13/13). BatchIprGpu pure pipeline, Dispatcher CPU↔GPU parity, mixed-hardware routing. WDM SQW JSON fix (0/1→26/27). 167 binaries, 166/167 validate\_all |
| 060 | Session 88+ — biomeOS NUCLEUS Integration: neuralSpring as Science Primal | Feb 27, 2026 | biomeOS capability registry: 7 neuralSpring science capabilities registered. neuralspring\_primal JSON-RPC server binary (primal feature gate). Spectral pipeline graph for biomeOS orchestration. validate\_biomeos\_spectral: 29/29 PASS (IPR parity 1e-12, Hessian eigenvalues exact, full round-trip). PrimalCapability::science() added to biomeos-types |
| 061 | Session 88+ — NUCLEUS Compute Dispatch & ToadStool Absorption Readiness | Feb 27, 2026 | NUCLEUS atomics 39/39 PASS (Tower/Node/Nest), ToadStool absorption readiness 294/294 PASS (CPU+GPU+batch+mixed), publication mixed-hardware 43/43 PASS (PCIe bridge, substrate routing). 169/170 validate\_all |
| 062 | Session 88+ — Phase 4 WGSL Shader Validation & ToadStool Streaming Pipeline | Feb 27, 2026 | Phase 4 WGSL shaders 22/22 (HMM backward/Viterbi, matrix correlation, linear regression — direct dispatch). ToadStool streaming spectral pipeline 28/28 (batch eigensolve→IPR, Anderson disorder sweep, Dispatcher parity). 172 binaries, 171/172 validate\_all |
| 063 | Session 88+ — ToadStool `e96576ee` Sync: Universal Precision + Upstream Rewire | Feb 27, 2026 | `compile_shader_f64_hybrid` rewired to upstream `compile_shader_df64`. ToadStool: 703 WGSL all f64 canonical, universal precision (F16/F32/F64/DF64), 4176+ tests. LogSumExp/PairwiseDistance/BatchedEighGpu confirmed upstream. Pin updated across 17 docs. 171/172 validate\_all. V56 handoff |
| 064 | Session 88+ — Modern Rewire: Cross-Spring GPU Evolution Benchmarking | Feb 27, 2026 | 3 high-impact rewires: `pairwise_l2_matrix_gpu`→`PairwiseL2Gpu` (1 dispatch vs O(n²)), `geographic_distance_matrix_gpu`→`PairwiseL2Gpu`, `disorder_sweep_gpu` IPR→`BatchIprGpu`. `bench_modern_rewire` 23/23 PASS. Cross-spring provenance tracked: hotSpring precision→eigensolve, wetSpring bio→diversity, neuralSpring ML→pairwise. 173 binaries, 172/173 validate\_all |
| 065 | BarraCUDA CPU Parity & GPU Portability | Feb 27, 2026 | Cross-language benchmark: Python/NumPy vs pure Rust (83.6× geomean), CPU→GPU portability (7 domains), ToadStool streaming (25+9=34 checks) |
| 066 | Session 89 — Dispatch Parity, Mixed-Hardware Dispatch, Upstream BarraCUDA Wiring | Feb 27, 2026 | +3 upstream BarraCUDA ops (HillGateGpu, MultiObjFitnessGpu, SwarmNnGpu), NPU substrate type, dispatch parity 30/30, mixed-hardware dispatch 47/47, 177/177 validate\_all, V60 handoff |
| 067 | Sessions 92–93 — nF-03 AlphaFold3 Phases A+B+C + Deep Debt Evolution | Feb 28, 2026 | Diffusion (Py 29/29, Rs 26/26), Pairformer (Py 14/14, Rs 13/13), Confidence heads (Py 19/19, Rs 16/16). dispatch\_ops.rs split 7 domain files. 201 binaries, 189/189 validate\_all, 685 lib tests |
| 068 | Session 94 — coralForge Rename + Deep Debt Resolution | Feb 28, 2026 | sovereign\_folding+structure\_module→coral\_forge, 5 domain tolerance guards, 24 expect→require!, cast safety, 34 provenance docs, dependency analysis. 139+ tolerances, 0 clippy, 0 doc warnings |
| 069 | Session 97c — nF-03 bC Tier Closure + CPU↔GPU Domain Parity + metalForge NUCLEUS | Feb 28, 2026 | BarraCUDA CPU 3/3 coralForge (AF3 primitives), WDM+coralForge CPU↔GPU parity 39/39, metalForge NUCLEUS 41/41, V64 handoff. 209 binaries, 197/197 validate\_all, 3450+ checks |
| 070 | Session 98 — coralForge nF-03 AlphaFold3 GPU Tier Closure | Mar 1, 2026 | AF3 diffusion GPU 14/14, Pairformer GPU 12/12, pure GPU 24/24, cross-spring bench 40/40, V65 handoff. 211 binaries, 199/199 validate\_all, 3490+ checks |
| 071 | Session 99 — NUCLEUS Local Integration + nS-01 Real Data Extension | Mar 1, 2026 | Primal handoffs (NestGate V1, biomeOS V1, Songbird V1). weight\_loader.rs (safetensors). validate\_weight\_spectral\_real 12/12 PASS. NUCLEUS Tower on Eastgate: BearDog healthy, neuralSpring primal 11 capabilities registered, NestGate forward fails gracefully. 216 binaries, 200/200 validate\_all, 3500+ checks |
| 072 | Session 100 — Deep Debt Execution + Cross-Spring Rewiring | Mar 1, 2026 | Hardcoded `"nestgate"`→capability-based discovery. 4 unused deps removed (biomeos-primal-sdk, uuid, chrono, log). Clippy pedantic+nursery zero warnings across all targets. +19 tests (anderson\_localization +10, basecamp +8, bench refactored). hotSpring proxy.rs→bandwidth/condition/phase in WeightSpectralResult. GPU ESN via barracuda Tensors. V67 ToadStool handoff. 218 binaries, 746 lib tests, 3550+ checks |
| 073 | Session 101 — ToadStool S71 Pin Bump + GPU Stats Parity | Mar 1, 2026 | ToadStool pin `1dd7e338`→`8dc01a37` (6 commits: ComputeDispatch migration, DF64 transcendentals gamma/erf/trig/hyperbolic, pure math shaders, ~9000 lines removed). GPU stats parity: KimuraGpu CPU↔GPU diff 1.11e-16, HistogramGpu correct bins. 2 upstream shader bugs discovered: `bitcast<f64>` naga validation failure (JackknifeMeanGpu), `enable f64` parse error (HargreavesBatchGpu). V68 ToadStool handoff. 219 binaries, 746 lib tests, 3560+ checks |
| 074 | Session 102 — Nautilus Shell Cross-Spring Bridge | Mar 1, 2026 | hotSpring brain arch → bingoCube Nautilus Shell → neuralSpring `SpectralNautilusBridge`. Feed-forward evolutionary reservoir as ESN alternative. DriftMonitor integration, concept edge detection, JSON serialization roundtrip. 27/27 PASS. 220 binaries, 753 lib tests, 3590+ checks |
| 075 | Session 103 — Doc Sweep + V69 Handoff + BarraCUDA Usage Review | Mar 1, 2026 | Comprehensive stale-count audit (25 findings, all fixed). V69 ToadStool handoff: Nautilus bridge + BarraCUDA usage inventory (198 import sites, 58+ stats functions, 20+ submodules). V68 archived. ecoPrimals/whitePaper/gen3/baseCamp/ updated. Debris sweep: 0 orphan modules, 0 TODO/FIXME, 0 empty dirs, 0 unused deps. Cross-spring evolution map documented |
| 076 | Session 104 — Full Validation Chain + 3 BarraCUDA Fixes + NUCLEUS Tower | Mar 2, 2026 | **202/202 validate\_all PASS** (0 FAIL, was 197/202). 3 barracuda fixes: FFT buffer selection (24/24, was 19/24), `enable f64;` naga strip (Wright-Fisher 4/4, was panic), `asin_df64` iterative confirmed (coral forge 16/16, was panic). NUCLEUS Tower socket path fix (22/22+29/29). 39/39 Python drift check (zero baseline drift). 90.49% llvm-cov. All GPU pipelines green. Mixed hardware 47/47+43/43. V70 handoff |
| 077 | Session 109 — Deep Debt Resolution & Coverage Push | Mar 2, 2026 | 861 lib tests (was 826), 90%+ coverage, 50+ inline tolerances→named constants, production unwrap/unreachable eliminated, tests\_cpu refactored (950→713+253), V72 handoff. 226 binaries, 202/202 validate\_all |
| 078 | Session 110 — Control Validation & Parity Buildout | Mar 2, 2026 | 4 bug fixes (BP chain length, matmul orientation, eigenvalue variance, ESN error string), +11 dispatch parity checks, +6 ToadStool compute parity, +5 biomeOS graph coordination. 207/207 validate\_all |
| 079 | Session 111 — Paper Queue CPU Benchmark Buildout & Full Pyramid Validation | Mar 2, 2026 | CPU bench expanded 11→14 domains (Papers 013, 023, 025). 3 new Python bench scripts. 31/31 PASS, 38.6× geomean. Full 10-tier pyramid validated. V73 handoff |
| 080 | Session 112 — ToadStool S86 Rewire + Nautilus Absorption | Mar 2, 2026 | Pin f97fc2ae→2fee1969 (7 commits). `bingocube-nautilus` dep removed → `barracuda::nautilus`. DriftMonitor API migrated. validate\_toadstool\_s86\_rewire 27/27 PASS. 208/208 validate\_all. V74 handoff |
| 081 | Session 113 — Cross-Spring S86 Evolution Benchmark + Modern Validation | Mar 2, 2026 | validate\_modern\_cross\_spring 57→68/68 PASS. bench\_cross\_spring\_modern 10→14/14 PASS. 6 cross-spring provenance chains. 5 ET₀ methods benchmarked. Nautilus brain/drift/bridge benchmarked |
| 082 | Session 114 — Pure GPU Pyramid Complete (15/15 Phase 0++) | Mar 2, 2026 | validate\_gpu\_pure\_workload\_all 10→13/13 PASS (+SwarmNnGpu, Rk45AdaptiveGpu, HillGateGpu). Full validation pyramid green: Py 15/15, bC CPU 31/31 (39×), bC GPU 15/15, Pure GPU 13/13, metalForge 46+47/93. 208/208 validate\_all |
| 083 | Session 115 — CPU↔GPU Dispatch Parity + ComputeDispatch + NUCLEUS PCIe | Mar 2, 2026 | dispatch parity 30→53/53 (+8 bio/ODE/HMM ops), ComputeDispatch bridge 14/14 (Dispatcher↔barracuda::dispatch), NUCLEUS PCIe bypass 38/38 (Tower→Node→Nest + biomeOS graph). 210/210 validate\_all |
| 084 | Session 116 — ToadStool S87 Sync (Deep Debt Evolution) | Mar 2, 2026 | S87 (`2dc26792`): deep debt, FHE shader fixes, CPU ungating, unsafe audit, gpu\_helpers refactor. 18/18 S87 sync, 844+ WGSL shaders. 211/211 validate\_all |
| 085 | Session 117 — Cross-Spring Shader Evolution & Provenance Benchmark | Mar 2, 2026 | 42/42 cross-spring evolution validator (5 springs → ToadStool S87), 15/15 provenance bench. softmax/gelu/matmul: local CPU == barracuda::dispatch == Dispatcher GPU. 212/212 validate\_all, 232 binaries |
| 086 | Session 119 — Deep Lint Evolution & Shared Validation Helpers | Mar 3, 2026 | 271 `#[allow(` → `#[expect(` conversions, 477+ unfulfilled lints removed, 4 shared helpers extracted, 13 bins migrated, 869 lib tests, 0 production `#[allow(` |
| 087 | Session 120 — Deep Debt Audit + CI Hardening + Idiomatic Evolution | Mar 3, 2026 | Zero `#[allow(` remaining, `--all-features` CI, production `mul_add`, 18 test warnings resolved, quality gates aligned. V80 handoff |
| 088 | Session 121 — SimpleMlp Rewire + HMM f64 ComputeDispatch | Mar 4, 2026 | WDM surrogates → `SimpleMlp` (~300 LOC eliminated), HMM Viterbi → f64 ComputeDispatch. 80/80 S121 rewire + 28/28 cross-spring modern. 46 upstream rewires. V81 handoff |
| 089 | Session 133 — metalForge PCIe P2P + NpuToGpuP2P Substrate | Mar 9, 2026 | `PcieBridge::transfer_buffer_strategy()` selects P2P vs CPU-staged. `TransferStrategy` enum. `NpuToGpuP2P` variant + `mixed_substrate_p2p()` for P2P-aware routing. `validate_nucleus_tower` 22/22 PASS added to feature-gated `validate_all`. 43+38+22 NUCLEUS PASS |
| 090 | Session 133 — biomeOS Pipeline DAG + Graph Coordination | Mar 9, 2026 | `metalForge/forge/src/graph.rs`: `StageNode`, `PipelineGraph` (Kahn topo sort), `PipelineExecution`. 3 canonical pipelines (spectral diamond, popgen linear, folding linear). Cycle/duplicate/dangling validation. 15 graph unit tests. `validate_biomeos_graph` 32/32 PASS + `validate_biomeos_spectral` 29/29 PASS |
| 091 | Session 133 — petalTongue StreamSession + Full IPC Integration | Mar 9, 2026 | `StreamSession` with backpressure awareness + `SessionStats`. `push_replace()` + `query_capabilities()` added. IPC buffer 4KB→64KB. `validate_petaltongue_scenarios` 31/31 PASS (scenarios + streaming + mock socket roundtrips). 5 scenario builders + `full_study()` confirmed. 46 visualization unit tests |
| 092 | Session 134 — Deep Debt: activation consolidation, tolerance promotion, 91.66% coverage | Mar 9, 2026 | 7 activations→primitives, 16+ tolerances promoted, 0 clippy pedantic, 91.66% coverage |
| 093 | Session 135 — petalTongue Visualization Evolution: 12 domain scenarios, live dashboard | Mar 9, 2026 | 7 new scenario builders (HMM, game theory, WDM, glucose, immunological, population, loss landscape). All 8 DataChannel types exercised. TrainingVisualizer for live spectral streaming. full_study() 12-track combiner. neuralspring_live_dashboard binary. 56/56 petalTongue PASS |
| 094 | Session 142 — Upstream Rewire + `enable f64;` PTXAS Fix + Cross-Spring Evolution | Mar 10, 2026 | Sprint 2 absorption (activations, fused\_ops\_healthy). `enable f64;` PTXAS regression diagnosed: NVIDIA Ada Lovelace silently returns zeros for fused f64 ops when directive present. Fix: strip directive in `pipeline_cache.rs`. 5 fused ops restored. HMM fused path workaround (0.0 detection → per-step fallback). DF64 tolerance characterized (1.7e-5 at N=1008). Dispatch parity: 48/55 → 55/55. V95 handoffs (toadStool/barraCuda + coralReef) |
| 095 | Session 142 — Paper 027: ML Digestion Prediction (Wang/Liao 2020) | Mar 10, 2026 | ESN reservoir (512 neurons, 2-step recurrence) predicts biogas yield from operational parameters (T, pH, OLR, HRT, VS/TS). Additive process model with T×OLR interaction. R²=0.91 train, R²=0.84 test (RMSE=8.1 mL/gVS). Isomorphic thesis: same ESN architecture as nW-05 (WDM regime), different domain (bioprocess engineering). Py 9/9, Rust 11 lib tests, CPU 36/36, bC/gT 23/23 PASS. GPU↔CPU diff ≤7.1e-5. 27th paper complete — full paper queue closed |
| 096 | Session 139 — Visualization Evolution + Deep Debt | Mar 10, 2026 | 4 new petalTongue scenario builders, `full_study()` 12→16 tracks, ecosystem dashboard. `config.rs` centralizes primal identity. 968→1048 lib tests |
| 097 | Session 143 — Digester×Anderson Coupling (Extension P17) | Mar 10, 2026 | ESN digester prediction × Anderson localization. Disorder W inversely correlates with ESN accuracy (r=-0.87). Py 17/17, CPU 55/55, GPU 22/22 PASS |
| 098 | Session 143 — Isomorphic Reservoir Ensemble (Extension P18) | Mar 10, 2026 | ESN+LSTM glucose+LSTM weather spectral universality: eff_dim CV=0.003, spacing ratios [0.48–0.50] Wigner-like. Py 17/17, CPU 35/35, GPU 13/13 PASS |
| 099 | Session 143 — WDM Ensemble Quorum Sensing (Axis 2) | Mar 10, 2026 | Surrogate disagreement → Anderson disorder → localization. Snowdrift QS dynamics: low-W promotes cooperation. Py 11/11, CPU 81/81, GPU 7/7 PASS |
| 100 | Session 143 — HMM Introgression on NN Layers (Axis 2) | Mar 10, 2026 | PhyloNet-HMM detects anomalous NN weight layers. TPR=0.97, FPR=0, LLR>0. Isomorphic thesis: genomic algorithm works on neural networks. Py 11/11, CPU 15/15, GPU 6/6 PASS |
| 101 | Session 143 — Attention Anderson Spectral (Axis 2) | Mar 10, 2026 | Attention quality → Anderson spectral properties. Higher quality → lower IPR (delocalized). Py 10/10, CPU 34/34, GPU 6/6 PASS |
| 102 | Session 144 — petalTongue Composition Visualization + NUCLEUS Pipeline | Mar 10, 2026 | 5 scenario builders, `composition_study()` 21-track combiner, `composition_pipeline()` 6-stage DAG, `nucleus_pipeline` Tower→Node→Nest executor. 27 new tests. 1112 lib, 73 forge |
| 103 | Session 145 — GPU-accelerated eigensolve pipeline | Mar 11, 2026 | Eigensolve via Dispatcher, mixed-substrate routing |
| 104 | Session 145 — Batched spectral analysis | Mar 11, 2026 | Batched spectral validation |
| 105 | Session 145 — Sovereign compile validation | Mar 11, 2026 | Sovereign compile pipeline |
| 106 | Session 145 — Mixed-hardware composition pipeline | Mar 11, 2026 | Mixed hardware composition validation |
| 107 | Session 151 — Deep Audit: ecoBin Compliance, Capability Discovery, Tolerance Centralization | Mar 15, 2026 | `openssl-sys`/`native-tls` eliminated (`reqwest`→`rustls-tls`). IPC clients evolved to `discover_by_capability()`. 12 hardcoded tolerances→named constants. 4 `#[expect()]` reasons upgraded. 3 rustdoc warnings fixed. `mock_response`→`accept_and_reply`. metalForge bridge→biomeOS 5-tier socket resolution. V102 handoff. 1115+73+61 tests, 0 clippy (pedantic+nursery), 0 doc warnings |
| 108 | Session 152 — Deep Debt Execution: Tolerance Centralization, Capability Discovery, Shared Infrastructure | Mar 15, 2026 | 15+ tolerance literals→named constants (`IPR_CROSS_PYTHON` added). `PrimalClient`→capability-based discovery. coralReef bridge→capability-first. `BIOMEOS_SOCKET_SUBDIR` constant. `validate_tensor_binary` + `gen_test_f64` shared helpers. playGround test tolerances named. V103 handoff. 1115+73+61 tests, 0 clippy, 0 doc warnings |
| 109 | Session 153 — Comprehensive Ecosystem Audit + Deep Debt Execution | Mar 15, 2026 | Full 11-dimension audit against wateringHole standards. Zero clippy (pedantic+nursery) across all 3 workspace crates. `ALL_CAPABILITIES` unified into `config.rs`. `validate_gpu_eigensolve_pipeline`→`ValidationHarness`. 3 new tolerances. 3 `fn sigmoid` wrappers→`primitives::sigmoid`. playGround lint alignment. `#![forbid(unsafe_code)]` on forge. `BaselineProvenance::expected_source()`. 4 new GPU tests. V104 handoff. 1290 tests, 0 warnings |
| 110 | Session 154 — Niche Deployment Architecture + Cross-Spring Absorption | Mar 15, 2026 | `src/niche.rs` (22 capabilities, airSpring pattern). `graphs/neuralspring_deploy.toml` (5-phase biomeOS deploy, groundSpring pattern). Hardcoded primal names eliminated. 5-tier socket resolution. V105 handoff. 1297 tests |
| 111 | Session 155 — Cross-Spring Absorption: primal_names, tolerances.py, provenance trio | Mar 16, 2026 | `src/primal_names.rs` (11 primal + 4 domain constants). `control/tolerances.py` (80+ Python tolerance mirror). Deploy graph provenance trio (rhizoCrypt/loamSpine/sweetGrass). `config.rs` delegates to `primal_names::*`. V106 handoff. 1301 tests |
| 112 | Session 163 — Edition 2024 + Health Probes + Property Testing | Mar 17, 2026 | Rust 2024 upgrade (all 3 crates), reserved `gen`→`genomes`/`record`, let chains, closure patterns, `health.liveness`/`health.readiness` probes, `ipc_resilience` (RetryPolicy + CircuitBreaker), 6 proptest invariants, deny.toml unknown-git, DispatchOutcome classify_response, tolerance provenance. 1295 tests (1152+70+73). V114 handoff |
| 113 | Session 168 — Deep Debt Execution + Ecosystem Handoff | Mar 18, 2026 | `expected_source()` provenance fix (9→49+ mappings, was matching on labels that never matched), 66 clippy warnings→zero (workspace-wide including tests), `ipc_client.rs` smart refactor 885→448 LOC (`discovery.rs` 439 LOC), `TensorSession`/`StatefulPipeline` wired to `Dispatcher`, 8 new proptests (metrics R²/RMSE/MAE, spectral Frobenius/transpose/normal-distance), `head_split`/`head_concat` lean cycle, CI workspace-wide, barraCuda contract constants named. 1312 tests (1164+73+75). V119 handoff |

---

## Experiment 062: Phase 4 WGSL Shader Validation & ToadStool Streaming Pipeline

**Date**: February 27, 2026 (Session 88+)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace + i9-12900K CPU

### Objective

Close two remaining gaps in the validation stack: (1) Phase 4 metalForge WGSL
shaders that exist in the catalog but lack direct shader-level validation, and
(2) the ToadStool unidirectional streaming pattern for spectral analysis.

### Approach

1. **Phase 4 WGSL shader validation** (`validate_gpu_shader_phase4`):
   - Direct `dispatch_shader` + `read_buffer_f32` for 4 shaders:
     - `hmm_backward_log.wgsl`: HMM backward pass (log-domain logsumexp), Papers 016-018
     - `hmm_viterbi.wgsl`: Viterbi decoding (log-domain max + backpointers), Papers 016-018
     - `matrix_correlation.wgsl`: Pearson correlation of N×N matrix upper triangles, Papers 024-025
     - `linear_regression.wgsl`: OLS via parallel normal equation reduction, baseCamp Sub-03
   - All shaders use f32 buffers; CPU references computed in f64 for tolerance headroom
   - ToadStool absorption targets: `barracuda::ops::bio::hmm_{backward,viterbi}`,
     `barracuda::stats::{matrix_correlation,linear_regression}_gpu`

2. **ToadStool streaming spectral pipeline** (`validate_streaming_spectral_pipeline`):
   - **Batch streaming**: 8 Hamiltonians × eigensolve → BatchIprGpu → aggregation
   - **Anderson disorder sweep**: 6 W values (0.5, 1, 2, 4, 8, 16) — localization
     transition clearly visible on GPU (IPR 0.09 → 0.79)
   - **Dispatcher pipeline parity**: eigensolve, variance, mean, L2, Frobenius all
     at machine ε (1.6e-14 sorted eigenvalue diff)
   - Proves ToadStool's unidirectional streaming preserves scientific conclusions

### Results

- **validate_gpu_shader_phase4**: 22/22 PASS
  - HMM backward: max GPU↔CPU diff 1.19e-7 (bit-perfect f32)
  - Viterbi: delta exact match (0.0 diff), psi backpointers correct
  - Matrix correlation: Pearson r = 0.1065, diff < 1e-6
  - Linear regression: slope 2.503 (true 2.5), intercept -1.000 (true -1.0)
- **validate_streaming_spectral_pipeline**: 28/28 PASS
  - Batch IPR GPU↔CPU: max diff < 1e-6 across 8 Hamiltonians
  - Anderson sweep: monotonic IPR increase with disorder, IPR(W=16)=0.79
  - Dispatcher eigenvalue parity: 1.6e-14 (machine ε)
- Total: **50 new checks**, all green

### Validation

| Gate | Result |
|------|--------|
| `cargo fmt -- --check` | PASS |
| `cargo clippy --all-targets` | 0 new warnings |
| `cargo test --workspace` | **729/729 PASS** |
| `validate_gpu_shader_phase4` | **22/22 PASS** |
| `validate_streaming_spectral_pipeline` | **28/28 PASS** |
| `validate_all` | **171/172 PASS** (1 pre-existing WDM) |

**Status**: COMPLETE

---

## Experiment 061: NUCLEUS Compute Dispatch & ToadStool Absorption Readiness

**Date**: February 27, 2026 (Session 88+)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace + i9-12900K CPU
**Substrates**: CPU, GPU (RTX 4070), simulated NPU (AKD1000)

### Objective

Extend publication experiments (Exp-050/052/053) to the mixed-hardware tier
and validate full NUCLEUS atomic coordination: Tower (discovery) → Node
(ToadStool GPU compute) → Nest (storage provenance). Prove ToadStool
spectral absorption readiness with CPU correctness, GPU parity, batch
scaling, and mixed substrate routing.

### Approach

1. **Publication Mixed-Hardware** (`validate_publication_mixed_hardware`):
   - Exp-050: eigensolve CPU↔mixed parity, GPU/CPU substrate routing by cost
   - Exp-052: Hessian eigenvalues on diagonal matrix (20×20), NPU→GPU PCIe bridge
   - Exp-053: Anderson disorder sweep through mixed dispatch, IPR entropy propagation
   - NUCLEUS atomics: transfer cost hierarchy (GPU→NPU, GPU→GPU, small→large)
   - Substrate coverage: mean, L2, Frobenius CPU↔mixed parity

2. **NUCLEUS Compute Dispatch** (`validate_nucleus_compute_dispatch`):
   - Tower: CPU+GPU substrate inventory via metalForge `discover()`
   - Node eigensolve: 24×24 Hamiltonian, IPR, variance CPU↔dispatch parity
   - Node Anderson: 4 disorder values, IPR increases with disorder
   - Node Hessian: pos+neg eigenvalues, spectral range
   - Nest provenance: mean/variance/Frobenius CPU↔dispatch, mixed_dispatch → GPU
   - Mixed atomics: full pipeline eigensolve→variance→entropy→L2
   - PCIe bypass: 4 data sizes, transfer scaling, conservative P2P

3. **ToadStool Spectral Absorption** (`validate_toadstool_spectral_absorption`):
   - Tier 1 CPU: eigh trace invariant, eigenvector unit norms, Anderson localization
     ratio > 2×, Hamiltonian symmetry (16×16 = 256 checks)
   - Tier 2 GPU: eigensolve parity at 8/16/24, Anderson eigenvalue parity,
     stats (variance/mean/L2/Frobenius) parity
   - Tier 3 batch: scaling across 4 matrix sizes (8/12/16/20)
   - Tier 4 mixed: large→GPU, small→CPU, realtime+NPU routing

### Results

- **validate_publication_mixed_hardware**: 43/43 PASS
- **validate_nucleus_compute_dispatch**: 39/39 PASS
- **validate_toadstool_spectral_absorption**: 294/294 PASS
- Total: **376 new checks**, all green

### Validation

| Gate | Result |
|------|--------|
| `cargo fmt -- --check` | PASS |
| `cargo clippy --all-targets` | 0 new warnings |
| `cargo test --workspace` | PASS |
| `validate_publication_mixed_hardware` | **43/43 PASS** |
| `validate_nucleus_compute_dispatch` | **39/39 PASS** |
| `validate_toadstool_spectral_absorption` | **294/294 PASS** |
| `validate_all` | **169/170 PASS** (1 pre-existing WDM) |

**Status**: COMPLETE

---

## Experiment 060: biomeOS NUCLEUS Integration — neuralSpring as Science Primal

**Date**: February 27, 2026 (Session 88+)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace
**biomeOS**: NUCLEUS ready (all 7 plasmidBin primals built)

### Objective

Integrate neuralSpring into the biomeOS ecosystem as a science capability provider,
following the wetSpring pattern. Deploy the full NUCLEUS (Tower + Node + Nest) to
create an evolution space for new primals. Wire spectral analysis as the first
neuralSpring capability accessible via `capability.call`.

### Approach

1. **Capability Registration**: Added 7 neuralSpring science capabilities to the
   biomeOS capability registry (`config/capability_registry.toml`), following the
   wetSpring `translations.science` pattern.

2. **Pipeline Graph**: Created `graphs/neuralspring_spectral_pipeline.toml` for
   biomeOS to orchestrate neuralSpring experiments through the NUCLEUS:
   ToadStool health → NestGate data → neuralSpring spectral → NestGate store → validate.

3. **Primal Adapter**: Built `neuralspring_primal` binary — a thin JSON-RPC 2.0
   server over Unix sockets that exposes all spectral analysis capabilities.
   Feature-gated behind `--features primal` to keep default build lightweight.

4. **Integration Validator**: `validate_biomeos_spectral` starts the primal server,
   exercises all 7 capabilities via JSON-RPC, and compares results against CPU
   reference implementations.

5. **SDK Evolution**: Added `PrimalCapability::science()` to `biomeos-types` and
   updated `providers_for_capability()` in `biomeos-primal-sdk` to include
   `neuralspring` alongside `wetspring` for science capabilities.

### Capabilities Registered

| Semantic Capability | Method | Description |
|---------------------|--------|-------------|
| `science.spectral_analysis` | `science.spectral_analysis` | Full eigendecomposition → IPR/LSR |
| `science.anderson_localization` | `science.anderson_localization` | Disorder sweep with Anderson Hamiltonians |
| `science.hessian_eigen` | `science.hessian_eigen` | Loss landscape Hessian eigenanalysis |
| `science.agent_coordination` | `science.agent_coordination` | Multi-agent coordination spectral analysis |
| `science.ipr` | `science.ipr` | Inverse participation ratio |
| `science.disorder_sweep` | `science.disorder_sweep` | IPR vs disorder strength curve |
| `science.training_trajectory` | `science.training_trajectory` | Spectral evolution over epochs |

### Results

- **validate_biomeos_spectral**: 29/29 PASS
  - IPR parity: RPC vs direct call within 1e-12
  - Disorder sweep: 3 points, exact parity with CPU reference
  - Hessian eigenvalues: 10/10 exact match (diagonal [1..10])
  - Hessian trace: 55.0 exact
  - Anderson localization: IPR increases with disorder (physics validated)
  - Agent coordination: 2 disorder points, all IPR > 0
  - Training trajectory: 11 epochs, all IPR/entropy computed
  - Error handling: method_not_found correctly returns RPC error

### Validation

| Gate | Result |
|------|--------|
| `cargo fmt -- --check` | PASS |
| `cargo clippy --all-targets` | 0 warnings |
| `cargo test --workspace` | PASS |
| `validate_biomeos_spectral` | **29/29 PASS** |
| `validate_all` (default) | **166/167 PASS** (unchanged) |

**Status**: COMPLETE

---

## Experiment 059: Publication Experiment GPU Buildout & Control Validation

**Date**: February 27, 2026 (Session 88+)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace
**ToadStool HEAD**: `e96576ee` (S68)

### Motivation

Publication experiments (Exp-050 Training Trajectory, Exp-052 Hessian Eigenanalysis,
Exp-053 Anderson Multi-Agent) had Python controls and Rust CPU validators, but lacked
the full GPU validation progression. To demonstrate the math is truly portable
(Python → Rust CPU → BarraCUDA CPU → BarraCUDA GPU → pure GPU → metalForge cross-system),
each experiment needed GPU-tier validators proving CPU↔GPU parity.

### Procedure

1. Built 3 experiment-specific GPU validators using `eigh_gpu`, `variance_gpu`,
   `mat_mul_gpu`, `pairwise_l2_matrix_gpu`, `mean_gpu`, `shannon_entropy_gpu`.
2. Built 1 combined pure GPU pipeline + metalForge cross-system validator using
   `BatchIprGpu` (typed WGSL shader), `Dispatcher` CPU↔GPU parity, and
   `mixed_dispatch` hardware routing with cost model.
3. Fixed pre-existing `validate_wdm_sqw` JSON schema mismatch (`spec_mean`/`spec_std`
   → `series_mean`/`series_std` compatibility).
4. Registered all in `validate_all` (163→167 binaries).

### New Validators

| Validator | Checks | Tier | Experiments |
|-----------|--------|------|-------------|
| `validate_barracuda_training_trajectory` | 9/9 | BarraCUDA GPU | Exp-050 (eigensolve → IPR → variance) |
| `validate_barracuda_hessian_eigen` | 10/10 | BarraCUDA GPU | Exp-052 (Hessian eigensolve → spectral diagnostics) |
| `validate_barracuda_anderson_multiagent` | 11/11 | BarraCUDA GPU | Exp-053 (Laplacian → disordered eigensolve → IPR + L2) |
| `validate_publication_gpu_pipeline` | 13/13 | Pipeline + metalForge | All three (BatchIprGpu, Dispatcher parity, mixed-hardware routing) |

### Findings

- **GPU eigensolve parity confirmed**: CPU `eigh_householder_qr` and GPU `eigh_gpu`
  produce eigenvalues within `GPU_EIGH_DISPATCH_F64` (0.1) tolerance for all three
  publication experiment Hamiltonians/Laplacians.
- **IPR portable to GPU**: `mean_ipr` from GPU eigenvectors matches CPU within
  tolerance. `BatchIprGpu` (WGSL shader) matches CPU `mean_ipr` within `GPU_BATCH_IPR_F32` (1e-3).
- **Dispatcher routes correctly**: `Dispatcher::from_gpu` produces identical results
  to `Dispatcher::cpu_only` for eigensolve, matmul, variance, and mean operations.
- **metalForge routing works**: `mixed_dispatch` correctly routes spectral workloads
  (variance, entropy, eigenvalue sum) to GPU substrate when compute cost exceeds threshold.
- **WDM SQW fixed**: JSON loader now accepts both `series_mean`/`spec_mean` field names.
  Feature strategy auto-detected from `w_out` dimensions (32-dim h\_last vs 96-dim pooled).

### Validation

| Gate | Result |
|------|--------|
| `cargo fmt -- --check` | PASS (0 diffs) |
| `cargo clippy --all-targets` | 0 warnings |
| `cargo test --workspace` | PASS |
| `validate_all` | **166/167 PASS** (1 pre-existing WDM damping assertion) |

**Status**: COMPLETE

---

## Experiment 053: Doc Sweep + V49 Handoff

**Date**: February 26, 2026 (Session 85)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace
**ToadStool HEAD**: `e96576ee` (S68)

### Motivation

Comprehensive documentation sweep and handoff crafting. Align all stale validation
counts, update baseCamp sub-theses, fix dead references, and craft V49 handoff
with cross-spring evolution learnings and recommendations for ToadStool.

### Procedure

1. **Sibling spring review**: Examined wetSpring and hotSpring handoff/doc
   conventions to align neuralSpring formatting.

2. **Stale count audit**: Found 580→604 lib, 163→166 binaries, 107→129+
   tolerances, V43→V48 handoff refs across ~20 documents. Fixed all.

3. **baseCamp update**: Extended sub01–sub05 session ranges to S85. Fixed
   `waters.md` reference (`quorum_sensing.rs` → `signal_integration.rs`).
   Replaced BARRACUDA_EVOLUTION PcieBridge placeholder.

4. **V49 handoff crafted**: Comprehensive handoff for ToadStool with:
   - Five-spring provenance map
   - Hamming 20.85× regression flagged as investigation target
   - API friction points (LazyLock privatization, variance convention)
   - Recommendations (SimpleMLP, GpuTestHarness, public f32 constants)
   - Six action items for ToadStool team

5. **Debris audit**: No code debris found. Zero TODO/FIXME/MOCK/STUB.
   Fossils properly archived. No hardcoded paths. No dead code outside fossils.

### Findings

- **No code changes needed** — codebase is clean. All work was documentation.
- **20+ documents updated** with correct validation counts.
- **Hamming regression** is the only significant anomaly for ToadStool attention.
- **All validation unchanged**: 604/604 lib, 150/150 GPU, 28/28 bench PASS.

---

## Experiment 052: Cross-Spring Benchmark + Lineage Documentation

**Date**: February 26, 2026 (Session 84)
**Hardware**: NVIDIA RTX 4070, Vulkan, Ada Lovelace (NVIDIA proprietary)
**ToadStool HEAD**: `e96576ee` (S68)

### Motivation

With ToadStool S68 universal precision sync complete (Session 83), benchmark the
full five-spring cross-spring evolution: hotSpring precision, wetSpring bio,
neuralSpring metalForge, airSpring regression, groundSpring bootstrap. Document
where every shader and API evolved from, and where each Spring consumes the
others' contributions.

### Procedure

1. **Rewire audit**: Exhaustive search of neuralSpring codebase for remaining
   rewire opportunities. Found: all major APIs already rewired (39 functions +
   6 shader sources). Remaining local code is intentionally local (cpu_fallback
   population variance, benchmark infrastructure, different binding layouts).

2. **Benchmark enhancement**: Extended `bench_cross_spring_evolution` with:
   - 5 new S66–S68 stats APIs: `fit_quadratic`, `fit_exponential`, `fit_all`,
     `spearman_correlation`, `rawr_mean`
   - GPU Dispatcher provenance benchmarks: variance (hotSpring Welford),
     pearson (wetSpring+hotSpring), shannon (wetSpring fused), matmul (neuralSpring)

3. **Full benchmark suite**: Ran all 12 benchmark binaries + full validation.

4. **Lineage documentation**: Updated `CROSS_SPRING_SHADER_LINEAGE.md` from
   3-spring to 5-spring model with comprehensive provenance tables.

### Findings

- **Five-spring provenance verified**: ~700 WGSL shaders traced to origin Spring.
  hotSpring ~100, wetSpring ~80, neuralSpring ~34, airSpring ~15, groundSpring ~5,
  ToadStool ~466 core/infrastructure.

- **S68 stats APIs perform well**: `fit_linear` 44µs, `fit_quadratic` 75µs,
  `fit_exponential` 126µs, `fit_all` 388µs, `spearman` 449µs, `rawr_mean` 620µs
  (all on N=10,000).

- **GPU dispatch overhead**: Dispatcher routes correctly — variance 10.4ms,
  pearson 9.2ms, shannon 4.5ms, matmul 200×200 2.5ms (all N=50,000).
  GPU wins at scale (Hamming 3.7×, Jaccard 4.0× at large sizes).

- **Upstream parity**: 8/10 kernels within 0.82–1.26× of local dispatch.
  Hamming regression (20.85×) is investigation target for ToadStool (f64 path
  on small sizes).

- **Variance evolution**: f32 Tensor 10.5ms → f64 Welford 3.2ms = 3.33× speedup
  (hotSpring contribution). Entropy: 8.0ms → 3.9ms = 2.05× (wetSpring fused).

### Validation

| Gate | Result |
|------|--------|
| `cargo clippy --all-targets -- -D warnings` | 0 warnings |
| `cargo test --lib` | 604/604 PASS |
| `validate_all` | 150/150 PASS |
| `bench_cross_spring_evolution` | 28/28 PASS |

---

## Experiment 038: Deep Audit II — Coverage Evolution, Macro Refactoring, BarraCUDA Inventory

**Date**: February 25, 2026 (Session 70)
**Hardware**: i9-12900K, RTX 4070 12GB, Pop!_OS 22.04
**Researcher**: Eastgate
**ToadStool HEAD**: `02207c4a`

### Why

Session 69 completed the shader-source lean phase. Session 70 performs the
deepest code quality audit, targeting 94%+ coverage, modern idiomatic Rust,
and comprehensive documentation for handoff to the ToadStool/BarraCUDA team.

### What

1. **Coverage evolution** (90.43% → 93.5%): Added 75 new tests targeting
   uncovered GPU-path code in `gpu_dispatch/`, `gpu_ops/`, `gpu.rs`, and
   `bench.rs`. Extracted GPU-dependent tests into `gpu_dispatch/tests_gpu.rs`
   (483 lines) to bring `gpu_dispatch/mod.rs` under 1000 lines (1332→860).

2. **Tolerance registry macro**: Replaced explicit `NamedTolerance` struct
   literals with declarative `tolerance_registry!` macro (891→257 lines).
   Added `SADDLE_EIGENVALUE_THRESHOLD` to centralize the last magic number
   in `loss_landscape.rs`.

3. **Benchmark constants**: Extracted magic numbers `1.1`, `1.5`, `1000.0`
   from `bench.rs` into named constants: `RATIO_NEGLIGIBLE`, `RATIO_INVESTIGATE`,
   `NANOS_PER_MICROSECOND`.

4. **Streaming I/O**: Refactored `validate_cpu_math_parity.rs` from
   `read_to_string` + `from_str` to `BufReader` + `from_reader` for
   memory-efficient JSON loading.

5. **Python fixes**: Updated test imports for renamed `generate_synthetic_weather`,
   added `control/` to `sys.path`, fixed Ruff B905 (`zip()` strict) and
   F841 (unused variable) lints.

6. **SPDX verification**: Confirmed 211/211 Rust source files carry
   `AGPL-3.0-or-later` SPDX headers.

### What We Found

- **Remaining uncovered lines** (5.5%) are exclusively GPU error-handling
  branches (`map_err` on `wgpu` operations). These trigger only on device
  loss — untestable without hardware fault injection.

- **The tolerance macro reduced lines 3.5×** while preserving the full
  runtime introspection API (`all_tolerances()`, `tolerance_by_name()`,
  `categories()`). The macro is safe for adoption by other Springs.

- **gpu_dispatch test extraction** revealed that the Dispatcher's GPU paths
  had been untested (only CPU fallback was exercised). The new tests cover
  all 44 operations through the GPU pathway.

### Results

| Gate | Result |
|------|--------|
| `cargo fmt --check` | **PASS** |
| `cargo clippy --all-targets -D warnings -W pedantic -W nursery` | **0 warnings** |
| `cargo test --lib` | **580/580 PASS** |
| `cargo test --test integration` | **9/9 PASS** |
| `cargo test --doc` | **9/9 PASS** (3 ignored) |
| `python3 -m pytest tests/` | **48/48 PASS** |
| `ruff check` + `ruff format --check` | **PASS** |
| `cargo llvm-cov --lib` | **93.5% line coverage** |

---

## Experiment 001: Phase 5a GPU Tensor Validation

**Date**: February 21-22, 2026
**Hardware**: i9-12900K, RTX 4070 12GB, Pop!_OS 22.04, Vulkan (NVIDIA 570.x)
**Researcher**: Eastgate

### Why

All Phase 0++ papers were validated on CPU (pure Rust + BarraCUDA CPU
primitives). Phase 5a asks: **"Do the same computations produce correct
results on BarraCUDA's GPU Tensor path?"** This is the final validation
layer before declaring BarraCUDA GPU-ready for neuralSpring workloads.

### What

Created 7 GPU `Tensor` validation binaries, one per scientific domain:
spectral, ecology, HMM, evolutionary computation, neural networks,
pairwise distance, and Anderson localization. Each:

1. Generates deterministic test data (Xoshiro256** seed)
2. Computes CPU f64 reference
3. Creates GPU f32 `Tensor` via `Tensor::from_data`
4. Executes GPU operations (`matmul`, `transpose`, `tanh`, `add`)
5. Reads back via `to_vec()` and compares with tolerance

### What We Found

**5 of 7 domains passed on first or second attempt.** The remaining 2
exposed fundamental BarraCUDA bugs:

- **S-15 (Critical)**: `Tensor::matmul` hangs when input data contains
  negative values or is highly sparse (many zeros). Discovered while
  validating neural network weights (naturally [-1, 1]) and the
  Anderson tridiagonal Hamiltonian (sparse, with -1 off-diagonals).
  The shader source is mathematically correct — the hang is at the
  WGPU/Vulkan driver level.

- **S-16 (High)**: 2D `Tensor::transpose()` produces partial output
  for any dimension > 16. Root cause: dispatch divides by
  `optimal_workgroup_size(ElementWise)` = 256 instead of the shader's
  hardcoded tile size of 16. For a [20, 8] → [8, 20] transpose, only
  1 workgroup is dispatched instead of 2, leaving output columns 16-19
  as zeros. This was the root cause of the Gram matrix accuracy failure
  in pairwise validation (max diff 3.71e0 at [18][18]).

### What Surprised Us

1. The S-16 transpose bug was latent — it only manifests when any
   dimension exceeds 16, AND the transpose result is used in a
   subsequent computation (matmul). The `validate_barracuda_gpu_eco`
   test passed because it creates the B matrix directly (no transpose).

2. S-15 is data-dependent: the exact same matrix shapes work with
   positive data but hang with negative data. This rules out shape/dispatch
   issues and points to a driver-level interaction with IEEE 754 negative
   float bit patterns.

3. The `should_use_npu_for_matmul()` code path calls `to_vec()` on both
   input tensors for sparsity analysis, even when no NPU is available.
   These GPU→CPU readbacks may contribute to pipeline state corruption
   that triggers the S-15 hang.

### Workarounds Applied

- All validators use `rng.uniform()` ([0, 1)) to avoid negative values
- Sparse matrices replaced with dense random equivalents
- Non-square shapes used to avoid S-14 (Naive tier hang)

### Status

**Resolved**: S-14/S-15/S-16 **RESOLVED** upstream (`a4996b34` S39). S-17 **RESOLVED** upstream (`c82c23d1` S58).
All 7 original domains PASS (43/43). Validators retain conservative data patterns as defense-in-depth.
Expanded to 23 papers: 98+ GPU Tensor checks, ALL GREEN.

---

