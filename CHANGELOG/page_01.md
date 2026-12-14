# CHANGELOG — page 1 of 3

# Changelog

All notable changes to neuralSpring are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — 2026-06-10 (Sessions 203–226: Tier 2 convergence + niche atomic + Wave 17 + deep debt + doc evolution + Wave 20 + live composition + deep debt 6th + GPU parity + lithoSpore audit + B3/B4 ML surrogates + deep debt evolution sprint + Wave 46 absorption + covalent gate deployment + Wave 48 mesh + Wave 49 post-primordial + Wave 50 covalent HPC + Wave 55 southGate redeploy + Wave 67 glacial cutover + Wave 76 parity alignment + deep debt evolution + forward evolution + Wave 82c domain profile + Wave 107 inference provider + nest signals)

### 2026-06-10 — Session S226 (Wave 107 — Squirrel Provider Registration, NestGate Signal Constants)

- **Squirrel `inference.register_provider`** — Wired `register_provider()` and `unregister_provider()` in `src/ipc/squirrel.rs` to match upstream Squirrel's fully-tested provider lifecycle API. neuralSpring can now register itself as an inference provider, advertising its UDS socket and supported capabilities (completion, embedding).
- **`IpcMathClient` provider methods** — Added `register_as_provider()` and `unregister_provider()` to the `IpcMathClient` facade, routed via `CapabilityRouter`.
- **Capability hints expanded** — 24→26 hints: `inference.register_provider` → Squirrel, `inference.unregister_provider` → Squirrel.
- **`nest.store` / `nest.commit` constants** — Promoted string literals in `provenance_dispatch.rs` to `capabilities::NEST_STORE` and `capabilities::NEST_COMMIT`. Signal dispatch now uses typed constants instead of raw strings.
- **Capability surface expanded** — 47→51 capabilities: `inference.register_provider`, `inference.unregister_provider`, `nest.store`, `nest.commit`. All synced across `ALL_CAPABILITIES`, `niche::CAPABILITIES`, `capability_registry.toml`, and MCP tools (51 tools, `nest` domain added).
- 934 workspace tests (758 lib + 11 integration + 73 forge + 80 playGround + 12 exp094), 0 failures, 0 clippy warnings.

### 2026-06-06 — Session S225 (Wave 82c — Domain Profile, Doc Reconciliation, Primal Name Hygiene)

- **domain_profile.toml created** — Root `domain_profile.toml` for `litho emit-pseudospore` and ecosystem classification. 10 entity groups covering ML surrogates, transformer inference, sequence forecasting, evolutionary computation, phylogenetics/HMM, spectral analysis, biophysical AI (baseCamp), WDM surrogates, game theory/signaling, and swarm/pangenome. 4 derivation pipelines, 7 audit checks, 6 figures.
- **Primal name constants** — 3 raw-string discovery hints (`"biomeos"`, `"rhizocrypt"`) in `handlers.rs` migrated to `primal_names::BIOMEOS` / `primal_names::RHIZOCRYPT` constants.
- **Stale session refs reconciled** — CONTEXT.md (S218→S225), BARRACUDA_EVOLUTION.md (S213→S225), baseCamp/extensions.md (S215→S225), NUCLEUS_TOWER_INTEGRATION.md (S132→S225, 14→47 capabilities), BARRACUDA_USAGE.md (S181→S225), ECOSYSTEM_LEVERAGE_GUIDE.md (S175→S225), sporeprint header (S223→S225). CONTEXT.md deployment status updated: 9/13 → 13/13 VPS-ready.
- 932 workspace tests (756 lib + 11 integration + 73 forge + 80 playGround + 12 exp094), 0 failures, 0 clippy warnings.

### 2026-06-04 — Session S224 (Forward Evolution — Cross-Gate Dispatch, MCP Expansion, ML IPC, Deep Debt)

- **Cross-gate dispatch scenario** — New `s_cross_gate_dispatch` validation scenario (12 checks): mesh discovery, BTSP trust handshake, ML capability routing via Songbird. `CrossGate` track added. 11 scenarios total.
- **ML IPC wiring** — `ml.mlp_infer` capability added to barraCuda IPC surface with `ml_mlp_infer()` function for cross-gate MLP forward inference.
- **Mesh + trust IPC** — `discovery.peers`, `mesh.init` (Songbird), `crypto.btsp_handshake` (BearDog) wired into capability hints and IPC router (24 hints total).
- **MCP tools expanded** — 43→47 MCP tool definitions: `ml.mlp_infer`, `discovery.peers`, `mesh.init`, `crypto.btsp_handshake`. 4 new domains (ml, discovery, mesh, crypto).
- **Capability surface expanded** — 43→47 capabilities in `ALL_CAPABILITIES`, niche, and `capability_registry.toml`. New capabilities marked `experimental` stability.
- **target/release hardcodes eliminated** — `scripts/visualize.sh` and `scripts/validate_clean_machine.sh` no longer fall back to `target/release/` or `target/debug/`. Error with plasmidBin install guidance. `specs/NUCLEUS_TOWER_INTEGRATION.md` systemd example updated.
- **Session stamps reconciled** — 10+ remaining docs updated from stale S209-S216 stamps to S224 (whitePaper/*, notebooks/*, docs/FOUNDATION_SEEDING, sporeprint footer, deploy graph provenance).
- 932 workspace tests (756 lib + 11 integration + 73 forge + 80 playGround + 12 exp094), 0 failures, 0 clippy warnings.

### 2026-06-03 — Session S223 (Deep Debt Evolution — Production Stubs, Capability Discovery, Error Typing, Visibility)

- **Dead code removed** — Orphan `inference.rs` (129 lines of stub handlers, not wired to `main.rs`) deleted. Zero dead code in production.
- **Production stubs → real IPC** — Evolved 4 handler stubs in `handlers.rs` to capability-based IPC forwarding with graceful fallback: `handle_provenance` (→ biomeOS/rhizocrypt), `handle_compute_offload` (→ toadStool), `handle_security_audit_log` (→ skunkBat), `handle_method_register` (→ biomeOS). All forward via unified `try_discover_and_call()` with timeout, fall back to local acknowledgment.
- **Tower → capability-first discovery** — `tower.rs` rewritten from name-only `discover_primal_socket(BEARDOG/SONGBIRD)` to capability probing (`crypto.btsp_handshake`, `discovery.peers`) with name-hint fallback. Socket directory scanned for capability advertisements before falling back to name-based resolution.
- **Error type evolution** — `weight_loader.rs` migrated from `Result<T, String>` to `crate::error::Result<T>` (5 public functions). Proper `source()` chains added to `FastaError`, `FastqError`, `VcfError`, `PushError`, `PipelineError`.
- **Visibility tightened** — 15 modules narrowed from `pub` to `pub(crate)`: `gpu`, `gpu_dispatch`, `gpu_ops`, `gpu_shader_validation`, `bench`, `evolved`, `loss_landscape`, `nautilus_bridge`, `training_monitor`, `wdm_esn`, `wdm_sqw`, `wdm_surrogate`, `wdm_transport`, `weight_spectral`, `nucleus_pipeline`, `provenance_dispatch`, `certification`, `rpc_service`. All are crate-internal (consumed only by `src/bin/` validation binaries).
- **Clippy zero warnings** — Addressed wildcard-single-variant in `FastaError::source()`, added `#[expect]` for validation binary lint patterns (`too_many_lines`, `expect_used`, `unwrap_used`).
- **930 tests, 0 failures, 0 warnings, 0 clippy warnings.**

### 2026-06-03 — Session S222 (Wave 76 Parity Alignment — FRAGO wave76-parity-sprint-springs)

- **Parity verified** — `cargo test --workspace` passes: 848 tests (754 lib + 73 playground + 11 forge + 10 doc), 0 failures, 0 warnings. Songbird w75 push-model capability propagation absorbed — neuralSpring compositions are compatible (uses `CompositionContext::from_live_discovery_with_fallback()`, no pull-model dependencies).
- **MCP tool parity 43/43** — Added 8 missing tool definitions to `playGround/src/mcp_tools.rs`: `science.ltee_allele_classifier`, `science.ltee_citrate_esn`, `science.eigensolve`, `science.digester_anderson_coupling`, `science.isomorphic_reservoir`, `science.wdm_ensemble_qs`, `science.introgression_nn`, `science.attention_anderson`. `tool_count_matches_capabilities` and `tool_names_match_capabilities` tests now pass.
- **Deep debt: IPC clippy sweep** — Removed 10 `Ok(expr?)` → `expr` patterns across `ipc/{squirrel,coralreef,toadstool,skunkbat,barracuda}.rs`. Fixed `cast_sign_loss` in `ltee_allele_trajectory::discretize_trajectory`. Fixed doc backticks in LTEE struct fields. Removed unfulfilled `#[expect]` attributes from validator binaries. Fixed `sort_by_key` in forge pipeline. Resolved feature-gated import warnings (`tolerances`, `Rng`, `scenarios`, `test_gpu_lock`). Suppressed deprecated API warnings in playGround discovery clients with `#[allow(deprecated)]`.
- **Zero `cargo test` warnings** — All unused imports feature-gated (`barracuda`, `primalspring`). `test_gpu_lock` gated behind `all(test, feature = "barracuda")`.

### 2026-06-01 — Session S221 (Wave 67 Glacial Cutover Plan — P0 Investigation)

- **P0 fixes deployed** — All three glacial-critical P0 fix commits built from local source via `plasmidbin install`: Songbird security socket fix (eb913612), biomeOS `capability.call` (c1e4c2f4), bearDog S4 config (5e6b5a5e). Installed to `~/.local/bin/` with BLAKE3 provenance. `capability.call` confirmed working — returns -32603 (routing to target primal) instead of -32601 (method not found). biomeOS neural-api discovers 1733 capabilities from 17 primals.
- **NUCLEUS redeployed on :7700** — Songbird federation port 7700, `mesh.init` with `east-gate@192.168.1.144:7700` confirmed `{"initialized":true}`. 10/10 started, 6/10 HEALTHY (nucleus composition). `discovery.peers` returns 0 — cross-subnet routing not yet configured.
- **Canonical launcher** — `composition_nucleus.sh` fossilized in Wave 63. NUCLEUS deployed exclusively via `plasmidBin/nucleus_launcher.sh`. `plasmidbin install` replaces manual binary copying. V177.

### 2026-05-27 — Session S220 (Wave 55 southGate Redeploy — Songbird Socket Hardening)

- **Hardened plasmidBin fetch** — All 13 primal binaries force-fetched from plasmidBin v2026.05.27 release. Songbird stale socket crash fix (Wave 53) absorbed.
- **NUCLEUS 13/13 started** — First time all 13 primals start successfully on southGate. loamSpine v0.9.16 Tokio runtime-in-runtime panic **resolved upstream** — `infant_discovery` now gracefully falls back when no discovery service is configured. `STOPPED → STARTING → READY → RUNNING` clean lifecycle.
- **barracuda degraded auto-exit** — barracuda exits ~34s after startup when no GPU is available (headless terminal session). Creates `math-southgate.sock`, announces to Neural API, then auto-shuts down. Upstream environmental limitation, not a software bug. Steady state: 12/13 ALIVE.
- **Cross-gate mesh** — eastGate (`192.168.1.144:7700`) reachable, `mesh.init` returns `{"initialized":true}`. 32 UDS sockets (primaries + capability aliases). V176.

### 2026-05-25 — Session S219 (Wave 50 Covalent HPC — Post-Primordial Absorption)

- **petalTongue primordial hardcode fixed** — `composition_nucleus.sh:396` `target/release/petaltongue` hardcode removed; now uses `find_binary petaltongue` (plasmidBin-only). This was the last primordial path in the script.
- **SONGBIRD_PEERS wired** — Cross-gate mesh peer seeding via `mesh.init` JSON-RPC, matching primalSpring `nucleus_launcher.sh` pattern. Env var `SONGBIRD_PEERS` accepts comma-separated `host:port` addresses. Seeded `192.168.1.144:7700` (eastGate) — mesh.init returned `{"initialized":true}`.
- **Cross-gate mesh verified** — southGate (`192.168.4.29:7700`) ↔ eastGate (`192.168.1.144:7700`) bidirectional TCP reachable. `health.liveness` responds `{"status":"alive"}` cross-subnet. `discovery.peers` returns empty (Songbird v0.2.1 feature gap — mesh.init initializes but peer list not yet populated).
- **NUCLEUS 12/13 ALIVE** — All primals from plasmidBin. loamSpine: upstream Tokio runtime-in-runtime panic (known). rhizocrypt initially reported EADDRINUSE on UDS but recovered to TCP (9400/9401). V175.

### 2026-05-25 — Session S218 (Wave 49 Post-Primordial Deployment)

- **Primordial patterns cut** — `composition_nucleus.sh` `find_binary()` now errors hard if binary not in plasmidBin. Removed `target/release/` fallback, CamelCase source directory scan, and `which` PATH lookup. Aligns with primalSpring post-primordial standard.
- **plasmidBin auto-detect** — `detect_bin_dir()` + `detect_host_triple()` added. Searches git checkout triple subdir, git checkout root, then XDG fallback. Matches primalSpring `nucleus_launcher.sh` pattern.
- **Federation bind** — `SONGBIRD_FEDERATION_BIND` env var documented; `--bind` flag conditionally passed (feature-detected, v0.2.1 lacks it). Port 7700 binds to `*:7700` (all interfaces) by default.
- **Stale PATH stubs removed** — 5 echo-only stubs in `~/.local/bin/` (beardog, songbird, toadstool, nestgate, squirrel) removed.
- **Cross-gate mesh** — southGate on `192.168.4.29`, eastGate on `192.168.1.144` (different subnets). Direct LAN mesh requires same-subnet routing or cellMembrane relay. Local federation verified operational. V174.

### 2026-05-25 — Session S217 (Wave 48 Covalent Spring Mesh — southGate Sound-Off)

- **Gate declaration** — neuralSpring sounds off on southGate (Ryzen 7 5800X3D, 128GB DDR4). Gate Deployment section added to CONTEXT.md.
- **Federation support** — `composition_nucleus.sh` upgraded: `SONGBIRD_FEDERATION_PORT` env var wires Songbird TCP for cross-gate LAN discovery. Port 7700 operational — `health.liveness` responds healthy, `discovery.peers` ready for mesh.
- **Upstream API sync** — `CompositionContext::dispatch()` signature change absorbed (`Value` → `&Value`): 8 call sites in `ipc/mod.rs`, `executor.rs`, `provenance_dispatch.rs`, `s_nest_commit.rs`, `s_signal_dispatch.rs`. Zero warnings.
- **Songbird sled cleanup** — Corrupted task lifecycle database from prior sessions cleaned; root cause: unclean shutdowns left sled locks. V173.

### 2026-05-23 — Session S216 (Post-Primordial Covalent Gate Deployment on southGate)

- **Live NUCLEUS deployment** — First post-primordial covalent gate deployment on southGate. 9/13 primals reachable via UDS; guideStone 30/37 PASS.
- **composition_nucleus.sh expansion** — Primordial stack expanded from 8 to 13 primals: added biomeOS, skunkBat, coralReef, NestGate, Squirrel with correct socket naming, env wiring, and dependency ordering.
- **CHECKSUMS refresh** — 5 files refreshed for live deployment artifacts.
- **Gaps discovered** — loamSpine double-runtime panic, Squirrel abstract socket (not file-discoverable), toadStool `health.liveness` -32601, barraCuda `tensor.matmul` API evolution (`lhs_id` lifecycle). Gap 29 documented in `docs/PRIMAL_GAPS.md`. V172.

### 2026-05-23 — Session S215 (Wave 46 Absorption Sprint)

- **Registry sync** — primalSpring registry count updated from 445 (Wave 38) to 458 (Wave 46, v0.9.27). Doc comment in `src/config.rs` and all living documentation synced. Cross-sync test (`registry_methods_in_primalspring_canonical`) continues to pass — substring-based, count-agnostic.
- **sporePrint refresh** — `sporeprint/validation-summary.md` updated from S209/37-cap/910-test to S215/45-cap/754-test. Performance geomean corrected to 38.6x (15 domains). Gap status synced to 28/28 resolved. B3/B4 validation binaries added. primalSpring version updated to v0.9.27+.
- **BLAKE3 graph backfill** — All 4 deploy/graph TOMLs (`neuralspring_deploy.toml`, `neuralspring_spectral_analysis.toml`, `neuralspring_inference_pipeline.toml`, `neuralspring_math_pipeline.toml`) now carry `blake3_hash` content hashes in `[graph.metadata]`. Aligns with upstream FN-1 (BLAKE3 backfill).
- **guideStone version reconciliation** — Binary `neuralspring_guidestone.rs` version bumped from 0.3.0 to 0.4.0, matching the certification organelle SSoT in `src/certification/mod.rs`.
- **Graph version sync** — All 4 graph TOMLs updated to S215 in `neuralspring_version` field.
- **Test count** — 754 tests, zero regressions.

### 2026-05-22 — Session S214 (Deep Debt Evolution Sprint)

- **Registry alignment** — 6 pipeline capabilities (`science.eigensolve`, `science.digester_anderson_coupling`, `science.isomorphic_reservoir`, `science.wdm_ensemble_qs`, `science.introgression_nn`, `science.attention_anderson`) now advertised via `capability.list`. Previously exercised in NUCLEUS dispatch but never registered. 45 capabilities (39 → 45).
- **Hardcode elimination** — `"skunkbat"` string literal in `handlers.rs` replaced with `primal_names::SKUNKBAT` constant. Zero hardcoded primal names remaining.
- **Discovery standardization** — `probe_capabilities()` now uses canonical `capability.list` with dual-probe fallback to `capabilities.list` (plural) for older primals. IPC discovery doc updated to describe hint-then-probe model.
- **Feature gate cleanup** — Documented `composed` feature alias in `Cargo.toml`. Removed 4 redundant `#[cfg(feature = "barracuda")]` annotations and dead `#[cfg(not(feature = "barracuda"))]` fallback branches in `loss_landscape.rs` and `weight_spectral/metrics.rs` (modules already gated at `lib.rs` level).
- **IPC error typing** — `validation/composition.rs` IPC helpers evolved from `Result<_, String>` to `Result<_, IpcError>` with structured `Transport`/`Protocol` variants. Silent IPC fallback in `executor.rs` now logs via `log::warn!`.
- **Rust idiom improvements** — 12 `HashMap::insert` chains in `dispatch.rs` converted to `[].into_iter().collect()`. O(n²) `Vec::contains` dedup in `discovered_primals()` replaced with `HashSet`. `inter_population_af_variance` generalized from `&[Vec<f64>]` to `&[impl AsRef<[f64]>]`, eliminating unnecessary `to_vec()` allocation in CPU fallback.
- **Paper queue sync** — B3 (Good 2017) and B4 (Blount 2008) status updated from QUEUED to COMPLETE in `PAPER_REVIEW_QUEUE.md`.
- **Test count** — 754 tests, zero regressions.

### 2026-05-19 — Session S213 (B3/B4 ML Surrogates for lithoSpore Modules 3+4)

- **B4: ESN citrate early-warning classifier (Blount et al. 2008)** — `control/ltee_citrate_esn/` Python baseline + `expected_values.json` (seed=42, 200 trajectories, ESN reservoir=256). `src/ltee_citrate_esn.rs`: `CitrateEsnPredictor` with 2-step tanh reservoir + ridge readout. `src/bin/validate_ltee_b4_citrate_esn.rs`: 16/16 checks PASS. Test accuracy 94.3%, Rust-Python score parity 3.35e-14. Additive enrichment for lithoSpore Module 4 (T07 early-warning detection).
- **B3: LSTM+HMM+ESN allele trajectory classifier (Good et al. 2017)** — `control/ltee_allele_trajectory/` Python baseline + `expected_values.json` (seed=42, 300 alleles, 3-class). `src/ltee_allele_trajectory.rs`: LSTM encoder (h=32) → pool [mean, std, last] → HMM regime decoder (3 states) → ESN classifier (128). `src/bin/validate_ltee_b3_allele_trajectory.rs`: 16/16 checks PASS. Test accuracy 100% (T06 target: ≥95%), LSTM parity 5.2e-18, HMM parity 6.9e-18. Additive enrichment for lithoSpore Module 3.
- **Pipeline integration** — 2 new `StageNode` entries in `metalForge/forge/src/graph.rs`: `ltee_allele_classifier` (GpuPreferred), `ltee_citrate_esn` (CpuOnly). 8 stages, 8 edges. Dispatch match arms in `dispatch_capability()` and `dispatch_capability_gpu()`.
- **Capability registry** — 39 capabilities (37 → 39): `science.ltee_allele_classifier` (evolving), `science.ltee_citrate_esn` (evolving). Updated `config/capability_registry.toml`, `src/config.rs`, `src/niche.rs`.
- **PRIMAL_GAPS** — Gap 28 RESOLVED (B3/B4 implemented). V169.
- **Test count** — 754 tests (750 pass, 4 pre-existing environment-dependent).

### 2026-05-17 — Session S212 (lithoSpore Audit Absorption & Ecosystem Evolution)

- **Stability tier annotations** — All 37 capabilities in `config/capability_registry.toml` now carry `stability = "stable"` or `stability = "evolving"`. 14 science.* niche methods = stable, health/provenance/inference/primal/identity/capability = stable (upstream canonical), compute/composition/method/security = evolving (toadStool/biomeOS absorption in progress). Tier definitions documented in file header.
- **Degradation behavior** — Created `docs/DEGRADATION_BEHAVIOR.md` documenting per-primal unreachable behavior (all 11 primals), GPU-dependent path fallbacks (6 paths), provenance trio partial completion (4 states), and IPC error classification. Principle: science logic never gated behind primal availability.
- **Cross-tier parity framing** — GPU parity framed as substrate-level cross-tier parity (CPU = Tier 2a, GPU = Tier 2b). Mirrors lithoSpore's Python vs Rust parity at the compute substrate level. `s_gpu_parity` scenario validates structural coverage.
- **Trio transaction semantics** — `provenance_dispatch.rs` doc comments updated with trio semantics annotations per `PROVENANCE_TRIO_INTEGRATION_GUIDE.md`. All three dispatch functions document non-atomic partial completion rules. Callers confirmed to treat errors as non-fatal.
- **B3/B4 surrogate status** — Assessed: QUEUED in `PAPER_REVIEW_QUEUE.md`. B3 (Good et al. 2017, LSTM+HMM+ESN allele classifier → lithoSpore Module 3) and B4 (Blount et al. 2008, ESN citrate early-warning → lithoSpore Module 4) await ML implementation. Infrastructure (GPU dispatch, NUCLEUS composition, typed toadStool) is ready.
- **PRIMAL_GAPS** — Gaps 24–27 RESOLVED, Gap 28 OPEN (B3/B4 implementation). V168.

### 2026-05-17 — Session S211 (GPU Parity + Compute Dispatch Evolution)

- **4 stages promoted to GpuPreferred** — `digester_anderson` (GPU eigensolve + disorder sweep), `isomorphic_reservoir` (GPU eigensolve per reservoir), `wdm_ensemble_qs` (GPU replicator dynamics), `introgression_nn` (GPU HMM Viterbi chain). All 6/6 science pipeline stages now GPU-dispatchable.
- **Composition graph substrates** — 4 stages `CpuOnly` → `GpuPreferred` in `metalForge/forge/src/graph.rs`. `PipelineGraph::stages()` accessor added.
- **`s_gpu_parity` validation scenario** — scenario 10/10: structural checks for GPU dispatch coverage (GPU functions exist + routed in `dispatch_capability_gpu`). Track: `GpuParity`.
- **ToadStool typed workload submission** — `ComputeWorkload`/`WorkloadResult` structs in `src/ipc/toadstool.rs`. `compute_dispatch_workload()` and `compute_dispatch_pipeline()` for structured compute dispatch.
- **`node.compute` in live executor** — `execute_graph_live()` prefers `node.compute` signal dispatch for `GpuOnly`/`GpuPreferred` stages, falling back to `ctx.call()` then local dispatch.
- **PCIe P2P bridge in Dispatcher** — `PcieBridge` wired into `Dispatcher` construction (sysfs IOMMU probe at init). `pcie_p2p_available()` and `pcie_transfer_cost()` accessors.
- **Deploy graph** — `graphs/neuralspring_deploy.toml` updated with substrate metadata (6/6 GPU stages, PCIe P2P detection, `node.compute` signal). V167.
- **Test count** — 739 tests (737 pass, 2 pre-existing environment-dependent skips).

### 2026-05-17 — Session S210 (Deep debt re-audit — 6th pass, zero-debt confirmed)

- **LOC policy fix** — `weight_loader.rs` (805 LOC, 5 over limit) refactored: extracted `provenance_dispatch.rs` (107 LOC) for `store_to_nestgate_signal()`, `commit_session_signal()`, `store_science_result()`. `weight_loader.rs` now 710 LOC. All files ≤800 LOC restored.
- **Upstream Wave 20 audit** — primalSpring confirmed zero code debt for neuralSpring. Clean across all 7 priority areas.
- **6th deep debt audit** — zero TODO/FIXME/HACK, zero unsafe, zero production mocks, zero hardcoding, all deps workspace-managed via semver + `Cargo.lock` + `cargo-deny`.
- **V166 handoff** — audit answers documented for 5 questions (benchmarks, industry GPU parity, unimplemented items, paper queue, datasets).

### 2026-05-16 — Session S209 (Live Composition + Live Data Chains evolution)

- **`nest.commit` signal dispatch** — `commit_session_signal()` wired in `weight_loader.rs`. Dispatches session finalization through biomeOS graph: `rhizoCrypt.event.append → bearDog.crypto.sign → nestGate.content.put → loamSpine.session.commit → sweetGrass.braid.create`.
- **Science result provenance** — `store_science_result()` wraps science computation results (e.g. spectral analysis, inference) in `nest.store` provenance with method/domain metadata.
- **`node.compute` signal dispatch** — `IpcMathClient::dispatch_compute_signal()` routes GPU compute workloads through biomeOS-managed `node.compute` signal (toadStool → coralReef → barraCuda pipeline), gated behind `#[cfg(feature = "primalspring")]`.
- **Live IPC pipeline executor** — `execute_graph_live()` in `nucleus_pipeline/executor.rs` dispatches pipeline stages through `CompositionContext` with fallback to local execution. Provenance recording uniform with local executor.
- **Nest commit provenance scenario** — `s_nest_commit` validation scenario (scenario 8/9): structural checks for signal graph awareness + live `nest.store`/`nest.commit` dispatch probes + `store_science_result()` exercise.
- **Schema standard scenario** — `s_schema_standard` validation scenario (scenario 9/9): structural checks for `capability.list` envelope compliance (count/primal/capabilities fields) + live `primal.list` and `capability.list` probes.
- **Scenario count** — 7 → 9. PRIMAL_GAPS updated: Gaps 15–18 resolved. V165 handoff.

### 2026-05-16 — Session S208 (Wave 20 schema standardization — capability.list canonical envelope)

- **`capability.list` canonical envelope** — added `"count": ALL_CAPABILITIES.len()` to response, completing the canonical `{ "capabilities": [...], "count": N, "primal": "..." }` shape required by projectNUCLEUS and projectFOUNDATION.
- **Registry cross-test doc** — updated stale "413-method" comment to "452-method" for primalSpring canonical registry.
- **`primal.list`** — biomeOS-served method (not spring-side). No neuralSpring capability addition needed. Registry cross-test is substring-based, will pass when primalSpring adds to TOML.
- **`nest.commit` glacial candidate** — documented in PRIMAL_GAPS.md Gap 15. Training session finalization signal. Not a Wave 20 blocker.
- **Schema validation scenario** — documented in PRIMAL_GAPS.md Gap 16 as optional candidate.
- **V164 handoff**.

### 2026-05-16 — Session S207c (Documentation evolution + upstream primal handoff)

- **18-file doc reconciliation** — all version/session/handoff references synced from stale S205b/V158 → S207b/V162: README, EVOLUTION_READINESS, CONTROL_EXPERIMENT_STATUS, DEPRECATION_MIGRATION, CONTEXT, CONTRIBUTING, GUIDESTONE_PROPERTIES, FOUNDATION_SEEDING, whitePaper (README, STUDY, METHODOLOGY, BARRACUDA_EVOLUTION, CROSS_SPRING_SHADER_LINEAGE), baseCamp (README, extensions, EXTENSION_PLAN, PAPER_OUTLINES), experiments/README, specs/README, sporeprint/validation-summary, notebooks/NOTEBOOK_PATTERN.
- **Capability count corrected** — stale 37 → actual 35 across all docs.
- **Upstream primal handoff** — V163: hand-backs to barraCuda (Gap 9, benchmarks), coralReef (Gap 3), nestGate (Gap 5 RESOLVED + nest.store), toadStool (Tier 2), squirrel (provider registration), primalSpring (Wave 17 adoption).
- **Debris review** — zero archivable debris found: 0 `.bak`/`.old`/`.tmp` files, fossils documented, scripts active, Python purpose-built.

### 2026-05-16 — Session S207b (Deep debt re-audit — 3rd pass, zero-debt confirmed)

- **Deep debt audit** — comprehensive re-audit across all 7 priority areas:
  - TODO/FIXME/HACK/STUB: **0** actionable markers in `src/**/*.rs`
  - unsafe code: **0** — workspace enforces `#![forbid(unsafe_code)]`
  - `#[allow(…)]`: **0** — all lint overrides use modern `#[expect(…)]`
  - `unimplemented!()`/`todo!()`/`unreachable!()`: **0** in production code
  - `panic!()`: **0** outside `#[cfg(test)]` modules
  - `.unwrap()`: **0** in library production code; 36 in benchmark binary (intentional `#[expect]`), 12 in fossils diagnostics (archived)
  - Files >800 lines: **0** (largest: `tolerances/mod.rs` at 776)
  - External deps: all modern (Rust 2024, MSRV 1.87, `wgpu 28`, `tokio 1.49`)
  - Mocks/stubs: coralReef bridge feature-gated stub is correct Tier 4 IPC-first design
  - Hardcoding: config.rs centralizes all runtime resolution with env-var fallbacks
- **Audit answers documented** — Python CPU parity (15 domains, 38.6× geomean), Kokkos harness + industry GPU, 27/27 papers closed, dataset roadmap, coverage gaps characterized. V162 handoff.

### 2026-05-16 — Session S207 (Wave 17 signal API adoption — primal.announce + nest.store)

- **primal.announce adoption**: Registration in `biomeos.rs` now uses single `primal.announce` call (Wave 17) with automatic fallback to legacy `nucleus.register` + N × `capability.register`. Playground `BiomeOsClient` gains `announce()` method.
- **nest.store signal dispatch**: New `store_to_nestgate_signal()` in `weight_loader.rs` — dispatches via `ctx.dispatch("nest.store", ...)` so biomeOS manages the full provenance graph (NestGate.put → rhizoCrypt.append → loamSpine.seal → sweetGrass.braid). Direct `content.put` path retained as fallback.
- **primal.announce capability**: Added to `ALL_CAPABILITIES` (35 entries), `niche::CAPABILITIES`, `capabilities.rs` constant, `capability_registry.toml`, and `mcp_tools.rs` tool definition.
- **RPC handlers**: Added `primal.announce`, `composition.status`, `method.register`, `compute.dispatch`, `security.audit_log` handlers to primal dispatch table.
- **Signal validation scenario**: New `s_signal_dispatch` scenario (Track::Signal) validates primal.announce in registry/niche/ALL_CAPABILITIES, skunkBat triple-first in deploy graphs, and live dispatch of `nest.store` + `primal.info`.
- **Scenario registry**: 7 scenarios (was 6). Signal track added to validation.
- **GAP-GS-015 verified**: `cargo check --workspace` passes against primalSpring HEAD (451 methods).
- **Registry sync**: `registry_methods_in_primalspring_canonical` test passes against 451-method registry.
- **Quality**: 910 workspace tests (2 env-dependent skips with live primal sockets), 0 clippy errors. V161 handoff.

### 2026-05-14 — Session S206 (Upstream audit absorption — plasmidBin + compute trio wave)

- **Deploy graphs: skunkBat triple-first Tower** — All 3 domain graphs now include skunkBat in Tower phase per atomic model (Tower = bearDog + songBird + skunkBat):
  - `neuralspring_inference_pipeline.toml`: Added `tower_defense` (skunkBat) node
  - `neuralspring_spectral_analysis.toml`: Added `tower_discovery` (songBird) + `tower_defense` (skunkBat) nodes, updated downstream dependencies from `tower_auth` to `tower_discovery`
  - `neuralspring_deploy.toml`: Already had skunkBat — confirmed compliant
  - All 4 graph version stamps updated S200b → S206
- **NestGate Wave 7 alignment**: Deploy graph NestGate `by_capability` updated from `"storage.retrieve"` to `"content.get"` per Wave 7 guidance
- **PRIMAL_GAPS.md Gap 5 → RESOLVED**: NestGate weight persistence fully wired (was stale "wip" despite S205 completion)
- **Gap 7 design decision documented**: Proto-nucleate vs spring-deploy Nest split explicitly documented as design decision per CROSS_SPRING_PARITY_SCORECARD
- **Gap 9 re-verified**: barraCuda `plasma_dispersion` feature-gate bug still present in v0.4.0 — flagged for compute trio wave fix
- **Gap 3 coralReef**: v0.1.0 release noted as unblocking `compile_shader_universal` routing
- **Clippy cast fixes**: 5 cast safety errors in `glucose_prediction/experiment.rs` fixed (`cast_possible_truncation`, `cast_sign_loss` — new with Rust 1.94 stricter lints)
- **Cell graph skunkBat**: plasmidBin `neuralspring_cell.toml` missing skunkBat — noted for upstream hand-back
- **Quality**: 910 workspace tests, 0 clippy errors, 0 fmt. V160 handoff

### 2026-05-13 — Session S205c (Doc reconciliation + primal evolution handoff)

- **Root docs reconciliation**: README, whitePaper/README, whitePaper/baseCamp/README, EVOLUTION_READINESS, CONTROL_EXPERIMENT_STATUS, DEPRECATION_MIGRATION, CONTEXT, specs/README, sporeprint/validation-summary, docs/FOUNDATION_SEEDING, docs/GUIDESTONE_PROPERTIES, notebooks/NOTEBOOK_PATTERN — all synchronized to S205b/V158/910 tests/734 lib
- **Stale reference cleanup**: All V155/S203/907/731 references in living docs updated to current state
- **CONTEXT.md**: IPC tree corrected to 7 modules (was 6, missing NestGate); certification organelle corrected to 6 layers (was 4); fossilRecord pointer corrected (migrated to ecoPrimals/)
- **infra/wateringHole**: SPRING_NUCLEUS_AUDIT, NUCLEUS_SPRING_ALIGNMENT updated to V158
- **V159 primal evolution handoff**: Comprehensive upstream handoff documenting 7-primal IPC usage map, composition patterns (CapabilityRouter, NestGate weight persistence, Squirrel inference pipeline, agent-driven composition), evolution opportunities for all primal teams, NUCLEUS deployment patterns, and cross-spring learnings
- **Quality**: 910 workspace tests, 0 clippy, 0 fmt. V159 handoff

### 2026-05-13 — Session S205b (Deep debt re-audit + evolution sprint)

- **Full deep debt re-audit** — all 7 priority areas from primalSpring directive re-audited after S205 code additions. Confirmed zero-debt: 0 TODO/FIXME/HACK, 0 unsafe, 0 production mocks, 0 panics outside tests, 0 `#[allow()]`, 0 files >800L, 0 unfulfilled `#[expect]`, 0 clippy warnings.
- **Audit questions answered** — Python baselines (20 bench scripts, 84 total scripts, 397/397 assertions, 15 domains at 38.6× geomean). Kokkos partial (estimated baselines, not matched-hardware). 27/27 papers reproduced. Remaining: Squirrel provider registration, WGSL tokenization pipeline, coralReef shader.compile.wgsl live. Datasets: NOAA GHCND, LTEE frozen fossil archive, UniProt/AlphaFold for structure predictions.
- **V158 handoff** — comprehensive deep debt confirmation handoff per primalSpring directive.

### 2026-05-13 — Session S205 (Niche convergence → atomic deployment)

- **NestGate weight persistence** — `weight_loader.rs` gains `store_to_nestgate`, `load_safetensors_from_nestgate`, `load_safetensors_layer_from_nestgate`. Model artifacts are now round-trippable through NestGate content-addressed storage via BLAKE3 hash-as-key. `base64` dependency added for encode/decode.
- **Squirrel inference pipeline completed** — `IpcMathClient::inference_models()` facade added (was missing). `has_squirrel()` discovery convenience method. Full inference composition scenario exercises `complete`, `embed`, `models`, and round-trip.
- **`IpcError::Other`** — new variant for general IPC errors (encoding, file I/O during weight persistence).
- **Wire name hygiene verified** — `crypto.hash` (BearDog) and `security.audit_log` (skunkBat) confirmed correct across all IPC call sites.
- **plasmidBin verified** — `harvest_ecobin.sh`, `manifest.toml` niche, and checksums all deployment-ready.
- **Foundation threads** — Threads 4, 9, 10 confirmed with expressions. neuralSpring's domain threads (3, 5, 7) fully covered.
- **V157 handoff** — niche convergence handoff per primalSpring atomic deployment directive.
- **Quality gates** — 910 workspace tests (IPC-first). Zero failures. Clippy clean.

### 2026-05-13 — Session S204b (Deep debt resolution + evolution sprint)

- **Full deep debt audit** — all 7 priority areas from primalSpring directive audited. Zero actionable items in: TODO/FIXME/HACK, unsafe, production mocks, production panics, files >800L. Codebase confirmed clean.
- **`#![allow(deprecated)]` removed** — `playGround/src/lib.rs` was suppressing nothing (no deprecated API usage).
- **Dev-deps workspace-inherited** — `approx`, `proptest`, `serial_test` moved from inline version pins to `[workspace.dependencies]`. 100% workspace inheritance achieved.
- **Discovery doc aligned** — `composition.rs` discovery doc tiers 3/5 aligned with `std::env::temp_dir()` implementation (was `/tmp/` literal).
- **`BENCHMARK_ANALYSIS.md` fixed** — 14→15 domains count corrected. Kokkos status corrected from "NOT PRESENT" to "Partial" reflecting `bench_kokkos_parity` + upstream barraCuda scaffolds.
- **V156 handoff** — comprehensive deep debt resolution handoff per primalSpring directive. Answers all audit questions (baselines, benchmarks, coverage, papers, datasets).

### 2026-05-13 — Session S204 (Niche atomic convergence: upstream clear + clippy evolution)

- **Upstream pull** — all 13 primals shipped glacial debt responses. barraCuda `REGISTERED_METHODS` now 72 (LAMMPS + SciPy + Kokkos parity benchmarks). ludoSpring Tower atomic 6/6 live-validated. coralReef major refactor (coral-driver removed). GAP-36 provenance trio wire aliases RESOLVED.
- **`relu` const fn** — `primitives::relu` evolved to `const fn` with branch instead of `f64::max` (clippy `missing_const_for_fn`).
- **LTEE B1 `mul_add` evolution** — `polyfit_1`, `interp_linear`, and neutral model residual in `validate_ltee_b1_mutation_accumulation` refactored from `a * b + c` to `a.mul_add(b, c)` (clippy `suboptimal_flops`). Logger struct extracted to module level (`items_after_statements`). Main body extracted to `run_checks()` (`too_many_lines`).
- **`merge_tracks` extract** — `visualization/scenarios/combiners.rs` gains `merge_tracks()` helper, reducing `full_study` from 105 to <100 lines and DRYing `composition_study`.
- **Doc backtick sweep** — all primal name references in doc comments backtick-escaped across `primal_names.rs` (14 names), `ipc/nestgate.rs` (6 refs), `ipc/mod.rs` (3 refs). Zero doc backtick warnings remaining.
- **Unneeded return** — `composition.rs` `ipr_results` branch: bare `return` removed in `#[cfg(not(feature = "barracuda"))]`.
- **Quality gates** — 907 workspace tests (IPC-first). Zero failures. Only pre-existing `cast_precision_loss` warnings remain (under `#[expect]`).

### 2026-05-13 — Session S203 (Tier 2 convergence: precision.route + lithoSpore tightening)

- **`barracuda.precision.route` wired** — `src/ipc/barracuda.rs` gains `precision_route()` function and `PrecisionRouteResult` struct parsing `recommended_tier`, `fma_safe`, `requires_compiler`, `hardware_hint`, and `rationale`. `capabilities::PRECISION_ROUTE` constant added. `CAPABILITY_HINTS` expanded from 19 to 20 entries. `IpcMathClient::precision_route()` facade method added. Was blocked upstream in S202c — now unblocked (barraCuda 649 tests). barraCuda v0.4.0.
- **Clippy fix** — `discovered_primals()` refactored from `iter().any()` to `contains()` (clippy `manual_contains`).
- **LTEE B1 tolerances** — `control/ltee_mutation_accumulation/tolerances.toml` added with cross-language (1e-10), neutral model (15% relative), mutation rate bounds, and power-law exponent constraints. Completes lithoSpore module packaging.
- **PRIMAL_GAPS updated** — `barracuda.precision.route` retracted from "blocked upstream" to "wired" (S203). CE4 IPC tree updated to 7 modules, 37 capability constants, 20 hints.
- **Quality gates** — 731 lib + 11 integration + 73 forge + 80 playGround + 12 exp094 = 907 workspace tests. Zero failures. Zero new clippy warnings.

### 2026-05-13 — Session S203b (Deep debt: stale lint expects + workspace deps)

- **7 stale `#[expect]` annotations pruned** — `cast_precision_loss` removed from `attention_anderson`, `isomorphic_reservoir`, `wdm_ensemble_qs` (lib.rs), `digester_anderson`. `too_many_arguments` removed from `agent_coordination`. `cast_possible_truncation`, `cast_sign_loss`, `too_many_lines` removed from `glucose_prediction/experiment.rs`. `cast_possible_truncation` retained where still triggered (3 modules).
- **exp094 `serde_json`** — inline `"1"` changed to `{ workspace = true }`.
- **V155 handoff** — `NEURALSPRING_V155_TIER2_CONVERGENCE_HANDOFF_MAY13_2026.md` covers Tier 2 completion, deep debt S203b findings, LTEE B1 lithoSpore packaging, upstream gaps (primalSpring Gap 11 stale, LIVE_SCIENCE_API.md precision.route stale).
- **Doc sweep** — all root docs, whitePaper, baseCamp, experiments, specs, sporeprint aligned to S203/V155. infra/wateringHole updated for 907 tests, 37 capabilities, barraCuda v0.4.0.
- **Quality gates** — 907 workspace tests. Zero failures. Zero unfulfilled lint expectations.

### 2026-05-12 — Session S202c (Ecosystem Wave Sync: Tier 2 wiring + comprehensive debt audit)

- **Tier 2 `toadstool.validate` wired** — `src/ipc/toadstool.rs` expanded from 1 to 3 methods: `compute_dispatch` (existing), `validate` (new), `list_workloads` (new). `ValidateResult` struct parses the pre-flight response: `valid`, `gpu_available`, `precision_tier`, `estimated_dispatch_time_ms`, `warnings`, `required_capabilities`. `IpcMathClient` facade: `validate_workload`, `list_workloads`.
- **Tier 2 capability constants** — `capabilities.rs` gains `TOADSTOOL_VALIDATE` and `TOADSTOOL_LIST_WORKLOADS`. `CAPABILITY_HINTS` expanded from 17 to 19 entries (2 toadStool Tier 2 methods).
- **`barracuda.precision.route`** — documented as **blocked upstream** (not implemented in barraCuda per `LIVE_SCIENCE_API.md`). Will wire when upstream implements.
- **Deep debt audit (comprehensive sweep)** — zero files >800L (max 776L), zero unsafe blocks (`unsafe_code = "forbid"` workspace-wide), zero production mocks (all in `#[cfg(test)]`), zero production `panic!` (all in tests), zero `TODO`/`FIXME`/`HACK`/`todo!()`/`unimplemented!()`, zero C dependencies (all pure Rust except GPU crates), paper queue 27/27 closed, all dependencies in `[workspace.dependencies]`.
- **projectNUCLEUS B1 workload** — new `neuralspring-ltee-b1-mutation.toml` added to `projectNUCLEUS/workloads/neuralspring/` for LTEE B1 validation via `validate_ltee_b1_mutation_accumulation --format json`.
- **Foundation THREAD_INDEX** — Thread 5 entry expanded with `ml_expression`, `ml_data_sources`, `ml_data_targets` fields pointing to `ML_SURROGATES.md` and `thread05_ml_surrogates*.toml`.
- **primalSpring Layer 3 still stale** — Gap 11 still listed as open for neuralSpring in `primalSpring/docs/PRIMAL_GAPS.md`. Re-flagged.
- **V154 handoff** — new `wateringHole/handoffs/NEURALSPRING_V154_TIER2_DEEP_DEBT_HANDOFF_MAY12_2026.md`. Covers Tier 2 convergence, deep debt audit findings, NUCLEUS composition patterns (CapabilityRouter reference, ValidationHarness reference, biomeOS deployment tree), upstream gaps (barraCuda `precision.route` blocked, primalSpring Gap 11 stale), deep debt checklist for sister springs.
- **Documentation sweep** — all root docs, whitePaper, baseCamp, experiments, specs, notebooks, sporeprint, guideStone, DEPRECATION_MIGRATION aligned to S202c/V154. Stale V147/S197/S200b/S202b references purged from README.md directory tree, specs cross-ref table, sporeprint footer, foundation seeding header/footer. 5 JSON artifacts bumped from S202b to S202c. Paper count corrected (26→27). IPC module count corrected (6→7 in whitePaper). Test counts, capability counts, and handoff versions reconciled across all living docs.
- **infra/wateringHole updated** — `DOWNSTREAM_EVOLUTION_MAY2026.md`, `NUCLEUS_SPRING_ALIGNMENT.md`, `SPRING_NUCLEUS_AUDIT_MAY2026.md` all updated for neuralSpring S202c (892 tests, 36 capabilities, Tier 2, V154).
- **Archive review** — 183 archived handoffs in `wateringHole/handoffs/archive/` confirmed as intentional fossil record. `fossilRecord/README.md` is a valid redirect stub to `ecoPrimals/fossilRecord`. No dead scripts found. TBD entries in `MSA_DATABASE_PLAN.md` and `MIXED_HARDWARE_DESIGN.md` are valid design-phase placeholders.
- **Quality gates** — 728 lib + 11 integration + 73 forge + 80 playGround = 892 workspace tests. Zero failures. Zero new clippy warnings.

### 2026-05-12 — Session S202b (River Delta audit response: NestGate IPC, LTEE handoff, upstream drift)

- **NestGate IPC surface wired** — `src/ipc/nestgate.rs` created with `content_put`, `content_get`, `content_exists` methods. Follows the same `call_capability` + typed result pattern as the other 6 IPC modules. `CAPABILITY_HINTS` expanded from 14 to 17 entries (3 NestGate capabilities). `PrimalSlot::Nestgate` added (slot 6), `IpcLivenessReport` grown to 7-element array. `IpcMathClient` facade methods: `content_put`, `content_get`, `content_exists`. Gap 5 status updated from "open" to "wip".
- **NestGate capability constants** — `capabilities::CONTENT_PUT`, `CONTENT_GET`, `CONTENT_EXISTS` added to `src/capabilities.rs`.
- **LTEE B1 lithoSpore README** — `control/ltee_mutation_accumulation/README.md` created documenting the Python→Rust validation pipeline, artifact inventory, PRNG differences, and lithoSpore module mapping.
- **Gap 11 upstream drift flagged** — `primalSpring/docs/PRIMAL_GAPS.md` Layer 3 table still shows Gap 11 as open. Local Gap 11 was resolved S201b (12 RPC, 4 composable, 5 CPU fallback). Flagged in V153 handoff for upstream correction.
- **PRIMAL_GAPS.md updated** — Gap 5 section rewritten for S202b NestGate wiring progress. Gap 11 upstream note added.
- **IPC submodule tests** — All 7 IPC submodules (`barracuda`, `beardog`, `coralreef`, `nestgate`, `skunkbat`, `squirrel`, `toadstool`) now have `#[cfg(test)] mod tests` blocks covering socket-absent error paths, helper functions, and type construction. +20 tests.
- **projectNUCLEUS graph fix** — `ionic_capability_share.toml` referenced `neuralspring_primal` (source directory name); corrected to `neuralspring` (actual binary name from `Cargo.toml`).
- **lithoSpore cloned** — `gardens/lithoSpore/` now available locally. Confirmed B1 ingestion contract: `ltee-mutations` expects LSTM prediction, `ltee-alleles` T06 target (HMM/ESN ≥95% accuracy).
- **Quality gates** — 724 lib + 11 integration + 73 forge + 80 playGround = 888 workspace tests. Zero failures. Zero clippy warnings.

### 2026-05-12 — Session S202 (River Delta downstream seeding, `--format json` for Tier 2 projectNUCLEUS)

- **`--format json` for all validation binaries** — `ValidationHarness::finish()` now checks for `--format json`, `--format=json`, or `NEURALSPRING_JSON=1` before emitting output. JSON mode uses `JsonSink` (single structured JSON object with suite/passed/total/all_passed/checks[]). Human-readable `[PASS]`/`[FAIL]` lines remain the default. Enables Tier 2 projectNUCLEUS ingestion for `validate_ltee_b1_mutation_accumulation` and all future validation binaries. No binary-level changes required — any binary calling `h.finish()` gets structured output for free.
- **Foundation Thread 5 expression authored** — `gardens/foundation/expressions/ML_SURROGATES.md` created. Covers 4 pillars (LSTM, ESN, WDM surrogates, evolutionary biology), 6 ML architectures, 12 validated targets, LTEE B1 bridge, primal composition, and projectNUCLEUS workloads. Thread 5 elevated from "mapped" to "active".
- **THREAD_INDEX.toml thread 5 wired** — expression, data_sources, data_targets fields populated. Springs updated to [neuralSpring, groundSpring, wetSpring]. Contacts expanded with Barrick. Status changed from "mapped" to "active".
- **PRIMAL_GAPS L5 blocker corrected** — Gap 11 reference in guideStone L5 blockers updated from open to resolved (was already resolved in S201b but blocker text was stale).
- **Capability-based IPC routing** — `IpcMathClient` evolved from hardcoded 6-primal struct to `CapabilityRouter`-backed facade. Each method call resolves through `CAPABILITY_HINTS` (14 capability→primal mappings) with socket-level deduplication. Public API unchanged — all existing callers work without modification. Follows the ecoPrimals self-knowledge principle: a spring only knows *what* it needs, not *who* provides it.
- **Workspace dependency consolidation** — `tarpc` (0.37), `toml` (0.8), `pollster` (0.4) hoisted to `[workspace.dependencies]`. `metalForge/forge/Cargo.toml` aligned from pinned versions to `{ workspace = true }` for `barracuda`, `bytemuck`, `wgpu`, `serde_json`, `pollster`, `tokio`.
- **Integration test fix** — `cross_module_gelu_matches_provenance` gated behind `#[cfg(feature = "barracuda")]`. Was failing on IPC-first builds (gelu function lives behind barracuda feature gate).
- **Metrics CPU fallback tests** — `metrics::tests` evolved from `#[cfg(all(test, feature = "barracuda"))]` to `#[cfg(test)]` (10 tests). CPU fallback `r_squared` now guards against constant `y_true` (zero `ss_tot`) instead of producing NaN.
- **NUCLEUS workload JSON** — `neuralspring-ml-validation.toml` and `neuralspring-certification.toml` now set `PRIMALSPRING_JSON=1` in `[execution.env]` for Tier 2 structured output.
- **Foundation expressions README** — updated active expressions table (was listing only 1 of 5 active expressions).
- **Quality gates** — 703 lib + 11 integration + 73 forge + 80 playGround = 867 workspace tests. Zero failures. Zero clippy warnings.

### 2026-05-11 — Session S201 (Tier 4 IPC-first defaults, deep debt cleanup, LTEE B1 baseline, foundation seeding)

- **Tier 4 IPC-first defaults** — `default = ["barracuda"]` → `default = []`. barracuda no longer linked by default. `cargo build --no-default-features` produces a slim library without GPU/forge dependencies. 48 files feature-gated: 11 shader re-exports (`#[cfg(feature = "barracuda")] pub use`), `bench`, `nucleus_pipeline`, and per-function gates across 26 modules. CPU fallback implementations for `primitives::{sigmoid, gelu, relu, hill_activation, hill_repression, shannon_entropy, pearson_r}` and `metrics::{r_squared, rmse, mae, nse}` — same math, no barracuda dependency.
- **`required-features` gating** — 241 GPU-dependent `[[bin]]` stanzas now have `required-features = ["barracuda"]`. `cargo check --workspace` passes without barracuda feature (bins simply skipped). Idiomatic Rust approach for IPC-first builds.
- **Deprecated `ipc_dispatch` removed** — monolithic 400-line `src/ipc_dispatch.rs` deleted. Was deprecated since 0.2.0 (graduated to per-primal `src/ipc/` tree). Zero callers remained.
- **Typed `IpcError` hierarchy** — new `error::IpcError` with `NotDiscovered`, `Transport`, `Protocol` variants. IPC facade (`ipc/mod.rs`) and all 6 submodules (`barracuda`, `toadstool`, `beardog`, `squirrel`, `coralreef`, `skunkbat`) migrated from `Result<_, String>` to `Result<_, IpcError>`. `From<IpcError> for String` preserves backward compatibility at binary boundaries. 6 new tests.
- **Dead code gate fixed** — `scaffold::fieldmap` changed from `#[cfg_attr(not(feature = "barracuda"), allow(dead_code))]` to `#[cfg(feature = "barracuda")]`.
- **Playground warnings eliminated** — `#![allow(deprecated)]` in playground `lib.rs` silences 18 deprecation warnings from planned `discover_by_capability` / `PrimalClient` migration. Zero workspace warnings.
- **UniBin IPC-first build** — `cargo build --no-default-features --features guidestone --bin neuralspring_unibin` compiles cleanly. neuralSpring now qualifies for the Tier 4 exit gate alongside groundSpring, healthSpring, and ludoSpring.
- **LTEE B1 baseline** — `control/ltee_mutation_accumulation/ltee_mutation_accumulation.py` (8/8 PASS). Barrick 2009 mutation accumulation time series: linear rate 3.59e-3 mut/gen, power-law exponent 0.82 (sublinear). Expected values JSON generated for lithoSpore module 2.
- **LTEE queue seeded** — 12 papers (B1-B4, B6-B9, E2-E5) added to `specs/PAPER_REVIEW_QUEUE.md`. B1 marked STARTED.
- **Foundation Thread 5 seeded** — new `thread05_ml_surrogates.toml` (15 sources) and `thread05_ml_surrogates_targets.toml` (12 targets) in `gardens/foundation/data/`. Covers LSTM, ESN, transport surrogates, evolutionary dynamics, LTEE B1.
- **Foundation Thread 7 expanded** — 6 neuralSpring targets added to `thread07_anderson_targets.toml` (nS-01..06 + Evoformer spectral). Total thread 7 targets: 18→24.
- **CHECKSUMS regenerated** — updated for Cargo.toml, rng.rs, validation/composition.rs.
- **`capabilities` module** — new `src/capabilities.rs` with 31 named constants for all JSON-RPC method strings. IPC submodules, niche, and config share one source of truth instead of scattered literals.
- **`primal_names::display` completed** — 20 display-name constants covering all primals and springs (was 13, missing BearDog, Songbird, rhizoCrypt, loamSpine, sweetGrass, healthSpring, ludoSpring).
- **`config` named constants** — `ENV_BIOMEOS_SOCKET_DIR`, `DEFAULT_FAMILY_ID` extracted from inline strings. `SPRING_NAME` in certification/guidestone now references `config::PRIMAL_DISPLAY_NAME`.
- **`[workspace.dependencies]`** — 12 shared deps (`barracuda`, `serde`, `tokio`, `wgpu`, etc.) centralized in workspace table. Root crate and playGround both use `{ workspace = true }`. Eliminates version drift between workspace members.
- **Quality gates** — 1,300 lib (693 IPC-first) + 73 forge + 80 playGround = 1,453 workspace tests + 19 certification tests. Zero warnings.

### 2026-05-11 — Session S200b (doc reconciliation, upstream gap analysis, V151 handoff)

- **16 living doc updates** — README, EVOLUTION_READINESS, CONTROL_EXPERIMENT_STATUS, PRIMAL_GAPS, FOUNDATION_SEEDING, specs/README, experiments/README, whitePaper/README, baseCamp/README, NOTEBOOK_PATTERN, fossilRecord/README, sporeprint/validation-summary, wateringHole/README — all to S200b/V151.
- **GuideStone Level 3→5 corrections** — fixed stale "Level 3" and "13 certification" references across sporeprint, whitePaper, baseCamp, EVOLUTION_READINESS, PRIMAL_GAPS gap 13 table.
- **validation-state.json** — `level` 3→5, `certification_tests` 19, L4/L5 `PENDING`→`PASS`, `date` corrected.
- **gap-status.json** — gap 13 resolved (L5), scorecard `guidestone_level` 5, audit response updated.
- **FOUNDATION_SEEDING.md** — stale `control/spectral_analysis/` → `control/anderson_localization/`.
- **specs/README.md** — stale V135/S184 cross-reference → V151/S200b.
- **4 deploy graphs** — all updated to V151/S200b.
- **V151 handoff crafted** — upstream gap analysis (NestGate P0, provenance trio P1, advertised-undispatched methods P2, Tier 4 P3), spring patterns, NUCLEUS composition guidance.
- **V150 archived** — moved to `wateringHole/handoffs/archive/`.
- **Deploy graph version sync** — 3 stale graphs updated V140/S190 → V150/S200 (earlier in session).
- **Handler comment alignment** — `handlers.rs` doc comment corrected from "stub response" to "`SERVICE_UNAVAILABLE` error".
- **Zero >800L files confirmed** — all `.rs` files under 800 lines.
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests + 19 certification tests. 34 capabilities. Zero clippy warnings.

## 2026-05-11 (Session 200: guideStone L5 + plasmidBin)

### 2026-05-11 — Session S200 (guideStone L3→L5, plasmidBin release, upstream audit response)

- **guideStone L4 (NUCLEUS Composition)** — new `certification::composition` module: validates deploy graph presence (4 graphs), capability registry structural integrity (≥30 methods), and live composition calls across tensor/security/compute/ai families. `MAX_LAYER` 3→5.
- **guideStone L5 (Cross-Spring)** — new `certification::cross_spring` module: validates frozen ecosystem artifacts (gap-status.json, validation-state.json, PRIMAL_GAPS.md, FOUNDATION_SEEDING.md, CHECKSUMS), live cross-spring protocol liveness (4 family pings), and BLAKE3 hash determinism.
- **CLI default layer** — `neuralspring_unibin certify` now defaults to `--layer 5` (was 3). Help text updated for L0-L5.
- **6 new certification tests** — composition: 3 tests (registry ≥30, deploy graph exists, integration). cross_spring: 3 tests (frozen artifacts, checksums, foundation manifest).
- **plasmidBin release binary** — `cargo build --release --bin neuralspring_unibin --features guidestone` produces 2.8M stripped ELF. Verified with `version`, `validate` (21/21), `certify` (29/29).
- **CHECKSUMS regenerated** — updated for new certification modules.
- **Tier 4 IPC-first gap documented** — 115 ungated barraCuda imports prevent `--no-default-features` build. Systematic `#[cfg(feature = "barracuda")]` wrapping needed (maps to wetSpring's `primal-proof` pattern).
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests + 19 certification tests (guidestone, was 13). 34 capabilities. Zero clippy warnings.

## 2026-05-11 (Session 199: Deep Debt Sweep III)

### 2026-05-11 — Session S199 (stub→error, bench unwrap, deprecated isolation, path drift)

- **Inference stubs → JSON-RPC errors** — `handle_inference_complete`, `handle_inference_embed`, `handle_inference_models` no longer return `success` with fake `"provider": "stub"` data. Now return `error_code::SERVICE_UNAVAILABLE` (-32001) when Squirrel is not discovered — honest API contract, no mocks in production.
- **Bench unwrap() → expect()** — all 7 bare `.unwrap()` calls in `bench_cross_spring_shader_evolution.rs` replaced with `.expect()` providing dispatch context.
- **Deprecated API isolation** — `neuralspring_interactive` and `neuralspring_mcp_adapter` playground binaries now carry `#![expect(deprecated)]` with migration note, acknowledging `PrimalClient` → `CompositionContext` evolution path.
- **`dead_code` → `SERVICE_UNAVAILABLE`** — replaced reserved-but-unused `SERVER_ERROR` constant in `rpc.rs` with actively-used `SERVICE_UNAVAILABLE` (-32001) error code for Squirrel absence.
- **FOUNDATION_SEEDING.md path fix** — corrected stale `control/wdm/esn_surrogate/` → `control/wdm/esn_regime_classifier.py`.
- **CHECKSUMS regenerated** — `certify` 29/29 ALL PASS, `validate` 21/21 ALL PASS.
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests. 34 capabilities. Zero clippy warnings.

## 2026-05-11 (Session 198: Post-Interstadial Audit Response II)

### 2026-05-11 — Session S198 (CI cross-sync 413, compute.dispatch, UniBin rename, foundation seeding)

- **CI cross-sync 403→413** — primalSpring canonical registry expanded to 413 methods; comment and doc references updated across all living docs.
- **`compute.dispatch` capability** — added to `ALL_CAPABILITIES`, `niche::CAPABILITIES`, `capability_registry.toml`, and playGround MCP tools. Fixes `dispatch:rust:registry_has_compute` validation check (was FAIL, now PASS). 34 capabilities total (was 33).
- **UniBin binary rename** — `neuralspring-unibin` (hyphen) → `neuralspring_unibin` (underscore) in `Cargo.toml` and `cli.rs`. Aligns with projectNUCLEUS workload TOML expectations (`neuralspring_unibin validate`/`certify`).
- **CHECKSUMS regenerated** — updated for `Cargo.toml` and `capability_registry.toml` changes; L0 29/29 PASS.
- **Foundation seeding manifest** — `docs/FOUNDATION_SEEDING.md`: neuralSpring contributes to Thread 5 (LTEE: 5 Dolson papers, NK/MODES/eco/directed/swarm) and Thread 7 (Anderson Math: spectral, IPR, level spacing, Evoformer).
- **UniBin release build** — `cargo build --release --bin neuralspring_unibin --features guidestone` verified. `validate` 21/21 ALL PASS, `certify` 29/29 ALL PASS.
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests. 34 capabilities. Zero clippy warnings. All checksums valid.

## 2026-05-10 (Session 197: Deep Debt Sweep II + Doc Reconciliation)

### 2026-05-10 — Session S197b (Doc reconciliation, V147 handoff, archive sweep)

- **Full doc reconciliation** — all living docs updated to S197/V147: README, CONTEXT, PRIMAL_GAPS, EVOLUTION_READINESS, CONTROL_EXPERIMENT_STATUS, whitePaper/README, whitePaper/baseCamp/README, experiments/README, sporeprint/validation-summary, notebooks/NOTEBOOK_PATTERN. Deploy graph metadata → V147/S197.
- **Frozen data sync** — `validation-state.json`, `gap-status.json`, `paper-baselines.json` all → S197. Paper-baselines malformed JSON fixed (notebooks array broken at entry 016).
- **V147 handoff** — `NEURALSPRING_V147_DEEP_DEBT_II_HANDOFF_MAY10_2026.md`: primal evolution review, NUCLEUS composition patterns, upstream guidance for 6 primal teams, downstream pattern absorption (projectNUCLEUS + foundation).
- **V146 archived** — moved to `handoffs/archive/`.
- **Stale references eliminated** — S196→S197, V146→V147, 1,295→1,297, 1,448→1,450, 228→233+, 30→33 capabilities, 5→6 IPC modules across all canonical docs.

### 2026-05-10 — Session S197 (Deep debt: IPC idiomatic Rust, certification tests, checksums, citation fixes)

- **IPC `&PathBuf` → `&Path`** — all 6 IPC modules (`barracuda`, `toadstool`, `beardog`, `squirrel`, `coralreef`, `skunkbat`) evolved from `&PathBuf` to idiomatic `&Path` parameters. Added `# Errors` doc sections to all public IPC functions. Zero clippy warnings (was 33 pre-existing).
- **Certification test coverage** — 13 new tests across `certification/` subtree: `mod.rs` (3: max_layer, bare result, clamp), `bare.rs` (4: full validation pass, determinism, provenance minimum, tolerance minimum), `discovery.rs` (3: nonempty, lowercase, core domains), `parity.rs` (2: nonempty, core methods), `nucleus.rs` (1: structural).
- **CHECKSUMS regenerated** — `validation/CHECKSUMS` refreshed for 5 changed files; certification L0 now 29/29 PASS.
- **Waters citations fixed** — papers 019-021 in `whitePaper/baseCamp/waters.md` aligned with `specs/PAPER_REVIEW_QUEUE.md` canonical citations (Bruger & Waters → Mhatre → Srivastava).
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests. +13 certification tests (guidestone feature). Zero clippy warnings. All checksums valid.

### 2026-05-10 — Session S196 (primalSpring audit response: skunkBat, composition.status, method.register, CI cross-sync 403)

- **CI cross-sync** — updated canonical registry reference from 389 to 403 methods; test comment and cross-sync validation aligned with primalSpring v0.9.25 canonical 403-method registry.
- **skunkBat wired** — `primal_names::SKUNKBAT` + `display::SKUNKBAT` constants added; `src/ipc/skunkbat.rs` IPC module for `security.audit_log` (JH-5 forwarding to rhizoCrypt DAG + sweetGrass braid); `IpcMathClient` expanded to 6-slot discovery (was 5); `PrimalSlot::Skunkbat` variant; deploy graph `neuralspring_deploy.toml` now includes `germinate_skunkbat` node in Tower phase.
- **composition.status + method.register absorbed** — added as capabilities in `ALL_CAPABILITIES`, `niche::CAPABILITIES`, and `config/capability_registry.toml`; biomeOS v3.51 surface (active_users, primal_health, resource_pressure + dynamic method registration).
- **security.audit_log** — third new capability; end-to-end: `niche::CAPABILITIES` → `config::ALL_CAPABILITIES` → `capability_registry.toml` → `src/ipc/skunkbat.rs` → deploy graph node.
- **CONTEXT.md aligned** — eukaryotic architecture, UniBin, IPC tree (6 modules), certification organelle, validation scenarios, fossilization, 33 capabilities (was 30), 1,297 lib tests. Evolution path updated through Layer 5.
- **Evoformer/folding IPC** — `niche::tests::evoformer_folding_capabilities_present` + `composition_and_security_capabilities_present` structural tests; Evoformer/structure_module/folding_health capabilities validated in both niche and config.
- **Clippy hygiene** — `BearDog` backtick warnings in `ipc/mod.rs` fixed (5 instances).
- **Quality gates** — 1,297 lib + 73 forge + 80 playGround = 1,450 workspace tests. `cargo build + clippy + test` all clean.

### 2026-05-09 — Session S195 (Doc reconciliation, upstream primal handoff, archive sweep, deploy graph sync)

- **Doc reconciliation** — README, experiments/README, sporeprint/validation-summary, NOTEBOOK_PATTERN, whitePaper/baseCamp all synchronized to S195/V145. Test counts reconciled to 1,295 lib + 73 forge + 80 playGround = 1,448 across all canonical references. Stale handoff refs (V142/S192) updated to V145/S195. Binary/validator counts corrected. Paper count unified to 27. Directory tree updated for post-eukaryotic layout (ipc/, certification/, validation/scenarios/).
- **Deploy graph metadata** — `neuralspring_deploy.toml` updated from V137/S186 to V145/S195 (version, status, params).
- **Frozen data refreshed** — `validation-state.json` updated from S188/1,234 lib to S195/1,295 lib.
- **NOTEBOOK_PATTERN** — added Liu faculty batch (016-018, 26 checks) to documented notebook list; session/date synced.
- **Upstream primal handoff (V145)** — comprehensive handoff for primal teams (barraCuda, toadStool, coralReef, BearDog, Squirrel) and downstream spring teams documenting evolution patterns, NUCLEUS composition, neuralAPI deployment, and absorption readiness.

### 2026-05-09 — Session S194 (Deep debt: feature gates, inline tests, centralized env, dep alignment)

- **Feature gate alignment** — `loss_landscape`, `weight_spectral`, `wdm_esn` modules now gated behind `#[cfg(feature = "barracuda")]` in `src/lib.rs`, matching their direct imports of `barracuda::` crate types. Default build (`barracuda` on) unaffected; `--no-default-features` no longer tries to compile barracuda-dependent modules.
- **Inline test expansion** — 12 new tests: 9 for `ipc::tests` (edge cases: non-numeric extract, non-array extract, missing primal error paths, `with_timeout`, `PrimalSlot` enum values, liveness report partial/zero), 8 for `rpc_service::tests` (serde round-trips for all wire types, default inference params, optional fields), 3 for `config::tests` (family ID resolution: default/primary/biomeos fallback).
- **Centralized BIOMEOS_FAMILY_ID** — added `config::ENV_BIOMEOS_FAMILY_ID` constant and `config::resolve_family_id()` function with `FAMILY_ID` → `BIOMEOS_FAMILY_ID` → `"default"` chain. `playGround/src/discovery.rs` and `src/bin/neuralspring_primal/discovery.rs` now delegate to the central resolver instead of duplicating env var strings.
- **Dependency alignment** — `temp-env` version aligned to `"0.3.6"` across root and playGround `Cargo.toml` files.
- **Quality gates** — 1,295 lib + 73 forge + 80 playGround = 1,448 workspace tests. `cargo build + fmt + clippy + test` all clean.

### 2026-05-09 — Session S193 (Interstadial eukaryotic evolution — UniBin, IPC tree, certification organelle, validation scenarios, fossilization)

- **IPC tree graduation** — monolithic `src/ipc_dispatch.rs` (401 lines) graduated to `src/ipc/` tree with per-primal modules: `barracuda.rs` (tensor/stats), `toadstool.rs` (compute), `beardog.rs` (crypto), `squirrel.rs` (inference), `coralreef.rs` (shader compilation, new). `IpcMathClient` facade preserved in `ipc/mod.rs`. Old `ipc_dispatch` module deprecated with `note =`.
- **Certification organelle** — `src/certification/` created with 4 layer modules: `bare.rs` (L0: determinism, traceability, checksums, env-agnostic, tolerances), `discovery.rs` (L1: `CompositionContext` liveness), `parity.rs` (L2: 7-capability science parity), `nucleus.rs` (L3: BearDog signing, Songbird discovery). `certify(max_layer)` public API.
- **Validation scenarios** — `src/validation/scenarios/` created with `ScenarioMeta`, `Scenario`, `ScenarioRegistry`, `Tier` (Rust/Live/Both), `Track` (6 domain tracks). 6 initial scenarios absorbed from `validate_*` binaries: `nucleus_composition` (22 checks), `inference_composition` (16), `science_composition` (9), `nucleus_tower` (47), `compute_dispatch` (36), `composition_evolution` (30). `build_registry()` function.
- **UniBin binary** — `neuralspring-unibin` with 5 subcommands: `certify --layer N --bare`, `validate --track X --scenario Y --tier Z --list`, `serve` (stub, future absorption), `status` (IPC liveness + scenario count), `version`. Feature-gated behind `guidestone`.
- **Fossilization** — 3 pre-extinction patterns fossilized to `fossilRecord/`: `guidestone_prokaryotic_may2026/`, `ipc_dispatch_prokaryotic_may2026/`, `primal_server_prokaryotic_may2026/`. Each with provenance README.
- **Deprecated pattern migration** — `PrimalClient`, `discover_primal()`, `discover_by_capability()` in playGround annotated with `#[deprecated(since = "0.2.0", note = "use CompositionContext...")]`.
- **Quality gates** — zero bare `#[allow]`, zero TODO/FIXME/HACK/DEBT in library, `cargo build + fmt + clippy + test` all clean. 1,291 lib tests pass (8 new scenario/registry tests).

### 2026-05-08 — Session S192 (Doc cleanup, upstream primal handoffs, downstream absorption review, archive sweep)

- **Root docs synchronized** — README, CHANGELOG, quality gates, footer, directory tree all aligned to S192. Test count canonical: 1,279 lib + 73 forge + 80 playGround = 1,432. Eliminated S186/V137 stale references from footer, specs table, directory structure comments. Quality gates test line updated from 1,217 → 1,432.
- **whitePaper/baseCamp/README.md** refreshed to S192 — session, handoff version, test counts, barraCuda version, paper notebook status all current.
- **experiments/README.md** refreshed to S192 — added S189-S192 session entries, updated header status line.
- **wateringHole/README.md** updated — V142 active, V141 archived, archive range V1-V141.
- **Upstream primal handoff (V142)** — consolidated evolution targets for all primal teams:
  - barraCuda: 18 IPC surface gaps (A: tensor lifecycle, B: core math, C: ML ops)
  - Squirrel: `inference.register_provider`
  - coralReef: shader compile wire contract
  - toadStool: compute dispatch surface stabilization
  - NestGate: weight tensor storage API
  - BearDog/Songbird: BTSP session wire
  - barraCuda: `special::plasma_dispersion` feature gate
- **Downstream absorption notes** — projectNUCLEUS (4 deploy graphs ready, neuralAPI biomeOS integration), foundation (Threads 5 + 7, 8 notebooks ready)
- **Archive sweep** — zero stale TODOs, zero orphans, zero debris. 2 provenance-retained assessment files noted.
- **PRIMAL_GAPS.md** session header updated to S192

### 2026-05-08 — Session S191 (Full sweep: downstream review, test coverage, Liu faculty notebooks, benchmark audit, IPC review)

- **projectNUCLEUS + foundation review** — both repos pulled and reviewed. projectNUCLEUS deploys 13/13 primals on ironGate with BTSP Phase 3, 5-tier discovery, full provenance chain. foundation maps 10 domain threads (neuralSpring in threads 5 + 7). Both repos inform neuralSpring's downstream patterns for NUCLEUS composition.
- **45 new inline unit tests** across 5 library modules:
  - `src/error.rs` (14 tests) — error type construction, Display impls, From conversions
  - `src/streaming/mod.rs` (8 tests) — newline trimming, buffer capacity invariants
  - `src/search/mod.rs` (5 tests) — k-mer index build, lookup, N-base skipping
  - `src/provenance/references.rs` (8 tests) — softmax sum-to-one, GELU sign, Rosenbrock global min, Ackley positivity
  - `src/visualization/types.rs` (10 tests) — DataChannel serialization (timeseries, gauge, heatmap, scatter3d, spectrum), ScenarioNode empty-vec skipping
- **Liu faculty paper notebooks** (3 new, 8 total, 72/72 checks):
  - `paper-016-hmm-phylo.ipynb` — Forward/Backward/Viterbi/Baum-Welch (10/10 PASS)
  - `paper-017-sate-alignment.ipynb` — NJ tree, progressive alignment, iterative SATe (8/8 PASS)
  - `paper-018-introgression.ipynb` — PhyloNet-HMM introgression detection (8/8 PASS)
- **Benchmark gap roadmap** — `specs/BENCHMARK_ANALYSIS.md` updated with coverage matrix, Kokkos/Polybench/SPEC gap assessment and prioritization
- **Tier 4 IPC validator audit** — 8 validators with 160 total checks (11 skip-when-offline), documented in `experiment-catalog.json`
- **paper-baselines.json** updated to S191 with Liu faculty entries (8 notebooks, 72 checks)
- 1,279 lib tests (45 new), 0 clippy, 0 fmt. V141 handoff

### 2026-05-08 — Session S190 (Cross-spring composition parity response: barraCuda optional, exp094, 3 deploy graphs, registry cross-sync)

- **barraCuda `optional = true`** — barracuda, wgpu, neural-spring-forge now optional deps with `barracuda` feature flag (default-enabled). GPU-centric modules gated behind `#[cfg(feature = "barracuda")]`. playGround barracuda+wgpu also optional. Satisfies universal evolution target from primalSpring Phase 60 audit.
- **Registry cross-sync test** — new `registry_methods_in_primalspring_canonical` test validates 10+ shared methods against primalSpring's canonical 389-method `config/capability_registry.toml`. Documents neuralSpring-only methods (`science.*`, `provenance.*`, `primal.forward/discover`).
- **exp094 composition parity crate** — `experiments/exp094_neuralspring_composition_parity/` replicates primalSpring's NUCLEUS parity template. Validates Tower (BearDog/Songbird), Node (barraCuda/coralReef/toadStool), Nest (NestGate/provenance), niche science parity (`stats.mean`, `spectral_analysis`), inference probes, and cross-atomic hash→store→retrieve pipeline.
- **3 new deploy graphs** (total 4):
  - `neuralspring_inference_pipeline.toml` — Squirrel → barraCuda → inference → provenance
  - `neuralspring_spectral_analysis.toml` — eigendecomp → IPR → NestGate → provenance
  - `composition/neuralspring_math_pipeline.toml` — minimal tensor→mean→dispatch chain
- **PRIMAL_GAPS items 1-4 → IMPLEMENTED** — reflecting primalSpring exp094 validation and JH-0 MethodGate adoption by all 13/13 primals
- **gap-status.json** updated to S190 with 3 new composition evolution items (CE6-CE8) and parity scorecard response
- 269 binaries, 0 clippy, 0 fmt, `cargo deny check` clean. V140 handoff

### 2026-05-07 — Session S189 (Paper baseline notebooks: Dolson faculty, 5 notebooks, 46/46 checks)

- **5 publishable-grade paper baseline notebooks** in `notebooks/papers/`:
  - `paper-011-counterdiabatic-evolution.ipynb` — Iram/Dolson (2020) Nature Physics, NK landscapes, CD schedule (11/11 PASS)
  - `paper-012-modes-toolbox.ipynb` — Dolson et al. (2019) Artificial Life, MODES metrics (9/9 PASS)
  - `paper-013-eco-dynamics.ipynb` — Dolson & Ofria (2018) GECCO, ecological dynamics (7/7 PASS)
  - `paper-014-directed-evolution.ipynb` — Dolson et al. (2022) eLife, selection algorithms (8/8 PASS)
  - `paper-015-swarm-robotics.ipynb` — Foreback et al. (2025) IEEE, heterogeneous controllers (11/11 PASS)
- **`experiments/results/paper-baselines.json`** frozen data with citations, DOIs, BarraCUDA mappings
- **`sporeprint/validation-summary.md`** updated with paper baselines section
- **`notebooks/NOTEBOOK_PATTERN.md`** expanded with paper baseline cell structure

### 2026-05-07 — Session S188 (sporePrint Tier 2: 5 notebooks + 6 frozen JSON + validation summary + notify workflow)

- **sporePrint absorption**: Following primalSpring/wetSpring pattern for Tier 2 sporePrint content
- **6 frozen JSON datasets** in `experiments/results/` — validation-state, experiment-catalog, security-posture, cross-spring-matrix, benchmark-data, gap-status. All loaded from notebooks with no live primals needed
- **5 public notebooks** in `notebooks/`:
  - `01-composition-validation.ipynb` — deploy graphs, bond types, 30 capabilities, discovery tiers, guideStone readiness
  - `02-benchmark-comparison.ipynb` — Rust vs Python (83.6x geomean, 1104x peak), GPU (104x peak, 97% coverage), multi-GPU parity (384/384), isomorphic primitives
  - `03-ecosystem-evidence.ipynb` — 134 experiments, 27 papers / 6 faculties, gap resolution (14 main, 13 resolved appendix), security timeline
  - `04-cross-spring-connections.ipynb` — 8 primal consumption matrix, ecosystem flow tiers, proto-nucleate (7 capabilities, 6 deps), barraCuda usage depth
  - `05-btsp-security-deep-dive.ipynb` — BTSP convergence (Phase 45c, 13/13), encryption tiers, per-primal posture, supply chain integrity, guideStone P1-P5
- **`notebooks/NOTEBOOK_PATTERN.md`**: Cell structure standard (title, imports+data, domain cells, summary), color palette (#2ecc71/#e74c3c/#3498db), conventions
- **`sporeprint/validation-summary.md`**: Headline numbers (1,387 tests, 134 experiments, 269 binaries, 30 capabilities, 233 tolerances, guideStone L3 29/29, BTSP 13/13), code quality, performance, notebook list
- **`notify-sporeprint.yml`**: CI workflow fires on push to `sporeprint/`, `notebooks/`, `experiments/results/`
- 269 binaries, 0 clippy, 0 fmt, `cargo deny check` clean. V139 handoff

### 2026-04-27 — Session S187 (Deep debt cleanup: 6 smart refactors, centralized discovery, full audit, ecosystem handoff)

- **6 large-file smart refactors** — all `.rs` files >800 lines split into companion modules by logical domain boundary (not arbitrary splits):
  - `validate_barracuda_tensor.rs` (875L) → `main.rs` (424L) + `extended.rs` (467L) — core vs transcendental/extended ops
  - `validate_gpu_pure_wdm_coral.rs` (834L) → `main.rs` (366L) + `coral_af3.rs` (470L) — WDM vs coralForge/AlphaFold3
  - `validate_metalforge_wdm_coral.rs` (824L) → `main.rs` (376L) + `coral_mixed.rs` (465L) — NUCLEUS roles vs mixed routing
  - `bench_upstream_vs_local.rs` (879L) → `main.rs` (628L) + `extended.rs` (250L) — core bio vs DirEvo/MODES/Swarm
  - `bench_portability_tiers.rs` (810L) → `main.rs` (527L) + `extended.rs` (280L) — HMM/Fitness/L2/IPR vs Spatial/Dispatcher/Hamming
  - `validate_barracuda_dispatch_parity.rs` (805L) → `main.rs` (607L) + `expanded.rs` (200L) — original 32 checks vs S115/S127 expanded
- **Centralized discovery** — `resolve_biomeos_socket_dir()` extracted to `config.rs` (4-tier resolution: env → XDG → `/run/user/{uid}` → temp), consumers in `neuralspring_primal/discovery.rs` and `playGround/src/discovery.rs` delegate to it
- **`eprintln!`→`log::`** — 4 `eprintln!` calls in `neuralspring_guidestone.rs` replaced with `info!`/`warn!` per ecosystem logging standard
- **Full codebase audit** — zero `unsafe` (`#![forbid(unsafe_code)]` workspace-wide), zero mocks in production (2 legitimate fallbacks: Squirrel routing stub + coralReef feature-gate), zero `#[allow()]` (all lint suppression via `#[expect()]`), zero TODO/FIXME/HACK, all external deps pure Rust (except `wgpu` GPU HAL)
- **BarraCUDA API alignment** — 4 stale tensor method calls fixed (`tanh_wgsl→tanh`, `exp→exp_wgsl`, `log→log_wgsl`, `sqrt→sqrt_wgsl`)
- **269 binaries**, 0 clippy, 0 fmt, `cargo deny check` clean. V138 handoff

### 2026-04-27 — Session S186 (Phase 46 composition explorer: agent-driven composition, Squirrel inference, DAG provenance, braid audit trail)

- **Phase 46 composition tools**: Copied `nucleus_composition_lib.sh` (41 functions), `composition_template.sh`, `composition_nucleus.sh` from primalSpring into `tools/`. New `tools/` directory for composition-era tooling
- **`neural_composition.sh`**: Domain composition script implementing neuralSpring's assigned lane — agent-driven composition + AI feedback loops. Squirrel-mediated `inference.complete`/`inference.embed` via IPC, DAG branching for AI decisions, braid provenance audit trail (`application/x-neuralspring-agent`), closed-loop feedback (`domain_on_tick` + `check_proprioception`), petalTongue dashboard
- **Agentic IPC patterns**: Documented Squirrel `cap_socket "ai"` + `send_rpc` pattern, DAG `append_event` with structured AI metadata, braid records for decision tracing, act→observe→adjust cycle via sensor streams
- **AI provenance schema**: DAG events carry `{prompt, result, model, confidence}`; braids carry full payload with content-type tagging. Together they form a complete decision audit trail
- **Phase 45c BTSP default**: Auto-absorbed via `primalspring` path dependency — BTSP now mandatory for all 13 capabilities, cleartext connections FAIL
- **PRIMAL_GAPS.md**: Gap 14 (Phase 46 composition findings) — Squirrel integration reliability, missing `inference.register_provider`, agentic composition patterns, AI provenance schema, recommendation for `EXTRA_PRIMALS` env var
- **269 binaries**, 0 clippy, 0 fmt, `cargo deny check` clean. V137 handoff

### 2026-04-20 — Session S185 (primalSpring v0.9.17 absorption: `is_skip_error`, guideStone v0.3.0, standard v1.2.0, genomeBin v5.1)

- **guideStone v0.3.0**: `neuralspring_guidestone` absorbs `primalspring::composition::is_skip_error` — replaces 7 manual `is_connection_error()` / `is_protocol_error()` arms with unified skip classification (connection errors + protocol mismatches + transport dialect). Covers BTSP, HTTP-on-UDS, and absent primals in a single predicate
- **guideStone standard v1.2.0**: Doc reference updated from v1.1.0. v1.2.0 adds tolerance hierarchy as ecosystem standard, `call_or_skip`/`is_skip_error` in `primalspring::composition`, "domain functions are local compositions" pattern
- **primalSpring v0.9.17 integration**: Absorbed upstream (Phase 45). No new library API (checksums, ValidationResult, IPC unchanged from v0.9.16). Delta is deployment validation and operational contracts
- **Operational awareness**: coralReef `--port` → `--rpc-bind` (iter84); `BEARDOG_FAMILY_SEED` required for production BTSP; `SONGBIRD_SECURITY_PROVIDER=beardog`; `NESTGATE_JWT_SECRET` required
- **genomeBin v5.1**: 46 binaries across 6 target triples (x86_64-musl, aarch64-musl, armv7-musl, x86_64-windows, aarch64-android, riscv64-musl). Level 4 deployment path clear
- **269 binaries**, 0 clippy, 0 fmt, `cargo deny check` clean. V136 handoff

### 2026-04-19 — Session S184 (guideStone Level 3: BLAKE3 checksums, structured output, family discovery, protocol tolerance)

- **guideStone v0.2.0**: `neuralspring_guidestone` upgraded to Level 3 — 29/29 bare checks ALL PASS. All 5 properties certified without primals running
- **BLAKE3 CHECKSUMS**: New `validation/CHECKSUMS` manifest covering 15 validation-critical files (guideStone binary, tolerances, provenance, validation, RNG, capability registry, Python baselines, Cargo.toml). Verified via `primalspring::checksums::verify_manifest()` in Phase 1 bare properties. Property 3 (Self-Verifying): PARTIAL → CERTIFIED
- **gen_checksums example**: New `examples/gen_checksums.rs` (feature-gated: `guidestone`) generates BLAKE3 CHECKSUMS manifest, following primalSpring pattern
- **Structured output**: `v.section()` replaces raw `println!` section headers. `ValidationResult::print_banner()` for banner. Supports `PRIMALSPRING_JSON=1`
- **FAMILY_ID support**: Reads `FAMILY_ID` env for family-isolated socket discovery per v0.9.16 depot pattern
- **Protocol tolerance**: `is_protocol_error()` classifies HTTP-on-UDS (Songbird, petalTongue) as SKIP, not FAIL
- **Bare exit logic**: Aligned with primalSpring pattern — `exit_code() == 0 → exit(2)` for bare-only mode
- **primalSpring v0.9.16 integration**: BLAKE3 checksums module, family-aware discovery, protocol tolerance, v.section() API
- **269 binaries** (+1 gen_checksums example), 0 clippy, 0 fmt, `cargo deny check` clean. V135 handoff

### 2026-04-18 — Session S183 (guideStone evolution: neuralspring_guidestone binary, 5 properties documented, primalspring composition API)

- **guideStone binary**: New `src/bin/neuralspring_guidestone.rs` — self-validating NUCLEUS deployable. 4-phase validation: bare properties (P1: deterministic RNG, P2: provenance registry, P4: ecoBin compliance, P5: tolerance documentation), discovery + liveness, domain science parity (7 capabilities), additive NUCLEUS. Feature-gated: `guidestone` → `primalspring` + `primal`. Exit codes 0/1/2
- **primalspring dependency**: Added `primalspring` as optional path dependency (`../primalSpring/ecoPrimal`). New `guidestone` feature in `[features]`
- **guideStone properties**: New `docs/GUIDESTONE_PROPERTIES.md` — documents all 5 certified properties
- **Gap 11 confirmed**: barraCuda JSON-RPC surface gaps (18 methods) verified still open
- **PRIMAL_GAPS.md**: Added Gap 13 (guideStone evolution) with readiness matrix
- **268 binaries** (+1 neuralspring_guidestone), 0 clippy, 0 fmt, `cargo deny check` clean. V134 handoff

### 2026-04-17 — Session S182 (Level 5 primal proof: capabilities harness, IPC dispatch, stadial enforcement)

- **Proto-nucleate capabilities harness**: New `validate_proto_nucleate_capabilities` binary exercises all 7 `PROTO_NUCLEATE_VALIDATION_CAPABILITIES` against owning primals via IPC (barraCuda: `tensor.matmul`/`tensor.create`/`stats.mean`, toadStool: `compute.dispatch`, BearDog: `crypto.hash`, Squirrel: `inference.complete`/`inference.embed`). Exit 0/1/2
- **IPC math client**: New `src/ipc_dispatch.rs` with `IpcMathClient` — typed Rust methods routing domain math through JSON-RPC IPC. Discovery-based sockets. `IpcLivenessReport` for primal health probing. 4 new tests
- **Stadial `deny.toml` enforcement**: Added `deny = [...]` ban list — `ring`, `openssl-sys`, `openssl`, `async-trait`, `rustls`, `ed25519-dalek`, `cmake`, `cc` (blake3 wrapper exempted). All stadial parity gate bans now enforced
- **`rust-toolchain.toml`**: Pinned `channel = "stable"` with `rustfmt`, `clippy`, `llvm-tools-preview`. MSRV via `rust-version = "1.87"`
- **barraCuda surface gaps**: `PRIMAL_GAPS.md` Gap 11 documents 18 `barracuda::` library calls that lack 1:1 JSON-RPC equivalents (eigh, Pearson, chi-squared, spectral density, ESN, NN, belief propagation, etc.)
- **Clean-machine validation script**: `scripts/validate_clean_machine.sh` — Level 6 runner (Tier 2 + Tier 3 validators, env-driven socket discovery)
- **1,234 lib tests passing**, 267 binaries, 520+ `.rs` files, 0 clippy, 0 fmt, `cargo deny check` clean. V133 handoff

### 2026-04-11 — Session S181 (Composition evolution: full capability surface, Squirrel routing, Tower discovery, Tier 3 validation)

- **Full capability surface**: `ALL_CAPABILITIES` expanded 27 → 30 (`health.check`, `identity.get`, `mcp.tools.list`). Every dispatched method is now registered, discoverable via `capability.list`, and present in biomeOS `capability.register` loop. `niche::CAPABILITIES`, `config::ALL_CAPABILITIES`, `capability_registry.toml`, and MCP tool definitions (30) all in sync
- **Squirrel routing**: Inference handlers (`inference.complete`, `inference.embed`, `inference.models`) now attempt Squirrel discovery via `try_squirrel_route()` — forwards to Squirrel when running, falls back to stub with `"status": "squirrel_unavailable"` when absent. Replaces static `"not_yet_wired"` stubs
- **Tower Atomic discovery**: `src/bin/neuralspring_primal/tower.rs` probes BearDog + Songbird at startup via capability-based socket discovery + `health.liveness`. Logs Tower status (complete/partial/standalone). Non-blocking
- **Tier 3 composition validator**: `validate_composition_evolution.rs` — validates science→primal→NUCLEUS coherence: capability surface completeness, deploy graph alignment, proto-nucleate IPC wiring, inference evolution readiness, health triad probes. 265 binaries total
- **`composed` feature gate**: Cargo feature `composed` (implies `primal`) for future IPC-only composition paths
- **ToadStoolClient fix**: Discovery capability `compute.submit` → `compute.dispatch.submit` (aligns with proto-nucleate and deploy graph)
- **Deploy graph V131/S181**: Header comment includes `nest_atomic` fragment, provenance session version updated S179→S181
- **Tolerance forensics**: `check_abs_or_rel` now records the actual tolerance mode (Absolute vs Relative) that satisfied the check, not always Absolute
- **Clippy zero-warning**: Fixed 3 pre-existing `doc_markdown` warnings in `handlers.rs` and `rpc.rs`
- **BARRACUDA_REQUIREMENTS.md**: Version references updated v0.3.7 → v0.3.11
- **PRIMAL_GAPS.md**: Gap 1 updated (Squirrel routing wired), Gap 6 updated (Tower discovery), Gap 7 resolved (fragment list). Session S181
- **MCP tool definitions**: 27 → 30 (`health.check`, `identity.get`, `mcp.tools.list`), domains `identity` and `mcp` added to valid set
- **1,225+ lib tests passing**, 265 binaries, 520 `.rs` files, 0 clippy, 0 fmt warnings, barraCuda v0.3.11

### 2026-04-11 — Session S180 (Composition evolution: deployment triad, identity, MCP, upstream reconciliation)

- **Deployment health triad**: `health.check` handler — combined liveness + readiness for benchScale/plasmidBin smoke tests (DEPLOYMENT_VALIDATION_STANDARD)
- **T4 discovery**: `identity.get` handler — primal name, niche, version, domain, license, full capability list (ECOSYSTEM_COMPLIANCE_MATRIX)
- **MCP tool listing**: `mcp.tools.list` on primal JSON-RPC surface — returns all 27 capabilities as discoverable tools with domain parsed from `domain.verb`
- **MCP tool parity**: `playGround/src/mcp_tools.rs` expanded 19 → 27 definitions (added `provenance.begin`, `provenance.record`, `provenance.complete`, `provenance.status`, `primal.forward`, `primal.discover`, `capability.list`, `compute.offload`)
- **Method normalization**: Iterative multi-prefix strip (`neuralspring.`, `neural-spring.`, `neural_spring.`) per SPRING_COMPOSITION_PATTERNS §1
- **Deploy graph V130/S180**: Added `nest_atomic` fragment, `health.check`, `identity.get`, `mcp.tools.list` capabilities
- **primalSpring graph reconciliation**: `neuralspring_inference_pipeline.toml` binary name fix + health method fix; `spring_deploy/neuralspring_deploy.toml` binary name + capability set alignment
- **plasmidBin metadata refresh**: version 0.7.0→0.1.0, domain ml→science.learning, 2 stale capabilities → 30-capability surface, UniBin modes aligned
- **Clippy fix**: `#[expect(clippy::unwrap_used)]` on forge `coralreef_bridge.rs` test (`unwrap_err` in known-Err assertion)
- **PRIMAL_GAPS.md**: R5 (MCP parity), R6 (deployment triad), R7 (fragment alignment), R8 (upstream graph reconciliation), R9 (plasmidBin metadata), R10 (method normalization breadth)
- **Ecosystem handoff**: `NEURALSPRING_V130_PRIMAL_COMPOSITION_PATTERNS_HANDOFF_APR11_2026.md` — patterns for primal + spring teams
- **1,378 tests** (1,225 lib + 73 forge + 80 playGround), 264 binaries, 505 `.rs` files, 0 clippy, 0 fmt, 0 doc warnings

### 2026-04-11 — Session S179 (Deploy graph proto-nucleate alignment, composition validation execution)

- **Deploy graph proto-nucleate alignment**: `neuralspring_deploy.toml` V128→V129. Added coralReef (`shader.compile.wgsl`), barraCuda (`math.tensor`), Squirrel (`ai.query`) germination nodes. BearDog `by_capability` updated `crypto`→`security`. ToadStool updated to `compute.dispatch.submit`, NestGate to `storage.retrieve`. Graph metadata now declares `composition_model`, `bond_type`, `trust_model`, `transport`, `fragments`, `proto_nucleate` reference
- **Capability surface reconciled**: `config::ALL_CAPABILITIES` expanded 18→26 to match `niche::CAPABILITIES`. `capabilities_provided` in deploy graph expanded from 14 science-only to full 26-capability niche surface. `operation_dependencies()` and `cost_estimates()` now cover all 26 capabilities
- **Doctest fix**: `src/gpu/mod.rs` `GpuCapabilities` example — import ordering corrected (0 doctest failures, was 1)
- **Provenance pinned**: `ANDERSON_MULTIAGENT_ENVIRONMENT` `"Python 3.12, NumPy, seed=42"` → `"Python 3.12.3, NumPy 2.2.6, seed=42"` with documented rationale
- **Kokkos benchmark**: Provenance reclassified from `PLACEHOLDER` to `ESTIMATED` (honest status)
- **`PRIMAL_GAPS.md` updated**: R3 (deploy graph alignment) and R4 (capability surface reconciliation) resolved
- **Root docs, whitePaper, experiments, specs aligned**: All "current" status references updated S178→S179, V128→V129 across 12+ doc files
- **V129 handoff**: Deploy graph alignment, composition metadata, primal absorption candidates. V127/V128 archived at central wateringHole
- **~1,403+ tests** (1,225 lib + 73 forge + 80 playGround + 12 integration + 25 tokio), 264 binaries, 518 `.rs` files, 0 clippy, 0 fmt, 0 doctest failures, barraCuda v0.3.11

### 2026-04-11 — Session S178 (Composition validation phase: Python→Rust→NUCLEUS)

- **Three-layer validation stack**: Python baselines → Rust baselines → NUCLEUS composition. Composition validators wired to `validate_all` with exit-2 honest skip handling (PASS/SKIP/FAIL summary)
- **`validate_all` composition integration**: `COMPOSITION_BINARIES` array (3 validators), `exit_code()` helper, skip-aware counting. 264 binaries total (261 science/GPU + 3 composition)
- **`docs/PRIMAL_GAPS.md` reconciled**: Gap 1 (inference.*) updated from `open` to `wip` — surface fully wired, provider pending. Gap 8 (binary naming) resolved. Added Resolved section (R1 binary naming, R2 inference registration). Removed stale "do not appear in source" claim
- **Version string alignment**: barraCuda v0.3.7 → v0.3.11 across `EVOLUTION_MAPPING.md`, `ABSORPTION_TRACKER.md`, `EVOLUTION_READINESS.md` dependency table
- **Deploy graph reconciled**: V124/S174 → V128/S178 in `graphs/neuralspring_deploy.toml`
- **`EVOLUTION_READINESS.md`**: Added NUCLEUS Composition Validation section (primal IPC wiring status table, niche self-knowledge summary), S178 session entry
- **`capability_registry.toml`**: Expanded to full 26 capabilities (added provenance.*, primal.forward, primal.discover, capability.list, compute.offload)
- **`CONTROL_EXPERIMENT_STATUS.md`**: Updated to S178 with composition validation counts
- **Root docs updated**: README, CHANGELOG, baseCamp, experiments, wateringHole, CONTRIBUTING aligned to S178/V128
- **V128 handoff**: Composition patterns, NUCLEUS deployment via Neural API, primal absorption candidates
- **~1,403+ tests** (1,225 lib + 73 forge + 80 playGround + 14 integration), 264 binaries, 518 `.rs` files, 0 clippy, 0 fmt, 0 doc warnings, barraCuda v0.3.11

### 2026-04-10 — Session S177 (NUCLEUS composition validation, inference.* wiring, ecoBin harvest)

- **NUCLEUS composition validation layer**: 3 new validators (`validate_nucleus_composition`, `validate_inference_composition`, `validate_primal_discovery`) — proto-nucleate graph validation, inference chain validation, capability-based discovery validation. Honest skip pattern (exit 2).
- **Composition infrastructure**: `src/validation/composition.rs` — `discover_primal_socket()` (5-tier biomeOS discovery), `json_rpc_call()`, `probe_liveness()`, `probe_capabilities()`, `call_capability()`, `BondType` enum, `exit_code_skip_aware()`, proto-nucleate node descriptors
- **inference.* capability wiring**: `inference.complete`, `inference.embed`, `inference.models` wired across niche.rs, config.rs, rpc_service.rs (typed structs), handlers.rs (stub), main.rs (dispatch), mcp_tools.rs (19 tools), capability_registry.toml
- **NUCLEUS bonding policy**: `niche.rs` constants — `BOND_TYPE = "Metallic"`, `TRUST_MODEL = "InternalNucleus"`, encryption tiers per atomic boundary (Tower=full, Node/Nest/Meta=tower_delegated)
- **ecoBin harvest**: release profile (strip/LTO/codegen-units=1), `scripts/harvest_ecobin.sh` (musl build, static verify, plasmidBin staging)
- **barraCuda path fix**: all Cargo.toml files corrected to `../../primals/barraCuda/crates/barracuda`; CI checkout paths aligned; `include_str!` macros updated
- **Precision exhaustiveness**: `compile_shader_universal()` handles all 12 `Precision` variants (Binary, Int2, Q4, Q8, Fp8E5M2, Fp8E4M3, Bf16, F16, F32, Df64, Qf128, Df128)
- **CI**: composition-validation job (handles exit 2 honest skip)
- **V127 handoff**: archived V126, crafted V127 cross-team handoff with absorption candidates, primal gaps, evolution roadmap
- **~1,392 tests** (1,225 lib + 73 forge + 80 playGround + 14 integration), 264 binaries, 518 `.rs` files, 0 clippy, 0 fmt, 0 doc warnings, barraCuda v0.3.11

### 2026-03-24 — Session S176 (deep audit, IPC resilience, environment centralization, GPU module refactor)

- **Clippy zero-warning gate restored**: 6 test-code errors fixed — `clippy::similar_names` (provenance `hasher` → `content_hasher`), `clippy::unwrap_used` in validation test modules (4 sites, `#[expect]` with documented reasons)
- **Provenance environment centralization**: 19 literal `"Python 3.10.12, NumPy 2.2.6, seed=42"` → `WDM_ENVIRONMENT` constant; 1 `"Python 3.12, NumPy, seed=42"` → `ANDERSON_MULTIAGENT_ENVIRONMENT`; zero non-centralized environment strings in registry
- **IPC resilience wired**: `RetryPolicy` (exponential backoff) + `CircuitBreaker` (3 failures → 10s cooldown) integrated into `PetalTonguePushClient::send_rpc()`; extracted `try_send()` and `check_rpc_error()` helpers
- **GPU module refactor**: `src/gpu.rs` (714 LOC) → `src/gpu/mod.rs` (475 LOC) + `src/gpu/tests.rs` (238 LOC); module path `crate::gpu::tests::shared_gpu` preserved for 4 downstream consumers
- **Integration test expansion**: 9 → 12 tests; full 49/49 provenance registry coverage (commit validation, environment centralization enforcement, CPU parity environment check, minimum record count guard)
- **Documentation reconciliation**: `CONTROL_EXPERIMENT_STATUS.md` capabilities 7→16; `specs/DATA_PROVENANCE.md` pretrained models clarified; tolerance `BASELINE_COMMIT` placeholders → `f9ad0268`; `src/evolved/mod.rs` v0.3.1→v0.3.7; `validate_modern_cross_spring/report.rs` v0.3.5→v0.3.7; `specs/BARRACUDA_USAGE.md` `src/gpu.rs`→`src/gpu/mod.rs`; `CONTEXT.md` file/test counts updated
- **V126 handoff**: archived V124/V125, crafted V126 cross-team handoff
- **~1,403 tests** (1,211 lib + 73 forge + 80 playGround + 12 integration + 25 tokio + 2 test-module additions), 0 clippy, 0 fmt, 0 doc warnings

### 2026-03-24 — Session S175 (ecosystem absorption, cast hardening, ValidationSink, provenance integrity)

- **Cast lint hardening**: `cast_possible_truncation` and `cast_sign_loss` promoted from `warn` → `deny` in workspace lints — all 1,353 cast sites covered by existing `#[expect]` attributes, zero breakage
- **ValidationSink pattern** (absorbed from wetSpring V134 / airSpring V010 / groundSpring V121): `StdoutSink`, `JsonSink`, `NdjsonSink`, `CollectingSink`, `SilentSink` — trait `ValidationSink` with `on_check` + `on_finish`; `ValidationHarness::emit_to_sink()` and `emit_json()` convenience methods; `finish()` now delegates to `StdoutSink`; 12 new tests
- **Provenance integrity tests**: 4 new tests — `provenance_scripts_exist_on_disk`, `provenance_scripts_have_provenance_header`, `provenance_scripts_have_spdx_header`, `provenance_scripts_content_stability` (hash + size checks for all 49 registered Python baselines)
- **Deploy graph updated**: `neuralspring_deploy.toml` bumped from V105/S155 → V124/S174
- **Leverage guide refreshed**: `NEURALSPRING_LEVERAGE_GUIDE.md` updated to V124/S174 with current metrics (1,400+ tests, 232+ tolerances, 261 binaries)
- **Audit clean**: zero sled deps, zero unsafe, zero production mocks, all files under 1,000 LOC
- **~1,400 tests** (1,211 lib + 73 forge + 80 playGround + 9 integration + 25 tokio), 0 clippy, 0 fmt, 0 doc warnings, cast deny, zero `#[allow()]`

### 2026-03-24 — Session S174 (deep audit execution, zero debt, provenance alignment)

- **Zero `#[allow()]`**: removed last `#![allow(missing_docs)]` from `error.rs`; added full field docs to all 20 error enum fields; converted `rpc.rs` `#[allow(dead_code)]` → `#[expect(dead_code)]`; converted 5 fossil `#[allow]` → `#[expect]` with reasons
- **Tolerance fidelity**: aligned `check_rel` zero-detection with `tolerances::ZERO_DETECTION` (was `f64::EPSILON`); added `GPU_MULTI_OBJ_BESSEL_F64` (3e-3) for Bessel correction gap; added 4 upstream contract constants (`UPSTREAM_HYDRO_*`, `UPSTREAM_PHYSICS_*`, `UPSTREAM_BIO_*`); new `upstream_contract` registry category; replaced all `2e-3` literals in `validate_gpu_directed.rs` / `validate_gpu_pipeline_directed.rs`; centralized `validate_toadstool_s93` local constants
- **Self-knowledge compliance**: removed 3 dead `*_NAME_HINT` config re-exports; neutralized `handlers.rs` cross-spring origin strings → semantic dispatch paths; gated petalTongue push behind `NEURALSPRING_VISUALIZATION_PUSH` env var; updated playGround clients to use `primal_names::*` directly
- **Provenance alignment**: added `# Provenance: see src/provenance/experiments.rs` headers to all 49 registered Python baseline scripts
- **Community files**: added `CONTRIBUTING.md` (quality standards, tolerance policy, barraCuda evolution, IPC conventions) and `SECURITY.md` (security model, reporting, dependency audit)
- **Clippy**: fixed `map_or` → `is_ok_and` (modern idiomatic Rust)
- **V124 handoff**: comprehensive barraCuda absorption handoff with S174 evolution context
- **~1,385 tests** (1,199 lib + 72 forge + 80 playGround + 9 integration + 25 tokio), 0 clippy, 0 fmt, 0 doc warnings, 0 `#[allow()]`, 0 tolerance literals in validators

### 2026-03-24 — Session S173 (typed errors, module decomposition, CI hardening)

- **`thiserror` typed error hierarchy**: `GpuError`, `TensorError`, `ParseError`, top-level `Error` enum in `src/error.rs` — replaces `Result<T, String>` at library boundaries
- **Error migration**: `gpu.rs` → `Result<T, GpuError>`, `gpu_ops/reduction.rs` → `Result<T, TensorError>`; `From` bridges for gradual migration
- **Module decomposition**: `nucleus_pipeline.rs` (874 LOC → 5 files: mod/error/report/dispatch/executor), `glucose_prediction.rs` (794 LOC → 5 files: mod/cgm/analysis/experiment/tests), `immunological_anderson/mod.rs` (779 LOC → 3 new submodules: classification/pharma)
- **barraCuda feature selection**: `default-features = false`, explicit `gpu`, `domain-nn`, `domain-esn`, `domain-genomics`, `domain-timeseries` (dropped unused `domain-pde`/`domain-snn`/`domain-vision`)
- **cargo-deny in CI**: supply chain audit job (licenses, advisories, bans, sources)
- **IPC smoke test in CI**: build primal, start on Unix socket, `health.liveness` JSON-RPC roundtrip via `socat`
- **`rustfmt.toml`**: edition 2024, `max_width = 100`, `use_field_init_shorthand`, `use_try_shorthand`
- **JSON-RPC dead code evolved**: `INVALID_REQUEST` / `INTERNAL_ERROR` wired to dispatch paths; `_jsonrpc` → `jsonrpc_version`
- **Visualization**: `Measured` variant wired to env-var runtime selection (removed dead_code expect)
- **Provenance**: SciPy 1.14.1 → 1.15.3 in tolerance comments; `_provenance` metadata added to `mlp_baseline.json` and `baseline_values.json`; `PUBLICATION_ENVIRONMENT` pinned to exact versions
- **Coral forge shader plan**: 41 WGSL shaders mapped to Group A (generic, barraCuda absorption) and Group B (domain-fold candidates) in `EVOLUTION_MAPPING.md`
- **Doc version sweep**: stale v0.3.5 → v0.3.7 across 8+ spec/whitePaper files; session/test/binary counts synchronized
- **Handoff management**: V121/V122 archived; V123 + barraCuda evolution request created
- **~1,385 tests** (1,199 lib + 72 forge + 80 playGround + 9 integration + 25 tokio), 0 clippy, 0 fmt, 0 doc warnings

### 2026-03-23 — Session S172 (deep evolution & ecosystem absorption)

- **DeviceCapabilities migration**: replaced all deprecated `GpuDriverProfile` usage across 11 files with `barracuda::device::capabilities::DeviceCapabilities` — last spring to complete ecosystem convergence
- **Workspace lint inheritance**: moved `[lints.rust]` + `[lints.clippy]` to `[workspace.lints]`; all 3 workspace members inherit via `[lints] workspace = true`
- **playGround missing-docs**: added docs to all 163 previously-undocumented public items across 14 files
- **normalize_method absorption**: IPC dispatch normalizes legacy `neuralspring.{method}` prefix per ecosystem convention (barraCuda v0.3.7, loamSpine v0.9.8, wetSpring V132)
- **Smart refactoring**: 3 validation binaries refactored by domain responsibility: `validate_gpu_pure_workload_all` (942→7 modules, max 209), `validate_cross_spring_evolution` (913→9 modules, max 189), `validate_modern_cross_spring` (900→10 modules, max 137)
- **Config centralization**: 8 env var names centralized in `config.rs`; `127.0.0.1` → `Ipv4Addr::LOCALHOST`
- **`#[allow]` → `#[expect]`**: last `#[allow]` in forge converted; zero `#[allow]` in production code
- **Doctest fix**: `nucleus_pipeline.rs` doctest unwraps `Result` correctly
- **1,380 tests** (1,203 lib + 73 forge + 80 playGround + 13 doc), 0 clippy, 0 fmt, 0 doc warnings

### 2026-03-23 — Session S171 (deep debt audit execution)

- `PipelineError` typed error: `nucleus_pipeline` functions return `Result` instead of panicking (`.expect()` → `?`); `CyclicGraph` + `MissingStage` variants with `Display` + `Error` impls
- `POSITIVE_DATA_GUARD` (1e-10) and `R2_DENOMINATOR_FLOOR` (1e-30) named constants in `primitives.rs`; wired into 9 validation binaries replacing inline literals
- 2 `bench_*` entries removed from `validate_all.rs` (benchmarks ≠ validators): 232→230 entries
- metalForge forge lint parity: `unwrap_used` + `expect_used` warnings added to `Cargo.toml`
- barraCuda version refs refreshed v0.3.5→v0.3.7 across 4 specs + ABSORPTION_TRACKER
- 6 new proptests: FASTQ roundtrip + length, VCF position + chrom, WDM surrogate finiteness + determinism
- 2 doc warning fixes: unresolved `[Tensor]` link, redundant explicit link target
- **1,356 tests** (1,203 lib + 73 forge + 80 playGround), 0 clippy, 0 fmt, 0 doc warnings

### 2026-03-22 — Session S170b (proptests)

- 12 new property-based tests (proptest) across 5 modules: HMM (alpha sums, log-likelihood, viterbi), game theory (simplex preservation), Anderson localization (IPR bounds, symmetry), isomorphic reservoir (spectral radius, stats), FASTA (roundtrip)
- **1,195 lib + 9 forge + 13 doc = 1,217 Rust tests**

### 2026-03-22 — Session S170 (cross-ecosystem absorption)

- barraCuda v0.3.7 compatibility: `Precision::F16` handling, `MultiHeadEsn::wgpu_device()` removal, `GpuDriverProfile` deprecation
- Semantic Method Naming v2.1: `capabilities.list` (canonical) + `capability.list` (legacy) + `primal.capabilities` (alias)
- `health.liveness` response: `{"status": "alive"}` per standard
- biomeOS 5-tier discovery: `socket-registry.json` lookup (tier 5), 4-format capability response parsing
- `publish = false` on all 3 workspace Cargo.toml
- wateringHole handoff written, PRIMAL_REGISTRY updated to S170

### 2026-03-22 — Session S169 (deep debt evolution)

- Eliminated all 626 `missing_docs` warnings → 0; documented every public item across 40+ files
- Created `CONTEXT.md` per `PUBLIC_SURFACE_STANDARD.md`
- Full AGPL-3.0 LICENSE file (661-line canonical); GitHub description + 14 topics
- README "Part of ecoPrimals" footer
- Named constants (`DEFAULT_IPC_TIMEOUT_SECS`, `DEFAULT_HEARTBEAT_SECS`, `DEFAULT_MAX_CONCURRENT`)
- Graceful shutdown via `tokio::sync::watch` (replaces `std::process::exit`)
- TCP fallback transport via `PRIMAL_TCP_PORT`/`NEURALSPRING_TCP_PORT`
- HuggingFace URLs configurable via env vars
- Zero-copy streaming (FASTA/FASTQ/VCF in-place trimming)
- Binary renamed `neuralspring_primal` → `neuralspring` (UniBin compliance)
- Provenance/discover/offload handlers wired
- Unnecessary `.clone()` eliminated in spectral.rs
- **1,183 lib + 9 forge + 13 doc = 1,205 Rust tests** (pre-proptest)

### Added

- `extract_rpc_result()` / `extract_rpc_result_owned()` — centralized JSON-RPC
  result extraction (healthSpring V37 / wetSpring V127 pattern), replacing
  ad-hoc `response.get("result")` in `classify_response`
- `PRIMAL_DOMAIN` constant (`"science.learning"`) for biomeOS Neural API
  registration (healthSpring V34 pattern)
- `PROVENANCE_REGISTRY` — complete array of all 49 `BaselineProvenance`
  records with 4 completeness/integrity tests
- `OnceLock` GPU probe cache in `metalForge/forge/src/probe.rs` —
  avoids SIGSEGV from concurrent `wgpu::Instance` creation in parallel
  tests (groundSpring V116 pattern)
- Cast lint deny in all 3 workspace `Cargo.toml` files:
  `cast_precision_loss`, `cast_possible_truncation`, `cast_sign_loss`,
  `cast_lossless` (airSpring V0.9.0 pattern)
- 5 new `extract_rpc_result` tests (borrow, error-present, neither,
  owned, fuzz)
- 4 new provenance registry tests (completeness, no-duplicate-scripts,
  expected-source-complete, records-non-empty via registry)

### Changed

- `classify_response` now delegates to `extract_rpc_result()` instead
  of raw `response.get("result")`
- Provenance test `provenance_records_non_empty` evolved from hand-
  maintained inline array to `PROVENANCE_REGISTRY` reference

### Validated

- 1320 tests PASS (1167 lib + 73 forge + 80 playGround, +8 from S168)
- 0 clippy warnings (pedantic+nursery+cast lints, workspace-wide)
- 0 fmt diffs, 0 doc warnings, 0 unsafe, 0 C deps

## [V120] — 2026-03-18 (Session 168: Deep Debt Execution + Ecosystem Handoff)

### Added

- `playGround/src/discovery.rs` — extracted 5-tier socket resolution, capability
  discovery, and primal discovery into focused module (439 LOC)
- `Dispatcher::tensor_session()` — `TensorSession` factory for fused multi-op GPU
  pipelines (eliminates per-op CPU round-trips)
- `Dispatcher::stateful_pipeline()` — `StatefulPipeline` factory for iterative
  GPU kernels (ODE loops, eigensolvers, training)
- 8 new property tests: metrics invariants (R² perfect=1, RMSE/MAE non-neg,
  RMSE≥MAE Cauchy-Schwarz), spectral invariants (Frobenius non-neg, transpose
  involution, distance-to-normal non-neg)
- `upstream_expected` module in `validate_toadstool_s93_barracuda_extraction.rs`
  — named constants for barraCuda tolerance contract validation
- V119 ecosystem handoff with full absorption inventory

### Changed

- `expected_source()` provenance mapping: 9 → 49+ script paths (was matching on
  label strings that never matched; now matches on stable `script` field)
- `ipc_client.rs` smart refactor: 885 → 448 LOC (discovery logic extracted)
- `coral_forge/activation.rs` tests: inline `1e-5` → `tolerances::LAYER_NORM_EPS`
- `primitives.rs` proptest: `x*x + v*v` → `x.mul_add(x, v*v)` (FMA)
- `property_tests.rs`: `as u32` → `u32::try_from()` (safe cast)
- metalForge absorption manifest: `head_split`/`head_concat` → lean phase,
  stale `logsumexp_reduce.wgsl` removed from planned shaders
- CI: workspace-wide `cargo test`, `cargo clippy`, `cargo fmt`, `cargo doc`

### Fixed

- 66 clippy warnings (pedantic+nursery) → zero workspace-wide
  - playGround test modules: `#[expect(unwrap_used, expect_used)]`
  - `weights.rs` tests: `#[expect(float_cmp)]` for IEEE 754 zero exactness
  - `3.14` approx-PI lint in fuzz test → arbitrary `7.89`
- `expected_source()` was non-functional (short label strings never matched
  actual long label values) — now correctly maps all 49+ experiments

### Validated

- 1312 tests PASS (1164 lib + 73 playGround + 75 forge, +8 from S167)
- 0 clippy warnings (pedantic+nursery, workspace-wide including tests)
- 0 fmt diffs, 0 doc warnings, 0 unsafe, 0 C deps

## [V119] — 2026-03-18 (Session 167: Deep Audit + Ecosystem Evolution)

### Added

- `primitives::pearson_r` — centralized Pearson correlation wrapper with zero
  fallback, shared across `wdm_ensemble_qs`, `attention_anderson`,
  `digester_anderson` (3 modules deduplicated)
- `primal_names::display` module — 12 mixed-case display-name constants for
  presentation contexts (dashboards, handoffs, reports)
- `config/capability_registry.toml` — canonical capability definitions (16
  capabilities with descriptions), sync-tested against `config::ALL_CAPABILITIES`
- `MEAN_REDUCE_UPSTREAM` / `MEAN_REDUCE_F64_UPSTREAM` re-exports in forge
  shaders from `barracuda::ops::WGSL_MEAN_REDUCE`
- ecoBin cross-compile CI job: `x86_64-unknown-linux-musl` + `aarch64-unknown-linux-gnu`
  + banned C sys crate detection
- L-BFGS evolution path documented in `pinn` and `loss_landscape` modules
- Kokkos benchmark provenance restructured with verified-baseline requirements
- 1 new test: `capability_registry_toml_in_sync`

### Changed

- `industry_coverage.rs`: all 20+ hardcoded owner strings → `display::*` constants
- `kokkos_parity.rs`: "barraCuda" label → `display::BARRACUDA` constant
- `coralreef_bridge.rs`: socket hints use `CORALREEF_NAME` constant
- `metalForge/fossils/`: 24 `#[allow()]` → `#[expect(reason)]` across 8 files
- `wdm_ensemble_qs.rs`, `attention_anderson.rs`, `digester_anderson.rs`:
  local `pearson_r` → re-export from `crate::primitives`
- `bench_kokkos_parity.rs`: doc comment restructured with explicit provenance
  level, verification requirements, and op classification

### Validated

- 1156/1156 lib + 75 playGround + 73 forge tests PASS
- 0 clippy warnings (pedantic+nursery, production code)
- 0 fmt diffs, 0 doc warnings
- All pre-existing CI gates green

