# README — page 7 of 7

## Session 155 — Cross-Spring Absorption: primal_names, tolerances.py, provenance trio

**Date**: 2026-03-16
**Session**: S155

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | Deep pull and review: 4 springs (hotSpring v0.6.31+, groundSpring V106, wetSpring V120, airSpring v0.8.2+) + 5 primals (coralReef Iter 49, loamSpine v0.8.8, rhizoCrypt v0.13.0-dev, sweetGrass v0.7.12, biomeOS) |
| **Phase 2** | `src/primal_names.rs`: ecosystem-aligned module with 11 primal constants + 4 capability domain constants (airSpring/groundSpring pattern) |
| **Phase 3** | `control/tolerances.py`: shared Python tolerance vocabulary mirroring 80+ Rust constants (wetSpring/airSpring pattern) |
| **Phase 4** | Deploy graph evolution: provenance trio nodes (rhizoCrypt, loamSpine, sweetGrass) as Phase 2b with `fallback = "skip"` (wetSpring/rhizoCrypt pattern) |
| **Phase 5** | Doc evolution: V106 handoff, all root docs updated, baseCamp + experiments journal, ecoPrimals baseCamp |

### Key Metrics

| Metric | Value |
|--------|-------|
| Primal constants centralized | 11 (TOADSTOOL, BEARDOG, SONGBIRD, NESTGATE, SQUIRREL, CORALREEF, RHIZOCRYPT, LOAMSPINE, SWEETGRASS, PETALTONGUE, BIOMEOS) |
| Domain constants | 4 (DAG, COMMIT, PROVENANCE, COMPUTE) |
| Python tolerance constants | 80+ (mirroring `src/tolerances/mod.rs`) |
| Deploy graph phases | 7 (Tower + provenance trio + ToadStool/NestGate + neuralSpring + health + provenance record) |
| Duplicate string literals eliminated | 5 (`config.rs` → `primal_names::*`) |
| Cross-spring patterns absorbed | 4 (airSpring primal_names, groundSpring primal_names, wetSpring tolerances.py, wetSpring/rhizoCrypt deploy graph provenance trio) |
| Primal evolutions reviewed | coralReef `coral-glowplug`, loamSpine Edition 2024, rhizoCrypt `capability_registry.toml`, sweetGrass chaos tests |
| New tests | 4 (2 primal_names + 2 deploy graph assertions) |
| Total tests | 1301 |

### Exp 111 — Cross-Spring Absorption

**Date**: 2026-03-16
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Absorb cross-spring patterns identified during comprehensive pull of 4 springs and 5 primals. Eliminate remaining duplicate string literals. Establish shared Python tolerance vocabulary. Wire provenance trio into deploy graph.
**Procedure**: Created `src/primal_names.rs` following airSpring/groundSpring pattern. Refactored `config.rs` to delegate all primal name constants to `primal_names::*`. Created `control/tolerances.py` mirroring 80+ Rust tolerance constants. Extended `graphs/neuralspring_deploy.toml` with Phase 2b provenance trio nodes (rhizoCrypt/loamSpine/sweetGrass) using `by_capability` resolution and `fallback = "skip"`.
**Findings**: The `primal_names` pattern from airSpring/groundSpring cleanly eliminates all remaining duplicate primal name strings. The Python tolerance mirror (wetSpring/airSpring pattern) ensures Python baseline scripts use the same named tolerance vocabulary as Rust validation — critical for cross-language reproducibility. The provenance trio deploy graph pattern from wetSpring/rhizoCrypt works directly for neuralSpring. Remaining evolution targets: Edition 2024 migration (following 4 primals), typed `BiomeOsError` (groundSpring V106 pattern), `sovereign_resolves_poisoning()` (hotSpring v0.6.31 pattern for f64 ML on consumer GPUs).

---

## Session 156 — Comprehensive Audit + IPC Discovery Fixes + Deep Debt

**Date**: 2026-03-16
**Session**: S156

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | Full codebase audit against ecosystem standards (completion, quality, validation, barraCuda health, GPU readiness, tests, ecosystem, primal coordination) |
| **Phase 2** | 2 critical IPC discovery bugs fixed (probe_capabilities format, coralreef_bridge manifest path) |
| **Phase 3** | Deep debt execution: 3 validators to harness, magic tolerance, atomic IDs, typed BiomeOsClient, Squirrel capability discovery, ProvenanceLevel enum |
| **Phase 4** | Doc evolution: V107 handoff, all root docs updated, experiments journal, wateringHole, scripts synced |

### Key Metrics

| Metric | Value |
|--------|-------|
| Critical bugs fixed | 2 (P1: probe_capabilities format, P2: coralreef_bridge manifest-vs-socket) |
| Validators converted to harness | 3 (sovereign_compile, mixed_composition_pipeline, batched_spectral) |
| New typed IPC client | 1 (BiomeOsClient — nucleus.*, capability.*) |
| Clients evolved to capability-based | 1 (SquirrelClient → discover_by_capability) |
| Magic numbers eliminated | 1 (1e-10 → tolerances::CROSS_LANGUAGE) |
| Files modified | 12 |
| Files created | 1 (biomeos_client.rs) |
| Lib tests | 1128 |
| Total tests | 1301 |
| Clippy warnings | 0 (pedantic+nursery) |

### Exp 112 — Comprehensive Audit + IPC Discovery Fixes

**Date**: 2026-03-16
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Full audit against wateringHole ecosystem standards. Identify and fix completion gaps, code quality issues, validation fidelity problems, and IPC coordination bugs before V107 handoff.
**Procedure**: Audited all active source (src/, playGround/src/, metalForge/forge/src/) against 8 categories. Found 2 critical IPC bugs, 3 medium issues, 5 low items. Executed all fixes, verified with clippy/fmt/test/doc zero-warning gates.
**Findings**: The `probe_capabilities` bug in `ipc_client.rs` was silently breaking capability-based discovery for any primal returning the object response format — `discover_by_capability()` would fall through to name-based fallback every time. The `coralreef_bridge` bug would cause callers to try connecting to a `.json` file as a Unix socket. Both bugs masked by the fallback chains but would cause capability-first discovery to never work. The `BiomeOsClient` pattern should be adopted by the primal binary itself — currently `biomeos.rs` uses ad-hoc `forward_to_primal_raw` calls which now have atomic IDs but lack the typed method structure. Edition 2024 migration and typed `BiomeOsError` remain as future evolution targets.

---

## Session 157 — Deep Debt + Idiomatic Rust + Tower Atomic (Zero C Deps)

**Date**: 2026-03-16
**Session**: S157

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | 5 blanket `#![expect(clippy::pedantic,...)]` evolved to targeted `#[expect()]` with documented reasons across 5 binaries |
| **Phase 2** | Primal binary smart-refactored: 3 function extractions, `std::env::set_var` eliminated, SIGTERM handler evolved, discovery/folding/spectral sub-modules cleaned |
| **Phase 3** | Error handling evolution: `expect()`/`unwrap()`/`panic!()` → `Result<()>`, `let...else`, `process::exit(1)` |
| **Phase 4** | Large file refactoring: `validate_modern_cross_spring` 949→865 LOC (`bench_row!` macro), `validate_gpu_pure_workload_all` `check_gpu_f32_mean` extraction |
| **Phase 5** | **Tower Atomic evolution**: reqwest+ring removed, `songbird_http` module routes all HTTP through Songbird IPC. Zero C dependencies in entire workspace |
| **Phase 6** | Dependency fixes: `bytemuck` 1.14→1.21 alignment, hardcoded paths → env vars, Kokkos placeholder provenance documented |
| **Phase 7** | Root docs, handoffs, baseCamp, experiments, specs, gen3 baseCamp updated. V108 handoff |

### Key Metrics

| Metric | Value |
|--------|-------|
| Blanket lint suppressions eliminated | 5 binaries |
| Functions extracted (primal binary) | 3 (`push_petaltongue_scenario`, `spawn_lifecycle_tasks`, `accept_loop`) |
| Production `expect()`/`panic!()` eliminated | 5 |
| Largest file reduction | 949 → 865 LOC (validate_modern_cross_spring) |
| C dependencies eliminated | reqwest, ring, rustls (all via Tower Atomic) |
| New modules | 1 (`playGround/src/songbird_http.rs`) |
| Lib tests | 1128 |
| Clippy warnings (pedantic+nursery, -D warnings) | 0 |
| Format diffs | 0 |

### Exp 113 — Deep Debt + Idiomatic Rust Evolution

**Date**: 2026-03-16
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Execute on all audit findings from S156. Evolve to modern idiomatic Rust, eliminate C dependencies, refactor large files smart (not just split), evolve unsafe/error-prone patterns.
**Procedure**: Removed blanket lint suppressions from 5 binaries, ran `cargo clippy --fix` to expose specific issues, applied targeted `#[expect()]` with reasons. Refactored primal main.rs (147→split functions). Replaced `std::env::set_var` (deprecated Rust 2024) with value passing. Evolved HfHub from reqwest to Tower Atomic (Songbird IPC). Extracted bench_row! macro for validation benchmark boilerplate. Verified zero warnings, zero format diffs, 1128 tests pass.
**Findings**: The Tower Atomic pattern (BearDog + Songbird = Pure Rust HTTPS) cleanly replaces reqwest for all HTTP use cases. Model downloads use `download_to_file` (Songbird writes to disk), API calls use `get_json`. The blanket pedantic suppressions were masking only 3-5 actual issues per binary — most code was already pedantic-clean. The `bench_row!` macro eliminated ~60 lines of repetitive benchmark timing code while improving readability.

### Exp 114 — Root Docs + Handoff + Gen3 baseCamp Update

**Date**: 2026-03-16
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Sync all documentation to V108 state. Archive superseded V107 handoff. Update ecosystem-level docs. Craft toadStool/barraCuda absorption handoff.
**Procedure**: Updated README.md, whitePaper/baseCamp/README.md, specs/BARRACUDA_REQUIREMENTS.md (v0.3.3→v0.3.5 refs), wateringHole/README.md (V108 active, V107 archived), experiments journal (S157 + Exp 113-114), ecoPrimals/whitePaper/gen3/baseCamp/README.md, PRIMAL_REGISTRY.md (neuralSpring V108/S157).
**Findings**: Documentation was 2 sessions behind (referencing V106/S155). Gen3 baseCamp referenced S156 but not S157. PRIMAL_REGISTRY had neuralSpring at V98/S145 — significantly stale; updated to V108/S157 with Tower Atomic and zero C deps highlights.

## Session 163 — Edition 2024 + Health Probes + Property Testing

**Date**: 2026-03-17
**Session**: S163

### Experiment 112 — Edition 2024 + Health Probes + Property Testing

**Motivation**: Prepare neuralSpring for Rust Edition 2024. Add health probes for IPC/orchestration integration. Introduce property-based testing for primitives. Strengthen IPC resilience patterns.

**Procedure**:
1. **Rust Edition 2024 upgrade** across all 3 workspace crates (neural-spring, neuralspring-playground, neural-spring-forge).
2. **Reserved `gen` keyword**: Renamed to `genomes`/`record` in 8 validation binaries.
3. **Let chains**: ~15 nested `if let` patterns collapsed to `if let ... && let ...`.
4. **Closure pattern fixes**: Edition 2024 implicit dereference rules applied.
5. **`health.liveness` + `health.readiness` IPC probes**: Config, niche, dispatch, handlers, MCP tools.
6. **`src/ipc_resilience.rs`**: RetryPolicy (exponential backoff) + CircuitBreaker (Closed/Open/HalfOpen).
7. **6 proptest invariants** for primitives (softmax, entropy, relu, rk4).
8. **deny.toml**: unknown-git=deny, advisory DB URLs.
9. **DispatchOutcome**: classify_response, is_protocol_error, is_method_not_found.
10. **Tolerance provenance**: 6 constants enriched with validation citations.

**Findings**: 1295 tests (1152 lib + 70 playGround + 73 forge), zero warnings, zero regressions. All Edition 2024 migrations complete. Health probes enable orchestration readiness. Proptest invariants catch edge cases. V114 handoff.

---

## Session 162 — Cross-Ecosystem Absorption Execution

**Date**: 2026-03-16
**Session**: S162

### Exp 119 — Cross-Ecosystem Pattern Absorption (airSpring/groundSpring/healthSpring/sweetGrass)

**Motivation**: Cross-ecosystem review identified 6 P1 absorption opportunities from sibling springs.
neuralSpring's `parse_capability_list()` only handled 2 formats while airSpring handles 5. Socket
discovery was not generic (no env-var override per primal). No RPC response classification. No
circuit breaker for transient IPC failures. GPU dispatch params used bare `as u32` casts.

**Procedure**:
1. Evolved `parse_capability_list()` from 2-format to 5-format (flat, object array, nested,
   double-nested, result wrapper) — airSpring V0.8.7 pattern. Changed return type from
   `Result<Vec<String>>` to `Vec<String>` for defensive probing.
2. Added `socket_env_var()`, `address_env_var()`, `discover_primal()` — sweetGrass/groundSpring
   V112 pattern. Checks `{UPPER}_SOCKET` env var first, then falls back.
3. Added `DispatchOutcome` enum (`Ok`, `ProtocolError`, `ApplicationError`) — groundSpring V112
   pattern for RPC response classification and graceful degradation.
4. Added `resilient_call()` with atomic circuit breaker + exponential backoff (50ms/100ms) —
   healthSpring V32 pattern. Short-circuits if primal recently unavailable (5s cooldown).
5. Created `src/safe_cast.rs` with `usize_u32()`, `usize_u64()`, `usize_f64()`, `f64_f32()`
   — groundSpring V112 pattern. Applied to `gpu_ops/bio/evolution.rs` (9 casts) and
   `gpu_ops/bio/activation.rs` (7 casts). GPU dispatch params now checked via `TryFrom`.
6. Converted all 1642 remaining `eprintln!` → `println!` across 186 src/ files. Zero `eprintln!`
   workspace-wide.
7. Evolved hardcoded primal names in tests to use `primal_names::` constants.

**Findings**: 1276 tests (1133 lib + 70 playGround + 73 forge), 0 warnings, 0 `eprintln!`
workspace-wide. All new patterns are backward-compatible — `call()` still wraps `call_typed()`,
existing callers unchanged. The circuit breaker uses `AtomicU64` for lock-free state.

---

## Session 161 — Doc Cleanup + Structured Logging Completion

**Date**: 2026-03-16
**Session**: S161

### Exp 118 — Hardcoded Path Elimination + Structured Logging Completion

**Motivation**: Audit found 3 hardcoded `"biomeos.sock"` / `"biomeos/biomeos.sock"` paths (primal
main.rs, biomeos_client.rs, ipc_client.rs) and 28 `eprintln!` calls in playGround binaries.
These violate the agnostic/capability-based principle and structured logging standard.

**Procedure**: Replaced hardcoded paths with `config::BIOMEOS_SOCKET_SUBDIR` and
`config::BIOMEOS_ORCHESTRATOR_SOCKET`. Replaced 28 `eprintln!` in playGround binaries
(mcp_adapter, interactive, bench_inference, biomeos_client) with `log::info!/warn!/debug!`.
User-facing output converted to `println!`. Consolidated README session history (S155–S158).
Updated all root docs, baseCamp, experiments, wateringHole to S161. barracuda/toadstool
handoff refreshed. Archive sweep confirmed clean.

**Findings**: Zero `eprintln!` remaining in playGround src. Zero hardcoded socket paths.
All 1262 tests pass. No regressions. The `ipc_client.rs` BIOMEOS_SOCKET_SUBDIR constant was
a duplicate of the library's `config::BIOMEOS_SOCKET_SUBDIR` — now delegates via const reference.

## Session 160 — IPC Evolution: Structured Errors + compute.dispatch

**Date**: 2026-03-16
**Session**: S160

### Exp 117 — Structured IPC Error Absorption

**Motivation**: `ipc_client::call()` returns `anyhow::Result` — all IPC failures are opaque strings.
Callers cannot distinguish transient failures (socket not found, timeout) from application errors
(RPC error, invalid JSON). This blocks retry logic and circuit-breaker patterns.

**Procedure**: Absorbed `IpcError` typed enum from healthSpring V31 / rhizoCrypt V13. Seven variants
with phase-based discrimination. `call_typed()` returns `Result<Value, IpcError>`. `call()` preserved
as backward-compatible wrapper. `extract_rpc_error()` centralized from airSpring V0.8.6 pattern.
Typed `compute.dispatch` protocol added to `ToadStoolClient` (wetSpring V124 pattern).

**Findings**: Zero test regressions (1128 lib + 61 playGround). The `is_recoverable()` method
enables future circuit-breaker integration without changing call sites. `JsonRpcError::code`
evolved i32 → i64 for JSON-RPC 2.0 spec compliance — no runtime impact since all ecosystem
error codes fit in i32, but the type is now correct for the protocol.

## Session 159 — Cross-Ecosystem Absorption Execution

**Date**: 2026-03-16
**Session**: S159

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | `OrExit<T>` trait absorbed from wetSpring V123 — panic-free `process::exit(1)` for `Result`/`Option`, applied to 6 binaries |
| **Phase 2** | `deny.toml` created (groundSpring V110 / healthSpring V30 pattern) — supply-chain hygiene |
| **Phase 3** | Primal binary `eprintln!` → `log::info!/warn!/debug!` (18 calls, RUST_LOG controllable) |
| **Phase 4** | External dependency audit — zero C deps in neuralSpring (only `cc` via blake3 in barraCuda) |
| **Phase 5** | Stale `clippy::expect_used` pruned from 2 binaries now at zero `.expect()` calls |

**Key metrics**: 1128 lib + 61 playGround tests, 0 clippy warnings, 0 unfulfilled expectations, 0 fmt diffs.

### Exp 116 — OrExit<T> Absorption

**Motivation**: Other springs (wetSpring, groundSpring, healthSpring) have adopted `OrExit<T>` for
zero-panic validation binaries. `process::exit(1)` produces clean stderr without stack traces,
which is more suitable for CI/headless environments than `panic!`/`expect`.

**Procedure**: Implemented trait in `validation::OrExit` with `unwrap_or_else` closures (Clippy nursery
clean). Applied to all binaries with setup `.expect()` (tokio runtime + GPU init). Pruned stale
`clippy::expect_used` from binaries now at zero `.expect()`.

**Finding**: 6 binaries converted. 2 binaries (`diagnose_f64_regression`, `bench_cross_spring_shader_evolution`)
reached zero `.expect()` — their `clippy::expect_used` suppression became unfulfilled and was removed.
Remaining binaries still need `clippy::expect_used` for GPU dispatch calls.

---

## Session 158 — Cross-Ecosystem Absorption + Deep Debt Continuation

**Date**: 2026-03-16
**Session**: S158

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | `#[allow()]` → `#[expect(reason)]` complete, stale expectations pruned, zero unfulfilled across `--all-targets` |
| **Phase 2** | `temp-env` adopted for safe env var testing (26 `set_var` → `temp_env::with_var`, Rust 2024 ready) |
| **Phase 3** | `validate_barracuda_tensor.rs` 918→875 LOC via `check_binary_op` + `check_scalar_op` extraction |
| **Phase 4** | Hardcoded primal names → constants (discovery.rs, songbird_http, primal_client) |
| **Phase 5** | Full mock audit (test-only), unsafe audit (`#![forbid]`), external dep analysis (blake3/cc only) |

**Key metrics**: 1128 lib + 61 playGround tests, 0 clippy warnings, 0 unfulfilled expectations, 0 `#[allow()]` in active code, 0 hardcoded primal names in discovery paths.

### Exp 115 — Cross-Ecosystem Absorption Sweep

**Date**: 2026-03-16
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Execute on absorption priorities from cross-ecosystem review (S157). Adopt groundSpring zero-panic pattern, wetSpring `#[expect(reason)]` audit, airSpring primal name constants, petalTongue temp-env pattern.
**Procedure**: Migrated last `#[allow()]` to `#[expect()]` with `cfg_attr` for cross-cfg boundaries. Removed stale `clippy::unwrap_used` expectation after evolving `unwrap` → `expect`. Added temp-env for all env var tests (ipc_client + biomeos_client). Extracted `check_binary_op` and `check_scalar_op` from tensor validation. Replaced hardcoded primal strings with `primal_names::*` and `config::*` constants. Verified all mocks test-only, all code `#![forbid(unsafe_code)]`, only C-adjacent dep is blake3/cc via barraCuda.
**Findings**: The `#[expect()]` cross-cfg issue (wildcard import unfulfilled under `--test` but fulfilled under `--lib`) is solved by `#[cfg_attr(not(test), expect(...))]`. `temp-env` is zero-overhead in release builds and provides automatic save/restore. The tensor validation helpers reduce 72 lines of binary op boilerplate to 3 declarative calls. All discovery paths now use constants — zero literal primal strings in socket resolution.

---

## Session 164 — Deep Debt Evolution: Tolerance Naming, barraCuda Delegation, MSRV

**Date**: 2026-03-17
**Session**: S164

### Summary

| Phase | Description |
|-------|-------------|
| **Phase 1** | 7 inline tolerance literals named, registered in `domain_guards` category, wired to 6 validation binaries |
| **Phase 2** | `glucose_prediction::solve_symmetric` delegated to `barracuda::linalg::solve::solve_f64_cpu()` with ridge fallback |
| **Phase 3** | MSRV pinned (`rust-version = "1.87"`) across all 3 workspace Cargo.toml files |
| **Phase 4** | 6 hardcoded `/tmp` paths → `std::env::temp_dir()`, 2 test socket names → `niche::NICHE_NAME` |
| **Phase 5** | `partial_cmp().unwrap()` → `total_cmp()`, `tolerances/training.rs` extracted, doc clarity |

**Key metrics**: 1152 lib + 73 forge + 2 playGround + 9 integration tests, 0 clippy warnings (pedantic+nursery), 0 fmt diffs, all CI gates green.

### Exp 120 — Deep Debt: Tolerance Naming + barraCuda Math Delegation

**Date**: 2026-03-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Execute remaining deep debt items from S163 audit. Name all remaining inline tolerance literals, delegate local math to barraCuda, pin MSRV for reproducibility, evolve hardcoded paths to platform-agnostic patterns, improve idiomatic Rust.
**Procedure**: Identified 7 inline tolerance literals across 6 validation binaries. Added named constants to `tolerances/mod.rs` with scientific justification. Registered all 7 in `tolerance_registry!` under `domain_guards`. Analyzed 3 local math functions (`solve_symmetric`, `mat_mul_transpose`, `softmax_rows`) for barraCuda delegation — delegated `solve_symmetric` to `barracuda::linalg::solve::solve_f64_cpu()`; documented `mat_mul_transpose` and `softmax_rows` as intentional CPU-only references. Pinned `rust-version = "1.87"` in root, forge, and playGround Cargo.toml. Replaced `/tmp/` paths with `std::env::temp_dir()` in playGround tests. Evolved `partial_cmp().unwrap()` to `total_cmp()` in benchmark sorting. Extracted training tolerances into `tolerances/training.rs` submodule. Replaced hardcoded test socket names with `niche::NICHE_NAME`-based format.
**Findings**: The `barracuda::linalg::solve::solve_f64_cpu` public API is robust for delegation — handles near-singular matrices gracefully with error return (neuralSpring adds ridge fallback). The `cholesky_f64_cpu` function is `#[cfg(test)]`-gated in barraCuda and not suitable for library use. The `total_cmp()` method (stable since Rust 1.62) is the correct idiom for float sorting — handles NaN deterministically without `partial_cmp().unwrap_or()` workaround. Smart refactoring of `tolerances/mod.rs` into submodules prevents crossing the 1000 LOC limit while maintaining a coherent API via `pub use`. Hardcoded `/tmp` paths were the last platform-specific assumption in test code.

### Exp 121 — Ecosystem Absorption: FMA Sweep + IPC Proptest + Leverage Guide

**Date**: 2026-03-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Execute absorption candidates identified in cross-ecosystem review (Session 164). Three priorities: (1) `mul_add()` FMA precision from wetSpring V0.5.0, (2) proptest IPC fuzzing from groundSpring V113 pattern, (3) ecosystem leverage documentation for team coordination.
**Procedure**: Swept all production library code for `a * b + c` patterns eligible for `mul_add()` FMA — identified 14 genuine candidates across 10 modules (excluded index arithmetic, test code, and already-converted sites). Applied transformations. Added 3 `RetryPolicy`/`CircuitBreaker` property tests to `property_tests.rs` (delay bounds, state machine, rapid cycling). Added 5 IPC parsing fuzz tests to playground `ipc_client.rs` (arbitrary JSON resilience for `parse_capability_list`, `DispatchOutcome::classify_response`, `extract_rpc_error`; contract test for `IpcError::is_recoverable`; flat roundtrip preservation). Verified OnceLock GPU probe, FAMILY_ID discovery, and GemmF64 TransA/TransB were already implemented (3 items marked complete without changes). Created `specs/ECOSYSTEM_LEVERAGE_GUIDE.md` documenting absorption sources, composition interface, and evolution readiness.
**Findings**: neuralSpring already had 3 of 7 identified absorption candidates implemented (OnceLock in `gpu.rs` tests, FAMILY_ID in `discover_socket()`, GemmF64 deliberately kept local for n≤8). The `mul_add()` sweep found FMA candidates concentrated in accumulation loops (ridge regression, neural forward, Jaccard, mat_mul) and physics residuals (Burgers equation). The `coral_forge` module had 4 candidates — its triangle multiplicative gating and IPA distance loops benefit most from FMA precision. All 28 library property tests and 23 playground IPC tests pass. Zero new clippy warnings.

### Exp 122 — Doc Evolution: Stale Count Cleanup + barraCuda Sprint 7 Review + V117 Handoff

**Date**: 2026-03-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Motivation**: Root docs had stale test/binary/module counts from before S165 additions. barraCuda Sprint 6-7 added `execute_gemm_ex`, `WGSL_MEAN_REDUCE`, and 10 `mul_add()` evolutions that warrant review. Craft a comprehensive handoff for the toadStool/barraCuda team with actionable items.
**Procedure**: Verified actual counts via `cargo test` (1155 lib, 75 playGround, 73 forge), `ls src/bin/*.rs | wc -l` (267 binaries), `grep -c "^pub mod" src/lib.rs` (67 modules), `grep -rh "pub const.*f64" src/tolerances/ | wc -l` (225 named tolerances). Updated README, CHANGELOG, EVOLUTION_READINESS, CONTROL_EXPERIMENT_STATUS, DEPRECATION_MIGRATION, all specs/*.md, experiments/README.md, whitePaper/baseCamp/. Reviewed barraCuda CHANGELOG Sprint 6-7 for new APIs neuralSpring could leverage. Created V117 handoff with per-primal action items (hotSpring pattern). Archive sweep for stale code/docs/debris.
**Findings**: Counts had drifted by 3 lib tests, 5 playground tests, 7 binaries, and 20 modules since the last full count sync. Tolerance count was documented as "180+" but actual is 225 (growth from S147-S165 tolerance additions never updated the base number). barraCuda `execute_gemm_ex(trans_a, trans_b)` is available for A^T*A computations but neuralSpring's small-matrix `mat_mul_transpose` (n≤8) correctly stays local. `WGSL_MEAN_REDUCE` re-export could simplify local shader pipelines in future GPU work. barraCuda's own `mul_add()` sweep (Sprint 7, 10 sites) confirms ecosystem-wide FMA adoption.

### Exp 123 — Deep Ecosystem Audit + Evolution Execution

**Date**: 2026-03-18
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S167
**Motivation**: Comprehensive audit of neuralSpring against all wateringHole ecosystem standards (15 audit dimensions: completion status, code quality, validation fidelity, barraCuda dependency health, GPU evolution readiness, test coverage, ecosystem standards, primal coordination). Execute on all audit findings.
**Procedure**: Reviewed entire codebase (430+ Rust files, 267 binaries, 43 WGSL shaders, 92 Python scripts), all ecosystem standards documents, and sibling spring patterns. Identified 5 should-fix and 5 nice-to-have items. Executed all: centralized `pearson_r` (3 modules), display-name constants (20+ sites), fossil `#[allow()]` evolution (24 attributes), ecoBin CI job, capability registry, upstream mean reduction wiring, L-BFGS documentation, Kokkos provenance structure.
**Findings**: Production code is clean — zero unsafe, zero unwrap in library, zero mocks outside tests, zero TODO/FIXME, all files under 1000 LOC. Inline tolerance literals flagged in audit are actually in `#[cfg(test)]` blocks (false positive). `pearson_r` "duplication" was already delegating to barraCuda — consolidated the wrapper. Fossil `#[allow()]` attributes are the last non-`#[expect()]` instances in the workspace. ecoBin compliance needs musl CI verification. `capability_registry.toml` closes the SPRING_AS_NICHE_DEPLOYMENT_STANDARD gap.
**Result**: 1156/1156 tests PASS (+1 new sync test). Zero new clippy warnings. V118 handoff crafted.

---

## Session S176–S177 — Deep Audit + NUCLEUS Composition (2026-03-24 / 2026-04-10)

### Exp 124 — Deep Audit: IPC Resilience, Environment Centralization, GPU Module Refactor

**Date**: 2026-03-24
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S176
**Motivation**: Comprehensive deep audit execution: restore clippy zero-warning gate, centralize provenance environment strings, wire IPC resilience patterns into production code, refactor GPU module for maintainability, expand integration test coverage.
**Procedure**: Fixed 6 clippy test-code errors (similar_names, unwrap_used). Centralized 19 provenance environment literals into 2 constants. Wired `RetryPolicy` + `CircuitBreaker` into `PetalTonguePushClient::send_rpc()`. Refactored `src/gpu.rs` (714 LOC) into `gpu/mod.rs` (475) + `gpu/tests.rs` (238). Expanded integration tests from 9 to 12 (full 49/49 provenance coverage).
**Result**: ~1,403 tests PASS (1,211 lib + 73 forge + 80 playGround + 12 integration + 25 tokio). Zero clippy. V126 handoff.

### Exp 125 — NUCLEUS Composition Validation Layer + Inference Wiring + ecoBin Harvest

**Date**: 2026-04-10
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S177
**Motivation**: The evolution path reaches primal composition: Python baselines validated Rust correctness, now Rust validates NUCLEUS composition patterns. Build the third validation layer: composition validators that prove proto-nucleate graph nodes can discover each other, advertise correct capabilities, and follow bonding policy.
**Procedure**: Built `validate_nucleus_composition` (niche bonding + capability coverage + node discovery + bonding rules), `validate_inference_composition` (Squirrel→neuralSpring inference chain), `validate_primal_discovery` (5-tier socket resolution). Created `src/validation/composition.rs` with JSON-RPC discovery, probes, BondType enum, skip-aware exit codes. Wired `inference.complete/embed/models` across niche.rs, config.rs, rpc_service.rs, handlers.rs. Built ecoBin harvest script. Fixed barraCuda paths across all Cargo.toml files. Exhaustive Precision enum handling (12 variants).
**Result**: ~1,392 tests PASS (1,225 lib + 73 forge + 80 playGround + 14 integration). 264 binaries, 518 `.rs` files. Composition validators pass standalone (exit 2 honest skip when no primals running). V127 handoff.

### Exp 126 — Composition Validation Phase: Three-Layer Stack Completion

**Date**: 2026-04-11
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S178
**Motivation**: Wire composition validators into `validate_all` meta-runner. Reconcile stale documentation. Align version strings across all specs. Complete the Python→Rust→NUCLEUS three-layer validation narrative.
**Procedure**: Added `COMPOSITION_BINARIES` to `validate_all.rs` with exit-2 honest skip handling (PASS/SKIP/FAIL). Updated `docs/PRIMAL_GAPS.md` (inference.* from `open` to `wip`, binary naming resolved, added Resolved section). Aligned barraCuda version strings to 0.3.11 across 3 spec files. Reconciled deploy graph V128/S178. Expanded `capability_registry.toml` to full 26 capabilities. Added NUCLEUS Composition Validation section to `EVOLUTION_READINESS.md` with primal IPC wiring status. Updated all root docs, baseCamp, wateringHole. Crafted V128 handoff for primal and spring teams.
**Findings**: The three-layer validation stack is structurally complete: (1) Python baselines validate science correctness, (2) Rust validators prove faithful porting with centralized tolerances and provenance, (3) composition validators prove NUCLEUS primal patterns (bonding, capability discovery, proto-nucleate graph resolution). Stale songbird sockets on dev machine cause exit-1 in composition validators — correct behavior (stale socket = real discovery that fails liveness). All quality gates pass: 1,225 lib tests, 0 clippy, 0 fmt, 0 doc, cargo-deny clean.
**Result**: 1,225/1,225 lib tests PASS, 12/12 integration PASS. 264 binaries. V128 handoff crafted.

### Exp 127 — Composition Evolution Sessions S179–S181+: 30-Capability Surface + Tier 3 IPC Parity

**Date**: 2026-04-11 — 2026-04-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Sessions**: S179–S181+
**Motivation**: Complete the evolution from Python→Rust validation to Python→Rust→Primal validation. Wire the primal proof: call NUCLEUS primals by capability via IPC, compare against deterministic Rust baselines. Align to what primalSpring has actually validated upstream.
**Procedure**: S179: deploy graph proto-nucleate alignment, capability surface expanded to 26. S180: deployment health triad, MCP parity, primalSpring graph reconciliation, plasmidBin metadata refresh. S181: full composition evolution — 30-capability surface, Squirrel inference routing, Tower Atomic discovery, `validate_composition_evolution` 5-phase validator. S181+: comprehensive audit remediation — manifest reconciliation, `GpuPreferred` dispatch, named tolerance constants, self-discovery fix (`primal_to_pkg_name`), science baselines for IPC round-trip validation (`validate_science_composition`), cross-team handoff.
**Findings**: The Tier 3 IPC parity validators (`science.spectral_analysis`, `science.ipr`, `science.hessian_eigen`, `science.disorder_sweep`) prove composition round-trip correctness. Science baselines are deterministic (seeded RNG) and centralized in `validation::composition::science_baselines()`. Proto-nucleate nodes now match upstream `downstream_manifest.toml` exactly.
**Result**: 1,230 lib tests PASS, 0 clippy, 0 fmt. V131 handoff. 5 composition validators. 30 registered capabilities.

### Exp 128 — Proto-Nucleate Alignment to Upstream primalSpring-Validated Composition

**Date**: 2026-04-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S181+ (continued)
**Motivation**: Evolve to primal composition that primalSpring has validated. Correct false R12 claim (nest_atomic/nestgate in proto-nucleate — was aspirational, not pushed upstream). Align composition code to upstream truth.
**Procedure**: Pulled upstream `primalSpring/` and `infra/wateringHole/`. Read upstream `downstream_manifest.toml` — neuralSpring proto-nucleate is `fragments = ["tower_atomic", "node_atomic", "meta_tier"]`, `depends_on = ["beardog", "songbird", "coralreef", "toadstool", "barracuda", "squirrel"]`. Fixed `inference_proto_nucleate_nodes()`: removed nestgate (spring-deploy only), added barracuda (`by_capability = "tensor.matmul"`). Added `PROTO_NUCLEATE_VALIDATION_CAPABILITIES` constant (7 IPC methods from manifest). Updated deploy graph header to clarify proto-nucleate vs spring-deploy distinction. Added `primal_names::BARRACUDA` discovery hint. Corrected PRIMAL_GAPS.md R12, Gap 7, Gap 2, Gap 5. Added barracuda to discovery probe targets. Updated all root docs, baseCamp, whitePaper, experiments. Created V132 handoff for primal/spring teams.
**Findings**: The proto-nucleate is a PURE PRIMAL composition — the spring validates AGAINST it, the spring is not IN it. The deploy graph (spring_deploy) is a SUPERSET that includes the spring binary + additional nodes like NestGate. This is correct by design, not a bug. `PROTO_NUCLEATE_VALIDATION_CAPABILITIES` (`tensor.matmul`, `tensor.create`, `compute.dispatch`, `inference.complete`, `inference.embed`, `stats.mean`, `crypto.hash`) defines the IPC surface the primal proof must exercise.
**Result**: 1,230 lib tests PASS, 0 clippy, 0 fmt. V132 handoff. Proto-nucleate nodes match upstream exactly. All docs updated and reconciled.

### Exp 129 — Level 5 Primal Proof Infrastructure: Capabilities Harness + IPC Dispatch + Stadial Enforcement

**Date**: 2026-04-17
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S182
**Motivation**: Close the gap between "validation capabilities codified as constant" and "Level 5 proof runs against a deployed NUCLEUS." Build the harness that exercises all 7 `PROTO_NUCLEATE_VALIDATION_CAPABILITIES` against their owning primals via IPC. Create the IPC dispatch module as the Level 5 counterpart to the Level 2 `Dispatcher`. Enforce stadial parity gate bans. Document barraCuda JSON-RPC surface gaps for upstream hand-back.
**Procedure**:
1. Created `src/bin/validate_proto_nucleate_capabilities.rs` — iterates all 7 capabilities, maps each to owning primal (barraCuda for `tensor.*`/`stats.*`, toadStool for `compute.dispatch`, BearDog for `crypto.hash`, Squirrel for `inference.*`), discovers socket, calls via IPC, validates parity against baselines, reports PASS/FAIL/SKIP with exit codes 0/1/2.
2. Created `src/ipc_dispatch.rs` (`IpcMathClient`) — typed Rust methods for `stats.mean`, `stats.std_dev`, `stats.weighted_mean`, `tensor.matmul`, `tensor.create`, `compute.dispatch`, `crypto.hash`, `inference.complete`, `inference.embed`. Discovery-based socket resolution, `IpcLivenessReport` for health probing.
3. Updated `deny.toml` — added `deny = [...]` banning `ring`, `openssl-sys`, `openssl`, `async-trait`, `rustls`, `ed25519-dalek`, `cmake`, `cc` (with `blake3` wrapper exemption). All stadial parity gate bans now enforced.
4. Created `rust-toolchain.toml` — `channel = "stable"`, MSRV enforced via `rust-version = "1.87"`.
5. Updated `PRIMAL_GAPS.md` — added Gap 11 (18-row barraCuda JSON-RPC surface gap table: eigh, Pearson, chi-squared, spectral density, linear solve, ESN, NN, belief propagation, Hessian, Boltzmann sampling, nautilus, dot, l2_norm, etc.). Added CE4 (IpcMathClient), CE5 (stadial enforcement), CE12 (capabilities harness).
6. Created `scripts/validate_clean_machine.sh` — Level 6 clean-machine NUCLEUS validation runner (Tier 2 + Tier 3 validators, env-driven socket discovery, exit 0/1/2).
7. Verified: all primal name string literals in handlers.rs already use `primal_names::` constants.
**Findings**: barraCuda's 32 JSON-RPC methods cover the core tensor/stats/compute surface but lack 18 domain-specific methods neuralSpring uses (eigendecomposition, Pearson correlation, chi-squared, spectral density, ESN, NN forward, belief propagation, Hessian, Boltzmann sampling). These are Level 5 IPC migration blockers requiring either barraCuda surface expansion or multi-method composition. `crypto.hash` correctly routes to BearDog (not barraCuda) — this was a manifest taxonomy issue, not a wiring bug.
**Result**: 1,234 lib tests PASS (+4 new ipc_dispatch tests), 0 clippy, 0 fmt, `cargo deny check` passes with bans. V133 handoff.

### Exp 130 — guideStone Evolution: Level 1 → Level 2 (primalspring::composition API, 5 Properties, neuralspring_guidestone)

**Date**: 2026-04-18
**Hardware**: Eastgate (i9-12900K, 32 GB DDR5, RTX 4070 12 GB)
**Session**: S183
**Motivation**: Evolve neuralSpring from guideStone Level 1 (IpcMathClient + validate_proto_nucleate_capabilities exist) to Level 2 (5 properties documented) with partial Level 3 (bare guideStone compiles and validates P1-P5 without primals). Follows primalSpring v0.9.15 GUIDESTONE_COMPOSITION_STANDARD.
**Procedure**:
1. Added `primalspring` as optional path dependency (`../primalSpring/ecoPrimal`) with new `guidestone` feature gate (implies `primal`).
2. Created `src/bin/neuralspring_guidestone.rs` — 4-phase validation binary: Phase 1 (bare properties: deterministic RNG, provenance registry integrity, ecoBin compliance, tolerance documentation), Phase 2 (discovery + liveness via `validate_liveness` on `["tensor", "security", "compute", "ai"]`), Phase 3 (domain science parity: 7 capabilities via `validate_parity`/`validate_parity_vec` + direct IPC calls), Phase 4 (additive NUCLEUS: BearDog signing receipt + Songbird discovery).
3. Created `docs/GUIDESTONE_PROPERTIES.md` — documents all 5 certified properties with evidence tables, readiness matrix, Level 3/4/5 blockers.
4. Updated `docs/PRIMAL_GAPS.md` — added Gap 13 (guideStone evolution), confirmed Gap 11 still open against actual barraCuda `REGISTERED_METHODS`.
5. Verified: `cargo check --features guidestone`, `cargo clippy` (pedantic+nursery, zero warnings), `cargo fmt --check`, `cargo deny check` all pass.
**Findings**: The primalSpring v0.9.15 blurb claims expanded barraCuda IPC surface (stats.correlation, linalg.solve, spectral.fft, etc.) but barraCuda's actual `REGISTERED_METHODS` still has exactly 32 methods. Gap 11 (18 surface gaps) remains accurate. hotSpring's guideStone (validate_chuna) absorbs composition patterns locally rather than depending on `primalspring` — neuralSpring opts for direct `primalspring` dependency to maintain API alignment. Properties 2 (Reference-Traceable) and 3 (Self-Verifying) are PARTIAL — machine-readable provenance JSON output and CHECKSUMS file are Level 3 blockers.
**Result**: 1,234 lib tests PASS (+0 new — guideStone is feature-gated binary, no lib tests added), 0 clippy, 0 fmt, `cargo deny check` passes. 268 binaries. V134 handoff.

---

*Experiment journals — following the hotSpring pattern.*
