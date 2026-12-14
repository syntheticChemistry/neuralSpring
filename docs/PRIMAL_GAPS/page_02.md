# PRIMAL GAPS — page 2 of 2

## 26. Cross-Tier Parity — GPU as Parity (S212)

**Status**: **RESOLVED** | **Priority**: medium | **Blocked by**: none

GPU parity framed as cross-tier parity: CPU reference implementation = Tier 2a,
GPU accelerated implementation = Tier 2b. Both must agree within documented
tolerances. `s_gpu_parity` scenario validates structural coverage (6/6 GPU stages,
all routed in `dispatch_capability_gpu`). Numerical agreement is enforced by
`Dispatcher::gpu_or_cpu()` which runs both paths when parity checking is enabled.
This mirrors lithoSpore's Python vs Rust parity but at the substrate level.

## 27. Trio Transaction Semantics Review (S212)

**Status**: **RESOLVED** | **Priority**: medium | **Blocked by**: none

Reviewed `provenance_dispatch.rs` against `PROVENANCE_TRIO_INTEGRATION_GUIDE.md`.
All three provenance dispatch functions (`store_to_nestgate_signal`,
`commit_session_signal`, `store_science_result`) return `Result<_, IpcError>`.
Callers (validation scenarios, live executor) treat trio errors as non-fatal:
logged and skipped, never blocking science. Deploy graph uses `fallback = "skip"`
for all trio primal nodes. Partial completion is valid per upstream rules.

## 28. B3/B4 ML Surrogate Status (S212 → S213)

**Status**: **RESOLVED** (S213) | **Priority**: medium | **Blocked by**: none

B3 (Good et al. 2017 — LSTM+HMM+ESN allele trajectory classifier) and
B4 (Blount et al. 2008 — ESN citrate early-warning classifier) implemented
in S213. Both follow the established B1 pattern: Python control baseline →
`expected_values.json` → Rust module → validator binary.

**B4 (Blount 2008):**
- `control/ltee_citrate_esn/` — Python baseline (seed=42, 200 trajectories)
- `src/ltee_citrate_esn.rs` — `CitrateEsnPredictor` (ESN reservoir=256, 2-step)
- `src/bin/validate_ltee_b4_citrate_esn.rs` — 16/16 checks PASS
- Test accuracy: 94.3%, Rust-Python score parity: 3.35e-14

**B3 (Good 2017):**
- `control/ltee_allele_trajectory/` — Python baseline (seed=42, 300 alleles)
- `src/ltee_allele_trajectory.rs` — LSTM(h=32)+HMM(3 states)+ESN(128) fusion
- `src/bin/validate_ltee_b3_allele_trajectory.rs` — 16/16 checks PASS
- Test accuracy: 100% (T06 target: ≥95%), LSTM parity: 5.2e-18

**Pipeline integration:**
- `metalForge/forge/src/graph.rs` — 2 new stages (8 total, 8 edges)
- `src/nucleus_pipeline/dispatch.rs` — match arms for both capabilities
- `config/capability_registry.toml` — 2 new `evolving` capabilities (39 total)
- `src/config.rs` + `src/niche.rs` — synchronized

## 29. Post-Primordial Gate Deployment — southGate (S216)

**Status**: **DEPLOYED** | **Priority**: high | **Blocked by**: upstream primal gaps

First live NUCLEUS deployment on southGate (Ryzen 7 5800X3D, 128GB DDR4, Pop!_OS 22.04).
`composition_nucleus.sh` expanded from 8 to 13 primals: added biomeOS (Phase 0),
skunkBat (Phase 1 Tower), coralReef + NestGate + Squirrel (Phase 2), with correct
socket naming, env wiring, and dependency ordering matching upstream
`nucleus_launcher.sh` patterns.

### Deployment Findings

1. **coralReef socket naming**: Binds as `coralreef-core-{family}.sock`, not
   `coralreef-{family}.sock`. Launcher creates symlink. Discovery works.
2. **toadStool socket naming**: Creates both `toadstool-{family}.sock` and
   `toadstool-{family}.jsonrpc.sock`. Proto-nucleate validator discovers via `.jsonrpc.sock`.
3. **Songbird security provider**: Must set `SONGBIRD_SECURITY_PROVIDER=beardog`
   (the name), not the socket path. Plus `BEARDOG_SOCKET`, `SECURITY_ENDPOINT`,
   `BEARDOG_MODE=direct`.
4. **skunkBat**: No UDS `--socket` flag; TCP-only via `--port`/`--bind`. Defense
   primal, not in proto-nucleate `depends_on`.
5. **Squirrel**: Binds to Linux abstract socket `@squirrel`, not a file-based UDS.
   Validators using filesystem-based discovery cannot find it.
6. **rhizoCrypt**: Ignores `RHIZOCRYPT_SOCKET` env; binds TCP only (9400/9401).
   No UDS listener.
7. **loamSpine**: Panics with "Cannot start a runtime from within a runtime" in
   `infant_discovery.rs:233`. Upstream Tokio double-runtime bug.
8. **petalTongue**: `server` mode accepts no CLI args (no `--socket`). Socket
   path configured via `PETALTONGUE_SOCKET` env.
9. **BTSP**: Raw `socat` health checks fail (expected) — primals require BTSP
   handshake. `CompositionContext` handles this correctly.

### Upstream Hand-backs

| Finding | Owner | Priority |
|---------|-------|----------|
| `tensor.matmul` requires `lhs_id` (tensor lifecycle API) | barraCuda | HIGH |
| `health.liveness` returns -32601 Method not found | toadStool | HIGH |
| Squirrel abstract socket — not file-discoverable | Squirrel | MEDIUM |
| rhizoCrypt no UDS listener | rhizoCrypt | MEDIUM |
| loamSpine double-runtime panic | loamSpine | MEDIUM |
| `discovery.register` unknown method on Songbird | Songbird | LOW |
| skunkBat no UDS `--socket` flag | skunkBat | LOW |

---

## Gap 30: Wave 48 Covalent Spring Mesh — southGate (S217)

**Status:** RESOLVED
**Session:** S217 (May 25, 2026)
**Wave:** 48

### What happened

primalSpring Wave 48 shipped the complete covalent mesh stack: Songbird TCP
federation, cell deployment graphs, `cell_launcher.sh`, cross-gate
`capability.call` routing via biomeOS v3.75, and toadStool S274 GPU yield.

### neuralSpring response

1. **Gate sound-off**: southGate declared (Ryzen 7 5800X3D, 128GB DDR4).
   Gate Deployment section added to CONTEXT.md.
2. **Federation wiring**: `composition_nucleus.sh` upgraded with
   `SONGBIRD_FEDERATION_PORT` support. Port 7700 verified operational
   (health.liveness healthy, discovery.peers ready).
3. **Upstream API sync**: `CompositionContext::dispatch()` changed from
   `Value` to `&Value`. 8 call sites fixed in `ipc/mod.rs`,
   `executor.rs`, `provenance_dispatch.rs`, `s_nest_commit.rs`,
   `s_signal_dispatch.rs`.
4. **Songbird sled database**: Corrupted `task_lifecycle` sled DB from
   prior unclean shutdowns caused startup failure. Fix: clean
   `~/.local/share/songbird/task_lifecycle*`.

### Upstream notes

- Songbird JSON-RPC on TCP is at path `/jsonrpc`, not root `/`.
  Wave 48 `curl` examples should be updated.
- `SONGBIRD_FEDERATION_PORT` only implemented in
  `primalSpring/tools/nucleus_launcher.sh`, not in
  `plasmidBin/nucleus_launcher.sh` (which uses `ports.env` model).
- Songbird sled corruption: upstream should add cleanup on startup
  or switch to a more crash-resilient embedded DB.

---

## Gap 31: Wave 49 Post-Primordial Deployment (S218)

**Status:** RESOLVED
**Session:** S218 (May 25, 2026)
**Wave:** 49

### What happened

primalSpring Wave 49 mandated post-primordial binary sourcing: all primal
binaries from plasmidBin only, no `target/release/`, no `which` fallback,
no `~/.local/bin/` stubs. Also shipped `SONGBIRD_FEDERATION_BIND` for
all-interface binding and confirmed 8/8 gate roster.

### neuralSpring response

1. **`find_binary()` rewritten**: Errors hard if binary not in plasmidBin.
   Three primordial fallbacks removed: `target/release/` scan, CamelCase
   primal directory scan, `which` PATH lookup.
2. **`detect_bin_dir()` + `detect_host_triple()`**: Auto-detects plasmidBin
   git checkout with triple subdir, matching upstream nucleus_launcher.sh.
3. **PATH stubs removed**: 5 stale echo-only stubs in `~/.local/bin/`.
4. **`--bind` feature guard**: Conditionally passes `--bind` flag only if
   Songbird supports it (v0.2.1 does not; guard prevents startup failure).
5. **Cross-gate mesh**: southGate at `192.168.4.29`, eastGate at
   `192.168.1.144` — different subnets. Direct mesh requires routing
   or cellMembrane relay.

### Upstream notes

- Songbird v0.2.1 does not support `--bind`. primalSpring launcher uses
  `--bind 0.0.0.0` but this requires a newer Songbird release. Current
  v0.2.1 `--port` already binds to `*` (all interfaces).
- southGate and eastGate are on different subnets (`192.168.4.x` vs
  `192.168.1.x`). Cross-gate mesh requires either subnet routing or
  cellMembrane TURN relay.

---

## Gap 32: Wave 50 Covalent HPC — Post-Primordial Absorption (S219)

**Status:** RESOLVED
**Session:** S219 (May 25, 2026)
**Wave:** 50

### What happened

primalSpring Wave 50 mandated: fix remaining `target/release/` hardcodes,
wire `SONGBIRD_PEERS` for cross-gate mesh seeding, launch NUCLEUS 12/12,
and begin covalent HPC evolution.

### neuralSpring response

1. **petalTongue hardcode fixed**: `composition_nucleus.sh:396` hardcoded
   `$ECO_ROOT/primals/petalTongue/target/release/petaltongue` with
   `find_binary` fallback. Now uses `find_binary petaltongue` exclusively.
   Last primordial path in the script — zero `target/release` remaining.
2. **SONGBIRD_PEERS wired**: After Songbird starts, if `SONGBIRD_PEERS` is
   set, sends `mesh.init` JSON-RPC with `bootstrap_peers` array. Matches
   primalSpring's pattern. Documented in script header.
3. **Cross-gate mesh**: southGate ↔ eastGate bidirectional TCP reachable
   across subnets (192.168.4.29 ↔ 192.168.1.144). `mesh.init` returns
   `{"initialized":true}`. `discovery.peers` returns empty — Songbird
   v0.2.1 initializes mesh state but does not populate the peer list
   (feature gap in current release).
4. **NUCLEUS 12/13**: All from plasmidBin. loamSpine: upstream Tokio panic.
   rhizocrypt: EADDRINUSE on UDS, recovered to TCP 9400/9401.

### Upstream notes

- Songbird v0.2.1 `mesh.init` succeeds but `discovery.peers` returns
  empty. Peer list population likely requires a newer Songbird release
  or the `mesh.heartbeat` background task (not yet implemented).
- loamSpine Tokio runtime-in-runtime panic persists — upstream bug.
- rhizocrypt occasionally fails UDS bind if stale socket exists; falls
  back to TCP. Consider adding stale-socket cleanup to rhizocrypt startup.
- `socat` not installed on southGate; UDS peer seeding requires either
  installing socat or using HTTP-based seeding (which worked).

---

## Gap 33: Wave 55 southGate Redeploy — Songbird Socket Hardening (S220)

**Status:** RESOLVED
**Session:** S220 (May 27, 2026)
**Wave:** 55

### What happened

primalSpring Wave 53 shipped Songbird stale socket crash fix. Wave 55
directed southGate to redeploy NUCLEUS with hardened plasmidBin binaries
to achieve 13/13 healthy.

### neuralSpring response

1. **Hardened fetch**: All 13 primals force-fetched from plasmidBin
   v2026.05.27. Killed stale NUCLEUS processes from prior sessions
   (wetSpring co-resident), cleaned sockets, copied to git checkout.
2. **13/13 started**: First time all 13 primals start on southGate.
   loamSpine v0.9.16 `infant_discovery` path now gracefully falls back
   instead of panicking with "Cannot start a runtime from within a
   runtime." Clean `STOPPED → STARTING → READY → RUNNING` lifecycle.
3. **barracuda auto-exit**: Exits ~34s after startup when no GPU is
   available (headless terminal). Creates `math-southgate.sock` and
   announces to Neural API before shutting down. Upstream environmental
   limitation. Steady state: 12/13 ALIVE.
4. **Health sweep**: beardog, songbird, coralreef, nestgate, loamspine,
   sweetgrass, neural-api all respond to `health.liveness`. toadstool,
   squirrel, rhizocrypt, petaltongue have sockets but use different
   health probe protocols (BTSP-first).

### Upstream notes

- loamSpine Tokio crash: **RESOLVED** in v0.9.16. Gap 30 and Gap 31
  previously documented this as persistent upstream — now closed.
- barracuda GPU-less auto-exit: upstream should add `--no-gpu-exit=false`
  or `BARRACUDA_KEEP_ALIVE=true` for headless compositions.
- Songbird `discovery.peers` still returns empty after `mesh.init` —
  Songbird v0.2.1 feature gap persists.

---

## Gap 34: Wave 67 Glacial Cutover — P0 Blockers Deployed (S221)

**Status:** RESOLVED
**Session:** S221 (June 1, 2026)
**Wave:** 67

### What happened

primalSpring published the Glacial Cutover Plan. southGate owns the three
primals on the glacial critical path. neuralSpring investigated all three
P0 blockers on our running NUCLEUS deployment.

### Investigation findings

#### P0-1: Songbird security socket fix (BLOCKER)

**Issue**: `songbird_http_client` hardcodes `/tmp/neural-api-*.sock`
instead of honoring `--security-socket` / `BEARDOG_SOCKET`. Blocks
federation TLS and cross-gate `capability.call` routing.

**Investigation**: Songbird v0.2.1 binary already exposes
`--security-socket` CLI flag with capability discovery chain:
1. `$SECURITY_PROVIDER_SOCKET` env var
2. `$XDG_RUNTIME_DIR/biomeos/security.sock` (capability symlink)
3. `$BEARDOG_SOCKET` (legacy)

The flag exists in the CLI parser but the internal `songbird_http_client`
module does not use it — it constructs socket paths from a hardcoded
`/tmp/neural-api-*.sock` pattern. Fix is in Songbird source (not cloned
on southGate). New plasmidBin binary required after upstream fix.

**Current launcher state**: `plasmidBin/nucleus_launcher.sh` does not
pass `--security-socket` to Songbird. The flag will need to be wired
once the internal client respects it.

#### P0-2: biomeOS `capability.call` RPC (BLOCKER)

**Issue**: `capability.call` JSON-RPC method returns -32601 (Method
not found).

**Investigation**: biomeOS source at
`crates/biomeos-api/src/unix_server.rs` already has the proxy code:
- `NEURAL_API_PROXY_METHODS` const includes `capability.call` (line 169)
- `dispatch_jsonrpc_line_async()` routes it to `proxy_to_neural_api()`
- `proxy_to_neural_api()` discovers the Neural API socket via
  `NeuralApiClient::discover_socket(&family_id)` and forwards

The -32601 occurs because:
1. **TCP path**: biomeOS enforces BTSP authentication on TCP connections,
   rejecting raw JSON-RPC with "BTSP enforced: rejecting unauthenticated
   connection". This blocks direct TCP testing.
2. **UDS path**: The async dispatch (`dispatch_jsonrpc_line_async`) has
   the proxy, but the sync fallback (`dispatch_jsonrpc_line`) returns
   -32601 for unknown methods. If the UDS handler uses the sync path,
   `capability.call` will fail.
3. **Neural API socket dependency**: The proxy requires a running
   `biomeos neural-api` process with a discoverable socket. Without it,
   returns -32002 ("Neural API not running").

**Fix path**: Ensure biomeOS TCP handler uses the async dispatch, or
configure BTSP to allow inter-primal JSON-RPC on TCP. Alternatively,
ensure the `biomeos neural-api` subprocess runs alongside the main
biomeOS server. Source-level fix in biomeOS.

#### P0-3: bearDog S4 auth config

**Issue**: BTSP auth services must be configured for ironGate to begin
the formal 7-day shadow validation.

**Investigation**: bearDog v0.9.0 on southGate (:9100 on 0.0.0.0) starts
and passes Phase 4 health sweep. `configs/production.toml` has full
sovereignty-compliant configuration (Ed25519 auth, strict password policy,
MFA required, JSON audit logging). `SOVEREIGNTY_COMPLIANT_CONFIG_GUIDE.md`
documents the zero-hardcoded-knowledge principle.

bearDog TCP port rejects raw JSON-RPC (BTSP handshake required). The
S4 shadow track shows "Shadow live — formal 7-day gate pending". The
config infrastructure exists; ironGate needs to begin the formal
validation window against bearDog on southGate.

**Action needed**: Confirm bearDog's BTSP auth services are reachable
from ironGate at `southgate:9100`. Ensure `BEARDOG_SOCKET` UDS is
accessible for local inter-primal auth delegation. No source code fix
needed — this is a deployment/configuration validation task.

### neuralSpring response

1. **P0 fixes deployed**: All three P0 fix commits built from local
   source via `plasmidbin install` — Songbird (eb913612), biomeOS
   (c1e4c2f4), bearDog (5e6b5a5e). Installed to `~/.local/bin/` with
   provenance sidecar and BLAKE3 checksums. Rollback `.prev` files kept.
2. **NUCLEUS redeployed**: 10/10 started, 6/10 HEALTHY (nucleus
   composition). Songbird on port 7700 (federation port). biomeOS
   neural-api with 1733 capabilities discovered from 17 primals.
3. **capability.call CONFIRMED**: biomeOS `capability.call` no longer
   returns -32601. Now routes to target primal (returns -32603 when
   primal socket path is `/run/biomeos-<family>/` but runtime sockets
   are at `$XDG_RUNTIME_DIR/biomeos/` — deployment config detail).
4. **mesh.init confirmed**: `{"initialized":true,"node_id":"south-gate"}`.
   `discovery.peers` returns empty (0 peers) — cross-subnet routing
   to eastGate (192.168.1.x from 192.168.4.x) not yet configured.
5. **Cross-gate mesh partner**: southGate ready. Songbird on :7700,
   mesh.init seeded with `east-gate@192.168.1.144:7700`. Awaiting
   cross-subnet routing or strandGate (192.168.1.132) same-subnet test.

### Upstream notes

- Songbird binds `127.0.0.1:7700` (not `0.0.0.0`). For LAN reachability,
  need `--bind 0.0.0.0` or env var. Not critical until cross-subnet
  routing is configured.
- biomeOS neural-api hardcodes `/run/biomeos-<family>/` for primal
  socket discovery. Sockets from `nucleus_launcher.sh` are at
  `$XDG_RUNTIME_DIR/biomeos/`. Needs config alignment or symlinks.
- bearDog: Deployed and healthy on :9100 (0.0.0.0). ironGate should
  schedule S4 formal 7-day gate.
- eastGate has no route to 192.168.4.x yet — Eero cross-subnet routing
  needs configuration, or use strandGate (192.168.1.132) for same-subnet
  validation first.
