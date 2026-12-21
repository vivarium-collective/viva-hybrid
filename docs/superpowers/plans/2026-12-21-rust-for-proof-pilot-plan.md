# Rust-for-proof pilot — implementation plan

> **For agentic workers:** execute task-by-task (subagent-driven or inline). Steps use
> checkbox (`- [ ]`) syntax. TDD throughout.

**Goal:** Demonstrate end-to-end "Rust-for-proof": a **Kani-proven conservation
property** on viva-hybrid's firing kernel, **lifted into the `RustHybridStep`
vivarium contract** as a `trust: proven` `ensures`, with a **config contract**
(`config_requires`/`config_ensures`) **surfaced over MCP** plus a `validate_config`
tool — so an agent gets the proven guarantee *and* pre-run config validation through MCP.

**Architecture:** The irreducible numeric oracle stays an axiom; the *firing* update
(pure integer stoichiometry) is provable. We prove it with Kani in the viva-hybrid
crate, then attach a structured contract to the Python `RustHybridStep` carrying the
proven `ensures` (with `trust: proven` + the proof harness name) and the config
contract; vivarium-workbench's MCP surfaces it and adds `validate_config`.

**Tech stack:** Rust + Kani 0.68 (`crates/viva-hybrid`); Python process-bigraph Step
(`RustHybridStep`); vivarium-workbench `lib/mcp_process.py` + `lib/mcp_server.py`.

**Spec:** `2026-12-21-process-contract-requires-ensures-design.md` (this directory).

## Global Constraints

- **Kani proofs: addition/comparison-only.** Symbolic 64-bit *multiply* bit-blasts →
  CBMC hangs (measured: 59 min, killed). Mass conservation as a **sum** avoids it.
  General-moiety (dot-product) proofs are deferred to Creusot (out of pilot scope).
- Proven property must be **honest/true**: bit-exact integer conservation, with a
  `requires` for representability where the real path uses `f64` (|count| < 2^53).
- All contract additions are **additive**; no change to simulation numbers.
- **Pilot carries `ensures`+`trust` as structured Step annotations**; the formal
  `ProcessContract.ensures`/`trust` field in bigraph-schema is **deferred to Layer 0**
  (keeps the pilot to viva-hybrid + vivarium-workbench).
- Worktree per repo (`viva-hybrid`, `vivarium-workbench`); fail-loud on config
  violation; macOS has `gtimeout`, not `timeout`.

## Review Focus

- A reaction that is NOT mass-balanced must be rejected by `config_requires` (not
  silently given a false `proven` ensures). Test in Task 2/3.
- `validate_config` on a config violating `config_requires` must fail loud with the
  offending finding, not pass. Test in Task 3.
- Counts near/over 2^53 on the f64 path: the `requires` must name representability so
  the proven ensures isn't claimed outside its domain. Test in Task 2.
- The proven `ensures` must be tied to a Kani harness that actually runs (name match),
  so "proven" is falsifiable, not decorative. Test in Task 1 CI script.
- `trust` must round-trip through describe/MCP unchanged (no silent downgrade to axiom).

---

### Task 1: Proven integer firing kernel (viva-hybrid crate)

**Files:**
- Create: `crates/viva-hybrid/src/conserve.rs`
- Modify: `crates/viva-hybrid/src/lib.rs` (add `pub mod conserve;`)
- Create: `scripts/verify.sh` (runs `cargo kani`, asserts the harness verifies)
- Test: in `conserve.rs` (`#[cfg(test)]` unit + `#[cfg(kani)]` proof)

**Interfaces:**
- Produces: `conserve::apply_firing(counts: &mut [i64], stoich: &[(usize, i64)])` —
  applies one event's integer stoichiometry; `conserve::total(x: &[i64]) -> i64`;
  Kani harness `conserve::proofs::mass_balanced_firing_conserves_total`.

- [ ] **Step 1 (RED, unit):** `#[test] fn fires_and_conserves_balanced()` — build a
  balanced reaction (`A->B`, stoich `[(0,-1),(1,+1)]`), apply to `[5,2]`, assert
  `[4,3]` and `total` unchanged. Run: `cargo test -p viva-hybrid conserve` → FAIL
  (module missing).
- [ ] **Step 2 (GREEN):** implement `apply_firing` + `total` in `conserve.rs`; wire
  `pub mod conserve;`. Run the unit test → PASS.
- [ ] **Step 3 (proof):** add `#[cfg(kani)] mod proofs` with
  `mass_balanced_firing_conserves_total` (the spike, productionized: explicit range
  bounds — NO `.abs()`; `kani::assume(total(&s)==0)`; assert `before==after`) and a
  `#[kani::should_fail]`-style guard proving the unbalanced case is NOT conserved
  (documents the discrimination).
- [ ] **Step 4 (verify):** `scripts/verify.sh` runs `cargo kani` and greps
  `VERIFICATION:- SUCCESSFUL` for the harness; exits non-zero otherwise. Run it →
  SUCCESSFUL. (Expected ~9s.)
- [ ] **Step 5 (commit):** `git add` crate + script; commit
  `feat(viva-hybrid): Kani-proven integer firing conservation`.

### Task 2: Attach the proven contract to `RustHybridStep` (viva-hybrid Python)

**Files:**
- Modify: the module defining `RustHybridStep` (locate via
  `grep -rl 'class RustHybridStep' python viva_hybrid`)
- Test: `python/tests/test_rust_hybrid_contract.py`

**Interfaces:**
- Consumes: Task 1's harness name (`mass_balanced_firing_conserves_total`).
- Produces: `RustHybridStep.contract` (or `.describe_contract()`) returning
  `{config_requires:[...], config_ensures:[...], ensures:[{expr, trust, proof}]}`.

- [ ] **Step 1 (RED):** `test_contract_reports_proven_conservation` — the Step's
  contract has an `ensures` whose `expr` is the total-conservation law, `trust ==
  "proven"`, `proof == "kani:mass_balanced_firing_conserves_total"`. FAIL.
- [ ] **Step 2 (RED):** `test_config_requires_mass_balance` — a config declaring a
  non-mass-balanced reaction fails `config_requires`; a balanced one passes. FAIL.
- [ ] **Step 3 (GREEN):** attach the structured `contract` to `RustHybridStep`:
  `config_requires` = `dt > 0`, `all reactions mass-balanced (sum(stoich)==0)`,
  `representable (max|count| < 2^53)`; `config_ensures` = face determined;
  `ensures` = `{expr:"sum(outputs.counts.new) == sum(inputs.counts.old)",
  trust:"proven", proof:"kani:mass_balanced_firing_conserves_total"}`. A tiny pure
  `validate_config(cfg) -> (ok, findings)` helper evaluates `config_requires`.
- [ ] **Step 4 (GREEN):** run both tests → PASS; run `pytest python/tests` → green.
- [ ] **Step 5 (commit):** `feat(viva-hybrid): RustHybridStep advertises proven
  conservation + config contract`.

### Task 3: Config contract over MCP + `validate_config` (vivarium-workbench)

**Files:**
- Modify: `vivarium_workbench/lib/mcp_process.py` (describe + validate)
- Modify: `vivarium_workbench/lib/mcp_server.py` (register `validate_config` tool)
- Test: `tests/test_mcp_process_contract.py`

**Interfaces:**
- Consumes: Task 2's Step `contract` shape.
- Produces: `tool_describe_process` includes `config_requires`/`config_ensures` +
  per-`ensures` `trust`; `tool_validate_config(ws_root, process, config) -> {ok, findings}`.

- [ ] **Step 1 (RED):** `test_describe_surfaces_config_contract_and_trust` —
  `describe_process` on `RustHybridStep` returns the config contract and the proven
  `ensures` with `trust == "proven"`. FAIL.
- [ ] **Step 2 (RED):** `test_validate_config_fails_loud_on_bad_config` — a config
  violating `config_requires` returns `ok: false` + the finding; a good one `ok: true`.
  FAIL.
- [ ] **Step 3 (GREEN):** extend `tool_describe_process` to read the Step's structured
  contract; add `tool_validate_config` calling the Step's `validate_config`; register
  it in `mcp_server.tool_names()`/dispatch.
- [ ] **Step 4 (GREEN):** run the new tests + `pytest tests/test_mcp_process*.py` →
  green. (Use `inproc_client`/direct `tool_*` calls — server-free.)
- [ ] **Step 5 (commit):** `feat(workbench): surface config contract + trust over MCP;
  add validate_config`.

### Task 4 (optional, minimal): trust badge in the viewer

Fold only if cheap: the composite/process viewer's contract view shows a `trust`
badge (`proven`/`axiom`) next to each `ensures`. Pure display over Task 3's data.
Defer if it expands scope.

## Staging / handoff

Tasks 1→2→3 are sequential (each consumes the prior). Two repos, two worktrees
(`viva-hybrid`, `vivarium-workbench`). After the pilot proves the end-to-end path,
the full program (Layers 0–3 + the bigraph-schema `ensures`/`trust` field +
Creusot for general-moiety proofs) follows as separate plans.

## What's left to the builder

- Exact `RustHybridStep` module path + its current config shape (grep in Task 2).
- The Step's existing `contract`/`describe` hook, if any (reuse; else add `.contract`).
- Whether `config_requires` reads reactions from the IR/SBML config or the resolved
  model — pick the one already on the Step's config; ledger the choice.
- Kani in CI: a `scripts/verify.sh` invocation is enough for the pilot; a full CI job
  is a follow-up (Kani toolchain install is heavy).
