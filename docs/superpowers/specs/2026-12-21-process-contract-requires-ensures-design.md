# Design-by-Contract for process-bigraph: `requires`/`ensures`, compositional discharge, and runtime enforcement

**Status:** draft for review (Eran) — not yet committed to any repo.
**Date:** 2026-12-21
**Author:** Eran Agmon (with Claude)

## Intent / why

Today a `ProcessContract` (bigraph-schema) carries a typed `face`
(`{inputs, outputs}`), optional `narrow` predicates/conditions, and documentation
(math/symbols/assumptions/references). The `admits`/`face_conforms` relation checks
**structural subtyping** of a filler against a hole: "does this process provide the
ports this slot needs, at compatible types?" That is a *type* check.

We want to lift the contract to **design-by-contract in the Rattle sense**: each
Process/Step carries an explicit **precondition (`requires`)** and
**postcondition (`ensures`)**, and a **Composite's** contract is *derived* from its
parts, their wiring, and its bridge — so the question the Wiring audit answers goes
from "do the ports line up?" to **"does every producer *guarantee* what its consumer
*assumes*, and does the whole composite's behavior follow from its parts?"**

This is the same discipline Rattle applies to functions (`requires`/`ensures`,
caller proves callee's `requires` and assumes its `ensures`), adapted to a dataflow
+ temporal substrate: our "calls" are **wires between stores**, and our "loops" are
the **composite's schedule over time**.

## What Rattle gives us to copy (and what we can't)

- **Copy:** the `requires`/`ensures` vocabulary; `result` + `.old`/`.new` to relate
  pre/post state; **caller/callee discharge** (here: producer/consumer along a wire);
  **loop invariants** (here: conserved quantities across the schedule);
  **monotone refinement** (we already have it — `amend(narrow)` only ever tightens);
  **FFI-as-axiom** (our wrapped solvers are exactly FFI).
- **Can't copy:** full static proof. Rattle can discharge everything statically
  because every function has a pure AnTT model. Our leaf processes wrap COPASI,
  FBA, MD, binaries — the checker can never see inside `copasi.update()`. So leaf
  `ensures` are **axioms**, and the *static* guarantee lives in the **composition
  layer** (pure logic over contract objects), while leaf obligations are checked
  **at runtime / empirically**, not proven.

## Goals

1. A Process/Step contract expresses `requires` (pre) and `ensures` (post) as
   checkable predicates, with a pre/post state distinction — PLUS a **construction
   contract** (`config_requires`/`config_ensures`) governing how config initializes
   the process/composite before runtime.
1a. **Pre-runtime config operations**: fill/normalize, validate (+ strict keys),
   derive the face from config without building, and discharge config propagation
   through the investigation→study→composite→child chain — all before any step runs.
1b. **The config contract is usable over MCP** (both tiers): `describe_*` carries
   `config_requires`/`config_ensures` + trust; a `validate_config` MCP tool runs the
   construction audit so an agent gets the same fail-loud guarantee remotely.
2. A **static, solver-free Wiring audit** that discharges
   `producer.ensures ⟹ consumer.requires` on every wire, and reports the
   undischarged obligations (→ composite preconditions or composition errors).
3. A **derived Composite contract**: `requires`/`ensures`/frame/invariants computed
   from parts + wiring + bridge, surfaced in the viewer and MCP.
4. An **opt-in runtime enforcement** mode that checks `requires`/`ensures`/invariants
   on real runs and fails loud on violation.
5. Fully **additive & monotone**: a process with no `requires`/`ensures` behaves
   exactly as today; nothing changes runtime behavior unless enforcement is on.

## Non-goals / anti-goals

- **Not** a static proof of leaf numeric processes (no SMT over COPASI). Leaf
  `ensures` are axioms.
- **Not** a new expression/proof language. Extend the existing `contract_expr`
  (stdlib-`ast`, whitelisted, no `eval`) — do **not** adopt a dependent type theory.
- **Not** mandatory. Enforcement is opt-in; the default path is unchanged.
- **Anti-goal:** a contract layer that silently changes simulation numbers. A
  contract observes; it never mutates state (except to *refuse* a bad run when
  enforcement is on).
- **Anti-goal:** forcing every process to be rewritten. Contracts resolve from the
  `face`/docstring for free; authoring `requires`/`ensures` is opt-in per class.

## Constraints

- bigraph-schema `contract_expr` stays `eval`-free (ast whitelist).
- `amend` stays pure/append-only/monotone; `requires`/`ensures` are added via
  `narrow` only (strengthen, never loosen) so `admits` soundness-under-composition
  is preserved.
- No new hard dependency in bigraph-schema (pint/units already optional).
- The workbench `/api/composite-contract-audit` contract (status/grade/wiring)
  stays backward-compatible; new fields are additive.
- Cross-repo: changes land in `bigraph-schema`, `process-bigraph`,
  `vivarium-workbench`, each in its own worktree; version-bump + pin flow as usual.

---

## Two triples: construction and runtime

A contract governs **two** transitions, not one. Config is the input to the first,
and the first is what makes the second checkable.

- **Construction contract (pre-runtime):**
  `{config_requires} initialize(config) {config_ensures}`
  where `config_ensures` asserts (a) the configured instance is well-formed, (b) the
  **face is determined by config** (`face = f(config)` — genuine dependent typing:
  many processes' `inputs()/outputs()` depend on config), and (c) the produced
  `initial_state` satisfies the runtime `requires` (the process starts legal at t=0).
- **Runtime contract (per step):**
  `{requires} update(state, interval) {ensures}` (below).

Because the face depends on config, **the construction/config contract is UPSTREAM
of the wire-discharge audit** — you cannot know a process's ports (and so cannot
discharge its wiring) until config has resolved the face. That is why config is its
own layer (0.5), sitting between the model (0) and the discharge audit (1).

For a **Composite the config *is* the spec**: `config_schema =
{schema, state, interface, bridge, …}`, and the child process declarations, THEIR
configs, the **wiring**, and the **bridge** all live inside `config` (children as
process nodes in `state`, bridge as `wires`). So the whole composite is built from
config at `__init__` — everything about a composite's structure is checkable before
runtime.

## The model (Layer 0, in bigraph-schema)

### Process/Step as a Hoare triple

For `update(state, interval) -> update`, the triple is `{R} update {E}`:

- **`requires` (R):** predicate over the **input** ports (pre-state), `config`, and
  `interval`. "What must be true at the ports I read for me to run correctly."
- **`ensures` (E):** predicate over the **output** ports relating the **pre-state**
  (what I read) and the **post-state** (the update I return / the resolved outputs).
  "What I guarantee about what I write, given what I read."

A `Step` is the degenerate temporal case (no `interval`); the triple is the same.

### `ProcessContract` additions

```
config_requires: list     # construction-time preconditions over config.* (ranges,
                          #   cross-field, conditional-required, enum, units)
config_ensures:  list     # construction guarantees: face=f(config), init_state ⊨ requires
requires: list            # runtime pre: predicate exprs over inputs.* / config.* / interval
ensures:  list            # runtime post: over outputs.*.{old,new} / inputs.*.old / interval / result
invariants: list          # (composite-level, derived; see Layer 2) store-path exprs
```

`config_schema` already types config; `config_requires`/`config_ensures` add the
predicate layer and the construction→runtime handoff. All added via `amend(narrow)`
(monotone).

These are **documentary-plus-checkable**: like `conditions()` today, each entry is
`{kind, name, expr, tol}` parsed at authoring time. `requires`/`ensures` are added
through `amend(narrow)` so monotonicity holds. `completeness()` grows a bonus for
having an `ensures` on each declared output (today it only rewards a typed face +
any predicate).

### `contract_expr` additions (the only grammar change)

Today: `inputs.x`, comparisons, `+ - * /`, reducers `sum/min/max/abs/all/any`,
bare `tol`. Add:

- **pre/post projections** on a path: `outputs.biomass.new`, `inputs.glucose.old`.
  `.old` = value at `update` entry; `.new` = value after the returned update is
  applied. Bare `inputs.x` in `requires` means `.old` (the only state it can see);
  bare `outputs.x` in `ensures` means `.new`. (No `old()` function — `.old`/`.new`
  as path suffixes, Rattle-style.)
- (optional, later) bounded quantifier over a `map`/`list` port:
  `all(v in outputs.species.new: v >= 0)` — only if we need per-element laws beyond
  the reducers. Defer unless Layer 1 needs it.

`names_in()` already extracts referenced paths; it learns to strip/record the
`.old`/`.new` suffix so the auditor knows which side a predicate constrains.

Example leaf contract (a mass-conserving metabolism Step, axiom at the boundary):

```python
contract = (ProcessContract.from_description(__doc__)
    .requires("all(v in inputs.counts.old: v >= 0)")
    .ensures("sum(outputs.counts.new) == sum(inputs.counts.old) ± tol", tol=1e-9)
    .ensures("all(v in outputs.counts.new: v >= 0)"))
```

---

## Layer 0.5 — the construction / config contract (pre-runtime; upstream of the audit)

Config initializes the process AND the composite, entirely before runtime. This
layer is the set of **operations on config** we can do *before any step runs*, and it
produces the resolved faces that Layer 1 needs.

### Pre-runtime operations on config

1. **Fill / normalize** — `core.fill_config(config_schema, config)` (pure, exists:
   supplied-replaces-default). Apply defaults, canonicalize units, resolve references
   → the complete config everything downstream reasons over.
2. **Validate** — type-check against `config_schema` **+** `config_requires`
   predicates **+** strict-keys (`validate_config_keys`, issue #232). Fail at build,
   not at step 1.
3. **Derive the face from config without building** — a process may declare
   `face = f(config)` (a pure ports-from-config function) so a candidate config's
   `inputs()/outputs()` are known **without instantiating the expensive solver**.
   Enables wire-discharge *before* paying COPASI/ParCa build cost. (Today
   `_face_from_address` must build the class — this is the opt-in static shortcut.)
4. **Construction→runtime handoff** — check `config_ensures ⟹ initial_state ⊨
   requires` (the process starts in a legal pre-state at t=0).
5. **Parameter-space validity** — `config_requires` defines the admissible region;
   check a sweep/Ray fan-out stays in-region (or derive the valid box) before
   launching N runs.

### The Composite construction contract (derived, pre-build)

Because a Composite *is* its config (`{schema, state, interface, bridge}` + child
nodes + wires), the whole spec is auditable before build — a **pre-build audit**
(findings) rather than today's build-time exception:

1. **Validate each child config** against that child's construction contract
   (operations 1–4 above), resolving each child face via `face = f(config)`.
2. **Resolve wiring/bridge references** against the config-derived faces: every port
   named in a wire exists on the child it wires; the bridge maps outer ports to real
   stores; conduits resolve.
3. **Config-propagation discharge (staged config).** Config flows
   investigation → study → composite → children. Check **upstream provision ⟹
   downstream `config_requires`** — the config-level analogue of the wire discharge.
   Turns `feedback_staged_investigation_config_propagation` into a checkable contract.
4. **Schedule well-formedness** — `cycle_policy` (zero-time step cycles, issue #233),
   priority ties, determinism — surfaced as findings.
5. **Derive the Composite construction contract**: `config_requires` = undischarged
   child config requirements pulled back to the composite's own config surface;
   `config_ensures` = the composite's resolved face + "all children start legal".

This mirrors the runtime derivation (Layer 2) exactly, but runs entirely pre-runtime.

### Output / API

`contract_audit.audit_construction(core, config_schema, config)` and
`audit_composite_construction(core, composite_config)` → `AuditReport`. The workbench
surfaces a **Build/Config audit** alongside the Wiring audit.

### Config guarantees over MCP (both tiers)

The construction contract must be **usable through MCP**, so an agent gets the same
pre-runtime guarantees it gets locally — on the local `vwb mcp` server
(`mcp_process`/`mcp_server`) and, via the submit path, on hosted `viva-mcp`/compose-api.

- **Describe.** `describe_process`/`describe_composite` carry `config_requires`,
  `config_ensures`, and the per-`ensures` **trust** level (proven/runtime/validated/
  axiom), next to the config JSON Schema `to_json_schema` already emits. An agent sees
  not just a config's shape but what a valid config must satisfy and what the process
  then guarantees — and how well-founded that guarantee is.
- **Check.** A new **`validate_config`** MCP tool runs `audit_construction` against a
  candidate config and returns `{ok, findings}` — so an agent (or compose-api's submit
  path) validates a config **before** a run is launched, the same fail-loud check as
  local build. Hosted: compose-api validates the submitted document's config against
  the construction contract before accepting the run.
- **Trust propagates over MCP.** Because the derived composite `ensures` inherits the
  minimum trust along its dataflow, an MCP client can read a composite's guarantee
  *and* its trust — the proven-solver payoff is visible remotely, not just in the UI.

---

## Layer 1 — the discharge audit (payoff *a*; pure logic, no runtime)

### The wire obligation

A wiring connects a producer output port `p.out[j]` and consumer input port
`c.in[k]` to the **same store path** `s`. The obligation is:

```
DISCHARGE(wire):  p.ensures|_s   ⟹   c.requires|_s
```

i.e. the producer's postcondition *restricted to store `s`* must entail the
consumer's precondition *restricted to `s`*. Entailment is decided by a small
**pure engine over the frozen `Expr` trees** — not a general SMT:

- **Type level (always):** `core.resolve(c.requires.type_s, p.ensures.type_s)` —
  this is today's `face_conforms`, reused.
- **Predicate level (syntactic + interval reasoning):** normalize both to
  conjunctions of atoms over the shared path; discharge an atom when
  - it is syntactically implied (same atom, or `p: x >= a` ⟹ `c: x >= b` for
    `a >= b`), or
  - it follows by interval arithmetic on literal bounds (a tiny sound fragment:
    comparisons of a path to constants, `sum/min/max` monotonic facts), or
  - a registered **lemma** connects them (e.g. "conserves-total ⟹ bounded").
- **Undischarged atoms are reported, never silently dropped.** The audit is
  *sound but incomplete*: it only claims "discharged" when it can show it; anything
  it can't becomes an obligation for the human or for runtime.

### Three outcomes per undischarged obligation

- store `s` is a **bridge input** → the obligation becomes a **Composite.requires**
  (the environment must supply it). Not an error.
- store `s` is **purely internal** (written by a producer inside the composite) and
  the producer's `ensures` does **not** entail the consumer's `requires` →
  **composition error** (`severity: error`): the parts are wired together but their
  guarantees don't meet their assumptions.
- no producer writes `s` and it isn't a bridge input → **unfed input** (today's
  "dangling port", now with a reason).

### Output / API

`contract_audit.audit_composite(core, composite)` → `AuditReport` with, per wire:
`{producer, consumer, store, type_ok, discharged:[...], undischarged:[{atom, why}],
outcome}`; plus the rolled-up grade. The workbench
`/api/composite-contract-audit` gains a `discharge` block alongside the existing
`wiring` block (additive). The **Wiring tab** renders: ✓ discharged wires,
⚠ composite-preconditions, ✗ composition errors.

---

## Layer 2 — the derived Composite contract (payoff *b*)

Inputs: stores `S`; inner edges `E_i` with `(R_i, E_i)` over their wires; wiring
`W: port ↦ store`; bridge `B: outer-port ↦ store` (incl. `conduits`); schedule.

### Derivation

1. **Build the dataflow DAG** over stores: edge `E_i` →(writes)→ `s` →(reads)→ `E_j`.
   (Steps form a DAG to fixpoint; Processes read/write each tick — handle the cycle
   via the invariant rule below, not acyclic topo-sort.)
2. **Discharge internally** (Layer 1) along every wire; collect undischarged
   obligations.
3. **`Composite.requires`** = pull undischarged obligations on **bridge-input**
   stores back through `W` then `B` to the composite's outer input ports.
   `⋀_i R_i|_{bridge-ins, undischarged}`.
4. **`Composite.ensures`** = push the inner `ensures` that **reach a bridge-output
   store** forward through `W`/`B` to the outer output ports. When several writers
   feed one bridge-output store, the composite's guarantee is the **meet** of their
   `ensures` (the weakest common guarantee), unless the schedule makes one the last
   writer (then its `ensures`).
5. **Frame** = `{ s ∈ S : no E_i writes s } ⊢ s.new ≡ s.old`. The bridge says which
   internal stores are exported; everything else is encapsulated ("data flows only
   through the bridge", `composite.py:155`).
6. **Invariants** = a store-level predicate `I(s)` (e.g. `sum(s) == const`, `s >= 0`)
   is a **Composite invariant** iff **every writer of `s` has an `ensures` that
   preserves `I`** (`∀ writer w: w.ensures ⟹ I(s.new) given I(s.old)`). This is an
   **inductive invariant over the schedule** — the temporal analogue of a Rattle
   loop invariant. Invariants that hold are promoted into `Composite.ensures`;
   invariants asserted but not preserved by some writer are **errors**.

### Result

`composite.describe_contract()` returns the derived triple
`{requires, ensures, frame, invariants, obligations}`. It's **derived, not authored**
(matches the ecosystem's "content is generated, not hand-written" stance). Surfaced:
- viewer **Wiring tab** — the composite's own requires/ensures + the per-wire
  discharge table + invariants with their preserving/violating writers.
- MCP `describe_process`/`describe_composite` — the derived triple as JSON, so an
  agent can read "to run me, provide X; I guarantee Y."

---

## Layer 3 — runtime enforcement (payoff *c*; opt-in, fail-loud)

A thin wrapper on the apply-path (process-bigraph `Composite.update`/`apply`), gated
by `VIVARIUM_WORKBENCH_CONTRACTS=enforce` (and a per-run flag in the workbench):

- **Before** each edge's `update`: snapshot the `.old` of its input ports; check
  `R_i` against the projected pre-state. Violation → raise
  `ContractViolation(edge, 'requires', atom, values)`.
- **After** `apply`: check `E_i` against `.old`/`.new`; check Composite `invariants`
  on touched stores. Violation → raise with the offending atom + the actual values.
- **Off by default** (`=off`); `=observe` collects violations into the run record
  without raising (for triage); `=enforce` fails loud. No mode mutates state.

This turns leaf `ensures` **axioms** into **checked facts on real data** — and ties
to the study spine: a study whose run passes under `=enforce` is *evidence* its
leaf axioms hold; a violation is a finding.

---

## Cross-cutting track — Rust-for-proof solvers + a trust lattice on `ensures`

Speed is NOT the justification (rust-core: PyO3 boundary dominates, exact cap ~1.4×;
viva-hybrid: 2.01× vs numba = marginal — both disproven). The justification is
**proof**: a wrapped solver (COPASI/GLPK/C) is FFI-as-axiom, so its `ensures` are
*assumed*; a solver authored in Rust can carry **statically-proven** `ensures`.
Importing it **converts an axiom into a theorem at the leaf**, and Layer-1 discharge
propagates that up into the composite's guarantee.

**Trust lattice on every `ensures`** (new provenance field):
`proven (Creusot/Kani) > runtime-checked > empirically-validated (study Tests) > axiom`.
A Rust solver's verified `#[ensures]` lifts into `ProcessContract.ensures` with
`trust: proven`. The **composite's derived `ensures` inherits the minimum trust along
its dataflow** — so the viewer/MCP shows how well-founded a guarantee is and which
leaf to harden to raise it.

**What is provable** (explicit solvers; the oracle still stays axiom):
- explicit Runge–Kutta (RK4/Euler): **linear-invariant/mass conservation is a theorem**
  (RK preserves linear first integrals exactly), + no-NaN/overflow + domain positivity;
- Gillespie/SSA: exact integer conservation, counts ≥0, reproducible-given-seed;
- partition/allocation (v2ecoli per-step split): non-negative, exactly conservative;
- FBA/stiff implicit: NOT static → axiom or runtime-checked (`S·v ≈ 0`, residual<tol).

**Interface = quadrant 4** of the rust-core design (a PyO3/maturin Rust process
exposing `inputs()/outputs()/update()`, `local:<Name>`, drop-in). **viva-hybrid's
`RustHybridStep` already is this** — so the **pilot** is: add a Kani/Creusot-proven
conservation `ensures` to the existing RK4 engine, upgrading its statistical fidelity
gate to a proven invariant. **Tooling:** Kani first (bounded, low-friction), Creusot
for full deductive `requires`/`ensures`; Rattle itself impractical (Linux-only,
unmaintained). This is a track that rides on Layers 0–2, not a blocking dependency.

## Approaches considered (and why this one)

- **(A) Full static (Rattle-faithful):** rejected — needs a pure model of every
  process; impossible for wrapped solvers.
- **(B) Runtime-only (Eiffel/`icontract`):** too weak — gives per-run assertions but
  no *compositional* guarantee; misses the main payoff (catch a bad wiring before
  running).
- **(C, chosen) Hybrid:** static pure-logic discharge over contracts (Layer 1-2) +
  axioms at the FFI/solver boundary + opt-in runtime checks (Layer 3). Gets Rattle's
  *compositional soundness* where it's cheap (pure logic over contract objects),
  and honest runtime/empirical checking where static proof is impossible.

## Staging / build order

1. **Layer 0** — model: `config_requires`/`config_ensures`/`requires`/`ensures` on
   `ProcessContract` + `contract_expr` `.old`/`.new`. (bigraph-schema)
2. **Layer 0.5** — construction/config contract: `fill_config` reuse, `config_requires`
   validation, `face = f(config)`, `audit_construction` + composite pre-build audit +
   config-propagation discharge; Build/Config audit in the workbench. (bigraph-schema +
   process-bigraph + workbench)
3. **Layer 1** — wire discharge audit + the entailment engine + lemma registry;
   `audit_composite`; additive `discharge` block in the workbench API + Wiring tab.
   **← first big payoff, pure logic.** (bigraph-schema + workbench)
4. **Layer 2** — runtime composite derivation from bridge/wiring; `describe_contract`;
   viewer + MCP surfacing. (process-bigraph + workbench)
5. **Layer 3** — runtime enforcement mode + run flag + run-record violations.
   (process-bigraph + workbench)

Layer 0.5 can ship right after 0 and in parallel with 1 — the config/build audit is a
standalone payoff (catches bad specs before any run) and provides the resolved faces
Layer 1 consumes.

Each layer is independently testable (TDD) and independently useful.

## Open decisions (my picks; correct any)

- **D1. Entailment strength (Layer 1).** Start with the small sound fragment
  (syntactic + literal-bound interval reasoning + a lemma registry), *not* a general
  SMT. **Pick: small fragment**; revisit only if real contracts need more.
- **D2. Where leaf `ensures` come from.** Authored-as-axiom on the class now;
  Tests-cross-check later. **Pick: axiom now.**
- **D3. Runtime default + violation policy.** `off` by default; `enforce` = raise.
  **Pick: fail-loud, opt-in.**
- **D4. Multiple writers to one bridge-output store.** Meet (weakest common) unless
  schedule fixes a last writer. **Pick: meet, schedule-aware when available.**
- **D5. `.old`/`.new` syntax vs `old()`.** **Pick: `.old`/`.new` suffixes**
  (Rattle-aligned, fits our path grammar).

## What's left to the builder

- The exact normal form for `Expr` atoms and the entailment fragment (D1) — a small
  module `contract_entail.py` with a clear "discharged | undischarged+why" result.
- The lemma registry shape (named, pure `(producer_atom, consumer_atom) -> bool`).
- The DAG/fixpoint handling for Process cycles in Layer 2 (invariant-based, not topo).
- The projection helpers reused from `assembly.collect_face` / `project_ports`.
