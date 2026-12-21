//! Conservation kernel for stochastic firing — a *pure, verifiable* model of the
//! integer-stoichiometry update applied when a stochastic reaction fires.
//!
//! The hot simulator path (`hybrid::simulate_impl`) applies the same stoichiometry
//! inline on an `f64` state vector; this module isolates the update as pure integer
//! arithmetic so its conservation law can be **machine-checked by Kani** and lifted
//! into the process contract as a `proven` `ensures`. See
//! `docs/superpowers/specs/2026-12-21-process-contract-requires-ensures-design.md`.

/// Total molecule count — the all-ones conserved moiety `c = [1,1,…]`, so
/// `total(x) = c·x`. Addition only (no symbolic multiply), which keeps the Kani
/// proof tractable (bit-precise 64-bit multiplication blows up CBMC).
pub fn total(x: &[i64]) -> i64 {
    let mut acc = 0i64;
    for &v in x {
        acc += v;
    }
    acc
}

/// Apply one stochastic firing event: add the reaction's integer stoichiometry
/// `stoich` (a list of `(species_index, delta)`) into `counts`. This is the pure
/// integer model of the update `hybrid::simulate_impl` performs inline on `f64`.
pub fn apply_firing(counts: &mut [i64], stoich: &[(usize, i64)]) {
    for &(species, delta) in stoich {
        counts[species] += delta;
    }
}

/// Sum of a reaction's stoichiometric deltas. A reaction is **mass-balanced**
/// (conserves total count) exactly when this is zero.
pub fn stoich_balance(stoich: &[(usize, i64)]) -> i64 {
    let mut acc = 0i64;
    for &(_species, delta) in stoich {
        acc += delta;
    }
    acc
}

// ── Machine-checked conservation (Kani) ─────────────────────────────────────
// Run with `cargo kani` (or `scripts/verify.sh`). These harnesses call the REAL
// `apply_firing`/`total`. Indices are literals and the predicates are
// addition/comparison only — a symbolic 64-bit multiply bit-blasts CBMC (measured
// 59-min hang), so the all-ones moiety (`total` = a sum) is what keeps it tractable.
#[cfg(kani)]
mod proofs {
    use super::*;

    /// THEOREM: a mass-balanced firing (`sum of deltas == 0`) conserves the total
    /// count, BIT-EXACT, for any admissible starting counts and deltas. This is the
    /// `ensures` lifted into the process contract as `trust: proven`.
    #[kani::proof]
    fn mass_balanced_firing_conserves_total() {
        const LIM: i64 = 1_000_000;
        let mut counts: [i64; 4] = kani::any();
        let (d0, d1, d2, d3): (i64, i64, i64, i64) =
            (kani::any(), kani::any(), kani::any(), kani::any());
        for &v in &[counts[0], counts[1], counts[2], counts[3], d0, d1, d2, d3] {
            kani::assume(v >= -LIM && v <= LIM); // representable; no overflow
        }
        let stoich = [(0usize, d0), (1usize, d1), (2usize, d2), (3usize, d3)];
        kani::assume(stoich_balance(&stoich) == 0); // mass-balanced reaction

        let before = total(&counts);
        apply_firing(&mut counts, &stoich);
        assert_eq!(total(&counts), before); // conserved, for ALL admissible inputs
    }

    /// DISCRIMINATION guard: WITHOUT the mass-balance hypothesis, conservation does
    /// NOT hold — so the proof above is meaningful (a prover that proves everything
    /// proves nothing). `should_panic` makes Kani require this assertion to fail.
    #[kani::proof]
    #[kani::should_panic]
    fn unbalanced_firing_is_not_conserved() {
        const LIM: i64 = 1_000_000;
        let mut counts: [i64; 2] = kani::any();
        let (d0, d1): (i64, i64) = (kani::any(), kani::any());
        for &v in &[counts[0], counts[1], d0, d1] {
            kani::assume(v >= -LIM && v <= LIM);
        }
        let stoich = [(0usize, d0), (1usize, d1)];
        let before = total(&counts);
        apply_firing(&mut counts, &stoich);
        assert_eq!(total(&counts), before); // must be violable → panics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_and_conserves_balanced() {
        // A balanced reaction A -> B: species 0 loses one, species 1 gains one.
        let mut counts = [5i64, 2i64];
        let stoich = [(0usize, -1i64), (1usize, 1i64)];

        let before = total(&counts);
        apply_firing(&mut counts, &stoich);

        assert_eq!(counts, [4, 3], "stoichiometry applied per species");
        assert_eq!(total(&counts), before, "mass-balanced firing conserves total");
    }
}
