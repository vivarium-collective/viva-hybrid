"""Task 2: RustHybridStep advertises a proven conservation ensures + a config
contract (config_requires/config_ensures) with a pure, fail-loud validate_config.

The conservation property is PROVEN in the Rust crate
(`conserve::proofs::mass_balanced_firing_conserves_total`, via `cargo kani`); here
we assert the Step surfaces it with `trust: proven` and that config validation
enforces the `config_requires` the proof depends on (mass-balanced reactions).
"""
import json

from viva_hybrid.processes.rust_hybrid import RustHybridStep


def _ir(tmp_path, reactions, name="ir.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"params": {}, "species": [], "reactions": reactions}))
    return str(p)


def test_contract_reports_proven_conservation():
    c = RustHybridStep.process_contract()
    proven = [e for e in c["ensures"] if e.get("trust") == "proven"]
    assert proven, "RustHybridStep advertises a proven ensures"
    e = proven[0]
    assert e["proof"] == "kani:mass_balanced_firing_conserves_total"
    assert e["scope"] == "engine_invariant"
    assert "conserv" in e["expr"].lower()


def test_config_requires_present():
    c = RustHybridStep.process_contract()
    names = {r["name"] for r in c["config_requires"]}
    assert {"positive_dt", "positive_horizon", "mass_balanced_reactions"} <= names


def test_validate_config_fails_loud_on_bad_dt():
    ok, findings = RustHybridStep.validate_config(
        {"dt": 0.0, "t_end": 10.0, "n_replicates": 1, "sample_times": [5.0]}
    )
    assert ok is False
    assert any(f["name"] == "positive_dt" for f in findings)


def test_validate_config_mass_balance(tmp_path):
    balanced = _ir(tmp_path, [{"id": "iso", "stoichiometry": {"A": -1, "B": 1}}], "bal.json")
    ok, findings = RustHybridStep.validate_config(
        {"dt": 0.1, "t_end": 10.0, "n_replicates": 1, "sample_times": [5.0], "ir_path": balanced}
    )
    assert ok is True, f"balanced reactions should pass: {findings}"

    unbalanced = _ir(tmp_path, [{"id": "synth", "stoichiometry": {"mRNA": 1}}], "unbal.json")
    ok2, findings2 = RustHybridStep.validate_config(
        {"dt": 0.1, "t_end": 10.0, "n_replicates": 1, "sample_times": [5.0], "ir_path": unbalanced}
    )
    assert ok2 is False
    mb = [f for f in findings2 if f["name"] == "mass_balanced_reactions"]
    assert mb and "synth" in mb[0]["message"], f"must name the unbalanced reaction: {findings2}"
