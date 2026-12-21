#!/usr/bin/env bash
# Machine-check the conservation contract (Kani). Exits non-zero if any harness
# fails to verify. The process contract's `trust: proven` ensures depends on this.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "Running Kani proofs in crates/viva-hybrid ..."
out=$(cargo kani -p viva-hybrid 2>&1) || { echo "$out" | tail -30; exit 1; }
echo "$out" | grep -E "Checking harness|VERIFICATION:|Complete -" || true
echo "$out" | grep -q "0 failures" && echo "ALL PROOFS VERIFIED" || { echo "PROOF FAILURE"; exit 1; }
