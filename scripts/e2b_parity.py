"""Parity check for the hosted sandbox: the repro scenarios through E2B and through the hardened Docker sandbox.

Every scenario has a known verdict (src/repro.py SCENARIOS). The backend is only trustworthy if E2B reaches the same
verdict as Docker on each one. Rows that differ are listed; nothing is hidden or averaged.

  python scripts/e2b_parity.py            (repo root, venv active, E2B_API_KEY in .env, Docker Desktop running)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import repro, sandbox  # noqa: E402


# E2B's "internet off" accepts the TCP handshake and then drops the traffic; Docker's --network none refuses the connect.
# The one scenario that probes the network therefore legitimately differs. The E2B verdict is PINNED: any other value fails.
DOCUMENTED = {"network is off": (None, "no_assertion")}


def fmt(got) -> str:
    return f"{got[0]} {got[1]}"


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass
    tree = repro.selftest_tree(sandbox.SANDBOX_DIR / "selftest")
    try:
        e2b_rows = repro.run_scenarios("e2b:live", tree, hardened=True)
    except sandbox.SandboxError as e:
        print(f"E2B SETUP ERROR: {e}")
        return 1
    docker_rows = None
    try:
        tag, _ = sandbox.ensure_image(sandbox.live_spec())
        docker_rows = repro.run_scenarios(tag, tree, hardened=True)
    except sandbox.SandboxError as e:
        print(f"Docker not available, comparing E2B with the expected verdicts only: {e}")
    print(f"{'scenario':52s} {'expected':26s} {'docker':26s} {'e2b':26s} {'e2b sec':>7s}")
    diffs = bad = documented = 0
    for i, e in enumerate(e2b_rows):
        d = docker_rows[i] if docker_rows else None
        same = d is None or d["got"] == e["got"]
        known = DOCUMENTED.get(e["name"])
        if known is not None and e["got"] == known:
            print(f"{e['name']:52s} {fmt(e['want']):26s} {fmt(d['got']) if d else '-':26s} {fmt(e['got']):26s} {e['seconds']:7.1f}"
                  "  (documented difference)")
            documented += 1
            continue
        flag = "" if (e["ok"] and same) else ("  <-- E2B != expected" if not e["ok"] else "") + ("" if same else "  <-- E2B != Docker")
        print(f"{e['name']:52s} {fmt(e['want']):26s} {fmt(d['got']) if d else '-':26s} {fmt(e['got']):26s} {e['seconds']:7.1f}{flag}")
        if not e["ok"] and e["detail"]:
            print(f"    e2b detail: {e['detail']}")
        diffs += not same
        bad += not e["ok"]
    print(f"\nE2B matches expected on {len(e2b_rows) - bad - documented} of {len(e2b_rows)}"
          + (f"; E2B matches Docker on {len(e2b_rows) - diffs - documented} of {len(e2b_rows)}" if docker_rows else "")
          + f"; documented differences: {documented}")
    return 1 if (bad or diffs) else 0


if __name__ == "__main__":
    sys.exit(main())