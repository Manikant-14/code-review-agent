"""Fingerprint of the frozen evaluation configuration (models, prompts, gate, benchmark-side limits).

  python scripts/frozen_fingerprint.py                      # print the fingerprint of the working tree
  python scripts/frozen_fingerprint.py --against <rev>      # compare with the same fingerprint at another git revision

The held-out test claims "models, prompts and gate unchanged since the dev pass". This makes the claim checkable: two
revisions with the same fingerprint have the same reviewer, critic and repro prompts, models, temperatures, signal
weights, thresholds, severity categories and review-input limits. The hash is over the VALUES, so comments and new,
unrelated settings (for example the hardened-sandbox flags used only for submitted code) do not change it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fingerprint(root: Path) -> dict:
    sys.path.insert(0, str(root))
    try:
        from src import config, critic, pipeline, repro_gen, review_input, reviewer
    finally:
        sys.path.pop(0)

    def h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    return {
        "gate_config_hash": pipeline.config_hash(pipeline.gate_config()),
        "models": dict(config.MODELS),
        "temperatures": dict(config.TEMPERATURES),
        "prompt_versions": {"reviewer": reviewer.PROMPT_VERSION, "critic": critic.PROMPT_VERSION,
                            "repro": repro_gen.PROMPT_VERSION},
        "prompt_sha256": {"reviewer": h(reviewer.SYSTEM), "critic": h(critic.SYSTEM), "repro": h(repro_gen.SYSTEM),
                          "review_input_head": h(review_input.PROMPT_HEAD)},
        "limits": {"review_max_input_tokens": config.REVIEW_MAX_INPUT_TOKENS,
                   "review_max_func_lines": config.REVIEW_MAX_FUNC_LINES,
                   "review_fallback_radius": config.REVIEW_FALLBACK_RADIUS,
                   "repro_max_attempts": config.REPRO_MAX_ATTEMPTS,
                   "static_rules": list(config.STATIC_RULES),
                   "static_overlap_line_window": config.STATIC_OVERLAP_LINE_WINDOW,
                   "location_match_window": config.LOCATION_MATCH_WINDOW,
                   "sandbox": [config.SANDBOX_TIMEOUT_SECONDS, config.SANDBOX_MEMORY, config.SANDBOX_CPUS,
                               config.SANDBOX_PIDS]},
    }


def _at_revision(rev: str) -> dict:
    r = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", rev], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"git archive {rev} failed: {r.stderr.decode('utf-8', 'replace').strip()[:200]}")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
            tf.extractall(tmp)
        out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--root", tmp], capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"fingerprint at {rev} failed: {out.stderr.strip()[-300:]}")
        return json.loads(out.stdout)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--against", help="git revision to compare with")
    ap.add_argument("--root", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    here = fingerprint(Path(a.root) if a.root else ROOT)
    if not a.against:
        print(json.dumps(here, indent=2, sort_keys=True))
        return 0
    there = _at_revision(a.against)
    diffs = [k for k in here if here[k] != there.get(k)]
    if not diffs:
        print(f"IDENTICAL to {a.against}: gate {here['gate_config_hash']}, prompts {here['prompt_versions']}, models unchanged")
        return 0
    for k in diffs:
        print(f"DIFFERENT {k}:\n  now : {here[k]}\n  then: {there.get(k)}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))