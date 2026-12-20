"""Guards the frozen evaluation configuration (docs/evaluation.md, "Deployment and the frozen configuration").

If this fails, a model, a prompt, the gate or a review-input limit changed. Before the held-out run that needs an entry in
the Deviations log of docs/evaluation.md first; then update EXPECTED below in the same commit.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("frozen_fingerprint", ROOT / "scripts" / "frozen_fingerprint.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

EXPECTED = {
    "gate_config_hash": "63342c968cc7",
    "limits": {
        "location_match_window": 3,
        "repro_max_attempts": 2,
        "review_fallback_radius": 20,
        "review_max_func_lines": 80,
        "review_max_input_tokens": 4000,
        "sandbox": [
            30,
            "512m",
            "1",
            256
        ],
        "static_overlap_line_window": 3,
        "static_rules": [
            "F",
            "E9"
        ]
    },
    "models": {
        "critic": "gemini:gemini-3.5-flash-lite",
        "judge": "gemini:gemma-4-31b-it",
        "repro": "gemini:gemini-3.1-flash-lite",
        "reviewer": "groq:openai/gpt-oss-120b"
    },
    "prompt_sha256": {
        "critic": "89644ca82bbdc589",
        "repro": "d35b391cb32e5ddf",
        "review_input_head": "9bee2f80d0c1f067",
        "reviewer": "8e319e9ae156166a"
    },
    "prompt_versions": {
        "critic": "critic-v1",
        "repro": "repro-v2",
        "reviewer": "v1"
    },
    "temperatures": {
        "critic": 0.0,
        "judge": 0.0,
        "repro": 0.0,
        "reviewer": 0.2
    }
}


def test_frozen_configuration_is_unchanged():
    assert json.loads(json.dumps(_mod.fingerprint(ROOT))) == EXPECTED