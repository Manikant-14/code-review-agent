"""LangGraph node adapters (Phase 4 glue). Plain functions over ReviewState; the graph only decides their order.

sandbox_node fills, per finding: sandbox_verified (1.0, 0.0 or None), repro_code and sandbox_log. Everything it needs
about the environment comes from a provider, so the node works for the benchmark (a case's image and trees) and later
for a live pull request. A failure of the sandbox, Docker or the writer model leaves the affected findings unavailable
(None) and is recorded in state["errors"]; it never becomes a 0.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src import llm, repro_gen, sandbox
from src.state import ReviewState


@dataclass
class EnvContext:
    tag: str                       # docker image for the project's environment
    tree: Path                     # the code the reviewer saw, as a throwaway directory
    review_text: str               # exactly the input the reviewer got (diff plus enclosing function)
    pythonpath: tuple[str, ...] = ()
    py_minor: str = "3.7"
    hardened: bool = False         # True for submitted (untrusted) code: see config.SANDBOX_HARDEN_ARGS


def sandbox_node(state: ReviewState, provider: Callable[[ReviewState], Optional[EnvContext]],
                 docker: Optional[Callable] = None) -> dict:
    errors = list(state.get("errors", []))
    findings = list(state["findings"])
    try:
        ctx = provider(state)
    except sandbox.SandboxError as e:
        ctx = None
        errors.append(f"sandbox: {e}")
    if ctx is None:
        if not any(e.startswith("sandbox:") for e in errors):
            errors.append("sandbox: no environment for this review")
        return {"findings": findings, "errors": errors}
    out = []
    stopped = False
    for f in findings:
        if stopped:
            out.append(f)
            continue
        try:
            gen = repro_gen.generate_and_verify(f.model_dump(mode="json"), ctx.review_text, ctx.tag, ctx.tree,
                                                ctx.pythonpath, ctx.py_minor, docker,
                                                **({"hardened": True} if ctx.hardened else {}))
        except llm.DailyQuotaExhausted as e:
            errors.append(f"sandbox: writer quota exhausted at {f.id}: {str(e)[:100]}")
            stopped = True
            out.append(f)
            continue
        except sandbox.SandboxError as e:
            errors.append(f"sandbox: {e}")
            stopped = True
            out.append(f)
            continue
        except Exception as e:  # noqa: BLE001  (one bad finding must not sink the review)
            errors.append(f"sandbox: {f.id}: {type(e).__name__}: {str(e)[:150]}")
            out.append(f)
            continue
        out.append(f.model_copy(update={
            "sandbox_verified": gen.verdict.value,
            "repro_code": gen.code or None,
            "sandbox_log": f"{gen.verdict.reason}: {gen.verdict.detail}"[:500],
        }))
    return {"findings": out, "errors": errors}