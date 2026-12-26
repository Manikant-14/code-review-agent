"""Build (or rebuild) the E2B template behind the hosted sandbox: python:3.11 + the pinned test tooling.

The template is what makes "internet off from the first second" possible: nothing has to be installed once a sandbox runs,
because pytest and coverage are already in it. It mirrors the local live image (src/sandbox.py): Python 3.11, coverage 7.2.7,
pytest 7.4.4, one vCPU and 512 MB (SANDBOX_CPUS / SANDBOX_MEMORY), plus empty world-writable /src and /out so the runner
script sees the same paths as in Docker.

  python scripts/e2b_build_template.py          (repo root, venv active, E2B_API_KEY in .env; takes about half a minute)

The template name is src.sandbox_e2b.TEMPLATE (crabench-live-py311, override with E2B_TEMPLATE). Rebuilding replaces it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import sandbox_e2b  # noqa: E402

PINS = ["coverage==7.2.7", "pytest==7.4.4"]       # = sandbox.TOOLING; tests/test_sandbox_e2b.py keeps them in step


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass
    if not sandbox_e2b.available():
        print("E2B_API_KEY is not set (put it in .env)")
        return 1
    from e2b import Template

    tpl = (Template().from_python_image("3.11").pip_install(PINS)
           .run_cmd("mkdir -p /src /out && chmod 777 /src /out", user="root"))
    t0 = time.time()
    info = Template.build(tpl, sandbox_e2b.TEMPLATE, cpu_count=1, memory_mb=512)
    print(f"template {info.name} built in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
