"""Public site (deployment step 3c): paste the old and new version of a Python file, get a review.

The site talks to the job queue (src/jobs.py, MongoDB Atlas). Reviews are done by a worker: the standalone one
(python -m src.worker, any machine with Docker) or, when EMBEDDED_WORKER=1, a thread inside this app (the deployed setup,
with the hosted E2B sandbox, so no other machine is needed).
Run locally:   streamlit run app.py       (needs MONGODB_URI in .env)
Deploy:        Streamlit Community Cloud, main file app.py, secrets MONGODB_URI, GROQ_API_KEY, GEMINI_API_KEY, E2B_API_KEY,
               SANDBOX_BACKEND = "e2b", EMBEDDED_WORKER = "1".
"""
import os
import time

import streamlit as st

from src import jobs, review, worker

REPO_URL = "https://github.com/Manikant-14/code-review-agent"
POLL_SECONDS = 3
COOLDOWN_SECONDS = 20

EXAMPLES = {
    "Removed empty-list guard (a crash)": (
        '''def average(values):
    if not values:
        return 0.0
    return sum(values) / len(values)
''',
        '''def average(values):
    return sum(values) / len(values)
'''),
    "Removed balance check (a missing check)": (
        '''class InsufficientFunds(Exception):
    pass


def transfer(accounts, src, dst, amount):
    if accounts[src] < amount:
        raise InsufficientFunds(src)
    accounts[src] -= amount
    accounts[dst] += amount
    return accounts
''',
        '''class InsufficientFunds(Exception):
    pass


def transfer(accounts, src, dst, amount):
    accounts[src] -= amount
    accounts[dst] += amount
    return accounts
'''),
}

st.set_page_config(page_title="Self-correcting code review", page_icon=":mag:", layout="wide")


SECRET_KEYS = ("MONGODB_URI", "GROQ_API_KEY", "GEMINI_API_KEY", "E2B_API_KEY", "SANDBOX_BACKEND", "EMBEDDED_WORKER")


@st.cache_resource
def _store():
    for key in SECRET_KEYS:                        # on Streamlit Cloud these are secrets, locally they come from .env
        if not os.environ.get(key):
            try:
                os.environ[key] = str(st.secrets[key])
            except Exception:  # noqa: BLE001  (no secrets file or no such secret)
                pass
    return jobs.get_store()


def _notice() -> str:
    if review.live_backend() == "e2b":
        return ("Free demo. Your code is sent to the Groq and Google Gemini APIs (free tiers, which may log or use inputs under "
                "their own terms) and to E2B, a hosted sandbox service, where the generated tests run in an isolated virtual "
                "machine with no internet access. The code is deleted from the queue as soon as the review finishes. "
                "Please do not paste secrets or confidential code.")
    return ("Free demo. Your code is sent to the Groq and Google Gemini APIs (free tiers, which may log or use inputs under "
            "their own terms) and the generated tests run in a locked-down container on the author's computer. The code is "
            "deleted from the queue as soon as the review finishes. Please do not paste secrets or confidential code.")


def _load_example():
    old, new = EXAMPLES[st.session_state.get("example_choice", next(iter(EXAMPLES)))]
    st.session_state["old_code"] = old
    st.session_state["new_code"] = new


NO_TEST = {
    "wrong_failure_type": "A test was generated, but it failed in a different way than predicted, so it does not confirm the finding.",
    "line_not_covered": "A test was generated, but it never reached the flagged line.",
    "no_assertion": "A test was generated, but it asserted nothing.",
    "collect_error": "A test was generated, but it could not be loaded (for example it needs a package that is not available).",
    "failure_outside_project": "A test was generated, but it failed inside other code, not in your change.",
    "mock_artifact": "A test was generated, but its failure came from a mock, not from your code.",
    "timeout": "A test was generated, but it ran too long and was stopped.",
    "invalid_code": "The test writer could not produce a usable test for this finding.",
    "no_repro": "The test writer could not produce a usable test for this finding.",
    "generation_failed": "The test writer could not produce a usable test for this finding.",
}


def _signal_lines(sig: dict, reason=None) -> list[str]:
    out = []
    if sig.get("sandbox") == 1.0:
        out.append("A test generated for this finding was executed in a sandbox and failed as predicted.")
    elif sig.get("sandbox") == 0.0:
        out.append("A test generated for this finding was executed and ran clean, which counts against it.")
    else:
        out.append(NO_TEST.get(reason or "", "No executed test (it could not be built or run)."))
    if sig.get("static") == 1.0:
        out.append("A static check (ruff) flagged the same line.")
    if sig.get("critic") is not None:
        out.append("A second model " + ("agrees." if sig["critic"] >= 0.5 else "does not agree."))
    return out


def _render_result(res: dict) -> None:
    if res.get("skipped"):
        st.info(res["skipped"])
    if res.get("problem_stages"):
        st.warning("Some checks could not run (" + ", ".join(res["problem_stages"]) +
                   "), so findings are less certain than usual.")
    findings = sorted(res.get("findings", []), key=lambda f: f.get("decision") != "auto_post")
    if not findings:
        st.success("The reviewer found nothing to flag in this change. That is not a guarantee that the code is correct.")
    for f in findings:
        with st.container(border=True):
            badge = ":green[HIGH CONFIDENCE]" if f.get("decision") == "auto_post" else ":orange[NEEDS YOUR CHECK]"
            st.markdown(f"**{badge}** &nbsp; `{f['file']}` line {f['line']} &nbsp; ({f['category']}, {f['severity']} severity)")
            st.write(f["message"])
            for line in _signal_lines(f.get("signals", {}), f.get("sandbox_reason")):
                st.caption(line)
            if f.get("repro_code"):
                with st.expander("The test that reproduced it"):
                    st.code(f["repro_code"], language="python")


def _job_view(store, job_id: str, was_active: bool) -> None:
    j = store.get(job_id)
    if j is None:
        st.warning("This review is no longer available (results are kept for 24 hours).")
        return
    status = j["status"]
    if status == jobs.QUEUED:
        st.info(f"Waiting in line (position {max(store.position(job_id), 1)}). A review usually takes one to three minutes.")
    elif status == jobs.RUNNING:
        st.info("Reviewing your change now. This usually takes one to three minutes.")
    elif status == jobs.FAILED:
        st.error(j.get("error") or "The review failed. Please try again.")
    elif j.get("result") is not None:
        _render_result(j["result"])
    if was_active and status in (jobs.DONE, jobs.FAILED):
        st.rerun()                 # stop the polling fragment


def _how_to_read() -> None:
    with st.expander("How to read the results (and what this is not)"):
        st.markdown(
            "- **High confidence**: a check that does not depend on the reviewer model confirmed the finding, usually a test "
            "that was generated for it and failed in a sandbox exactly as predicted.\n"
            "- **Needs your check**: the system could not confirm the finding. Most findings land here (about three in four "
            "on the project's development benchmark). Many are real; treat them as leads, not verdicts.\n"
            "- On that development benchmark, about 81 in 100 high-confidence findings were real bugs (95% interval 60 to 92, from 88 findings). The target was 90, "
            "so this is a work in progress, and the held-out evaluation has not been run yet.\n"
            "- No findings does not mean the code is correct.\n"
            "- Python only. Only the standard library is available in the sandbox, so code that needs other packages "
            "mostly stays at \"needs your check\".\n"
            f"- Source code, benchmark and evaluation notes: {REPO_URL}")


def main() -> None:
    st.title("Self-correcting code review")
    st.write("Paste the old and the new version of a Python file. An AI reviewer looks for bugs in the change, then each "
             "finding is checked by independent signals: a static linter, a second model, and a test that is actually run "
             "in a sandbox. Findings that survive are marked high confidence; the rest are handed to you to check.")
    st.info(_notice())

    try:
        store = _store()
    except Exception:  # noqa: BLE001
        st.error("The review service is not configured right now. Please try again later.")
        return
    embedded = os.environ.get("EMBEDDED_WORKER", "").strip() == "1"
    if embedded:
        worker.start_background(store)             # idempotent: the deployed site is its own worker, no other machine needed
    try:
        online = jobs.worker_online(store)
        used, limit = jobs.quota_status(store)
    except Exception:  # noqa: BLE001
        st.error("The review service is temporarily unreachable. Please try again in a minute.")
        return
    if not online:
        if embedded:
            st.warning("The reviewer could not start right now. Please try again in a minute.")
        else:
            st.warning("The reviewer is offline right now (it runs on the author's own computer). Please try again later.")
    st.caption(f"Reviews used today: {used} of {limit} (resets at 00:00 UTC).")

    left, right = st.columns(2)
    left.text_area("Old version (leave empty if this is a new file)", key="old_code", height=340,
                   max_chars=review.MAX_FILE_CHARS)
    right.text_area("New version", key="new_code", height=340, max_chars=review.MAX_FILE_CHARS)
    c1, c2, c3 = st.columns([1, 2, 1])
    c1.button("Review this change", key="submit", type="primary", disabled=not online)
    c2.selectbox("Example", list(EXAMPLES), key="example_choice", label_visibility="collapsed")
    c3.button("Load example", key="example", on_click=_load_example)
    st.caption("The first example is a crash that the sandbox can usually confirm. The second removes a check, which shows "
               "what \"needs your check\" looks like: the generated test often cannot pin down a missing check.")

    if st.session_state.get("submit"):
        wait = COOLDOWN_SECONDS - (time.time() - st.session_state.get("last_submit", 0))
        if wait > 0:
            st.warning(f"Please wait {int(wait) + 1} seconds before submitting again.")
        else:
            sub = jobs.submit(store, st.session_state.get("old_code") or None, st.session_state.get("new_code") or "",
                              filename=review.DEFAULT_PATH)
            if sub.ok:
                st.session_state["last_submit"] = time.time()     # only an accepted review starts the cooldown
                st.session_state["job_id"] = sub.job_id
            else:
                st.session_state.pop("job_id", None)
                st.error(sub.reason[:1].upper() + sub.reason[1:] + ".")

    job_id = st.session_state.get("job_id")
    if job_id:
        st.divider()
        try:
            j = store.get(job_id)
        except Exception:  # noqa: BLE001
            st.error("The review service is temporarily unreachable. Please refresh in a minute.")
            return
        active = bool(j) and j["status"] in (jobs.QUEUED, jobs.RUNNING)
        st.fragment(run_every=POLL_SECONDS if active else None)(_job_view)(store, job_id, active)
    _how_to_read()


main()