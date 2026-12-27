# NEXT STEPS (written 2026-12-20 so that a new chat or a new reader can continue without the old conversation)

## How we work
- One step at a time: reasoning, a recommendation, then complete copy-paste PowerShell blocks for the VS Code terminal (Windows, venv at C:\dev\code-review-agent\.venv). Direct and concise.
- Free of cost only. pip.exe is blocked by Application Control: always `python -m pip`. Some compiled packages are blocked too.
- Models, prompts, signal weights, the gate and the review-input limits are FROZEN until the held-out test has run (tag frozen-config-2026-12-20, tests/test_frozen_config.py, scripts/frozen_fingerprint.py). Any change needs a Deviations-log entry in docs/evaluation.md first.
- Code is checked before it is handed over: tests, a real PowerShell parse of every block, and an end-to-end run on a scratch clone where possible. A block that contains markdown with triple backticks must be wrapped in a longer fence in the chat (it broke a paste once).

## Where things stand (2026-12-25; Phase 1 done)
- Built and live: shared core `review_change` (src/review.py), hardened sandbox, website (https://code-review-agent-14.streamlit.app) with the Atlas queue, PR bot (GitHub Action), README, STATUS, evaluation section on the frozen configuration. Since 2026-12-25 the site needs no laptop: its worker is a thread inside the Streamlit app and submitted code runs in a hosted E2B microVM (read the CURRENT STATE 2026-12-25 section of docs/STATUS.md). 490 tests pass.
- Not done: failover test, CI, the held-out test, ablations, calibrator, hand-label audit, write-up.
- Dev results (frozen configuration): auto-post precision 0.81 (0.60 to 0.92, goal above 0.90), escalation 0.76 (goal below 0.40). The goals were not met; the held-out run is the real test.

## Decisions already made
- Labels shown to users are "high confidence" and "needs your check", not "verified".
- The PR bot is a GitHub Action for same-repository pull requests only. The website's worker must NOT run on GitHub Actions: GitHub's Actions terms exclude serverless-style use and activity unrelated to the repository's own software project. Host the worker elsewhere.
- The live sandbox is a stdlib-only Python 3.11 image with the hardened container flags; benchmark environments are separate.
- The deployed site runs its worker as a thread in the Streamlit app (EMBEDDED_WORKER=1) and runs submitted code in a hosted E2B microVM with the internet off (SANDBOX_BACKEND=e2b). Both are opt-in; local Docker and the standalone worker stay the default. Reason: no card works for an always-free VM and Azure for Students rejected the Sharda domain. The held-out run and the benchmark use local Docker, not E2B.
- Daily budget in Atlas: 50 reviews for the site, the PR bot stops at 30 (one shared counter, same API keys).
- Live usage is never added to the dev or the test set.

## Plan (status: [ ] open, [x] done)

### Phase 0: loose ends
- [x] 0.1 The PR bot comment updates in place after a second push (checked 2026-12-21: PR #1 has 3 commits and one comment, marked edited; the footer was refreshed with the interval). PR #1 is closed without merging and stays as the public demo.
- [x] 0.2 The gate hash in the dev records equals the frozen hash 63342c968cc7 (checked 2026-12-20).

### Phase 1: independence from the laptop (free only) - DONE 2026-12-25 except 1.3 and 1.4 to 1.6
- [x] 1.0 Host decision: no card works for international verification, so Oracle and Google were out; Azure for Students rejected the Sharda domain. Chosen: a hosted sandbox with no card (E2B Hobby, $100 one-time credit, expires 2028-01-01) plus a worker thread inside the Streamlit app, instead of a VM.
- [x] 1.1 E2B backend: src/sandbox_e2b.py, a 3-line hook in sandbox.run_sandbox, template `crabench-live-py311` (scripts/e2b_build_template.py), parity with Docker on 11 of 12 scenarios plus one documented difference (scripts/e2b_parity.py), unit tests.
- [x] 1.2 Embedded worker and deployment: `worker.start_background`, secrets on Streamlit Cloud, notice that names E2B. Verified: the heartbeat record shows only the cloud worker, no laptop worker.
- [ ] 1.3 Failover test: (a) E2B unavailable (set a wrong E2B_API_KEY in the Streamlit secrets, or lock it by another means): the site must still review, findings stay at "needs your check" and the page shows the "some checks could not run" notice; restore the key and it recovers. (b) Wake the app from sleep with a review as the first request. (c) Delete the EMBEDDED_WORKER secret: the site shows offline.
  - 1.3a passed 2026-12-26 (by hand, public site): wrong E2B key gave NEEDS YOUR CHECK plus the 'some checks could not run (sandbox)' notice; key restored, HIGH CONFIDENCE with the executed test. 1.3b and 1.3c are open.
- [ ] 1.4 Credit watch: look at the E2B Billing page monthly; the credit expires 2028-01-01 and then the sandbox signal is gone. Options then: another no-card hosted sandbox (Vercel Sandbox on Hobby was seen in a comparison but not verified), or run in reduced mode (the automatic fallback already exists).
- [ ] 1.5 Visibility: show when the worker was last seen on the page; optional free uptime pinger (not needed for correctness).
- [ ] 1.6 Held-out run vs site: they share the free API keys. Before the run, delete the EMBEDDED_WORKER secret (or lower DAILY_REVIEW_LIMIT) so the quota days belong to the run; restore afterwards.

### Phase 2: engineering hygiene
- [x] 2.1 CI (done 2026-12-27, .github/workflows/ci.yml): a GitHub workflow that runs pytest on every push and pull request (Linux, no secrets), plus the 12-scenario live sandbox selftest on the runner (it has Docker). This is testing the repository's own software, which the Actions terms allow.
- [ ] 2.2 Test speed: the suite takes about 8 s on Linux but 60 to 120 s on the laptop, although no single test takes more than about 1 s. The cost is process start and imports under Windows security scanning. Measure on the laptop (`--collect-only`, `--durations=15`), try pytest-xdist, consider a Defender exclusion for the repo and .venv; CI is the fast path.
- [ ] 2.3 Coverage: run coverage, list modules under about 80 percent, add tests for the gaps; keep the fake-Docker unit tests and add the real-Docker selftest in CI. Do not change the behaviour of frozen modules.
- [ ] 2.4 Reproducibility: record the exact package versions, Python version and Docker image digests used for the dev and held-out runs.
- [ ] 2.5 Repo polish: screenshots of the site and of the PR comment in the README, About text and topics, a licence decision, bump the Actions versions (Node 24 warning), optional branch protection.

### Phase 3: the science
Facts. Dev set: 51 bugs (thefuck 32, tornado 16, httpie 5, minus 2 excluded) gave 88 labelled findings, of which 21 were auto-posted (17 of 21 correct = 0.81, interval 0.60 to 0.92). BugsInPy has 502 bugs in 17 projects (counted from the repository on 2026-12-20): tqdm 9, black 23 and PySnooper 3 are the planned held-out set (35 bugs).
Power. The key metric depends on the number of AUTO-POSTED findings, not on the number of bugs. The same rate of 0.81 gives an interval of 0.60 to 0.92 with 21 auto-posts, 0.65 to 0.90 with 36, 0.70 to 0.89 with 60 and 0.72 to 0.87 with 100. More data narrows it slowly, so the report must give the estimate and the interval and say whether the 0.90 goal lies inside it. Do not claim the goal is met unless the lower bound supports it.
- [x] 3.1 (B chosen 2026-12-27) Decide the held-out set. Option A (as planned): tqdm, black, PySnooper. Option B (recommended): add luigi 33, sanic 5, cookiecutter 4 and fastapi 16 (pure Python, light dependencies) if their environments build; drop any whose environment fails BEFORE any model run and record why. Heavy or compiled projects (pandas, keras, matplotlib, spacy, ansible, scrapy) are out; youtube-dl (43) is possible but many of its tests touch the network.
- [x] 3.2 (done 2026-12-27) Pre-registration amendment in docs/evaluation.md, dated and committed BEFORE any held-out model run: the exact projects, exclusion rules, metrics and the reporting rule.
- [ ] 3.3 Build the held-out cases (benchmark/build_cases.py), environment images, prelabels and judge labels. Manikant hand-labels the 30-finding audit and the 18 pilot findings that are still open from the dev phase (they gate the judge-agreement report).
- [ ] 3.4 Run the frozen pipeline ONCE on the held-out set (live, free-tier quotas, about 2 to 3 days of requests; pause or lower the site budget meanwhile because the API keys are shared). No reruns after seeing results except for infrastructure failures, which are logged.
- [ ] 3.5 Metrics with intervals, the baselines in docs/evaluation.md, error analysis of auto-posted false positives, cost and latency.
- [ ] 3.6 Ablations: write benchmark/ablate.py (drop each signal; offline replay on dev and held-out, no quota). The calibrator with grouped cross-validation if the protocol still asks for it.
- [ ] 3.7 Write-up: results whatever they are, limitations (public bugs, tiny patches, one model family, labels from location plus an LLM judge), the gating-function description required by docs/problem_statement.md, a paper draft.

### Phase 4: optional
- [ ] A metrics page on the site (results table, calibration plot), a reusable GitHub Action for other repositories, more languages, auto-fix suggestions (out of scope today, future work), a second reviewer model family.

## Risks to watch
- Free models can be retired or renamed. Watch the site and worker log for "models unavailable"; change the configuration only through the deviations process.
- Free-tier quotas cap site use and the held-out run needs its own quota days.
- Strangers' code now runs only inside E2B microVMs (offline, no secrets inside); the Streamlit container only parses it with ruff. E2B's offline mode drops traffic instead of refusing connections, and the in-VM user has passwordless sudo; both are documented in STATUS and evaluation.md.
- API keys live in .env, in GitHub secrets and in the Streamlit Cloud secrets (GROQ, GEMINI, E2B, MongoDB). Rotate them if they are ever exposed.