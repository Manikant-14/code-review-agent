# NEXT STEPS (written 2026-12-20 so that a new chat or a new reader can continue without the old conversation)

## How we work
- One step at a time: reasoning, a recommendation, then complete copy-paste PowerShell blocks for the VS Code terminal (Windows, venv at C:\dev\code-review-agent\.venv). Direct and concise.
- Free of cost only. pip.exe is blocked by Application Control: always `python -m pip`. Some compiled packages are blocked too.
- Models, prompts, signal weights, the gate and the review-input limits are FROZEN until the held-out test has run (tag frozen-config-2026-12-20, tests/test_frozen_config.py, scripts/frozen_fingerprint.py). Any change needs a Deviations-log entry in docs/evaluation.md first.
- Code is checked before it is handed over: tests, a real PowerShell parse of every block, and an end-to-end run on a scratch clone where possible. A block that contains markdown with triple backticks must be wrapped in a longer fence in the chat (it broke a paste once).

## Where things stand (2026-12-20)
- Built and live: shared core `review_change` (src/review.py), hardened sandbox, website (https://code-review-agent-14.streamlit.app) with the Atlas queue and a worker, PR bot (GitHub Action), README, STATUS, evaluation section on the frozen configuration. 468 tests pass.
- Not done: laptop independence, CI, the held-out test, ablations, calibrator, hand-label audit, write-up.
- Dev results (frozen configuration): auto-post precision 0.81 (0.60 to 0.92, goal above 0.90), escalation 0.76 (goal below 0.40). The goals were not met; the held-out run is the real test.

## Decisions already made
- Labels shown to users are "high confidence" and "needs your check", not "verified".
- The PR bot is a GitHub Action for same-repository pull requests only. The website's worker must NOT run on GitHub Actions: GitHub's Actions terms exclude serverless-style use and activity unrelated to the repository's own software project. Host the worker elsewhere.
- The live sandbox is a stdlib-only Python 3.11 image with the hardened container flags; benchmark environments are separate.
- Daily budget in Atlas: 50 reviews for the site, the PR bot stops at 30 (one shared counter, same API keys).
- Live usage is never added to the dev or the test set.

## Plan (status: [ ] open, [x] done)

### Phase 0: loose ends
- [ ] 0.1 Check that the PR bot comment updates in place after a second push to PR #1, then close PR #1 without merging (keep it as the public demo).
- [x] 0.2 The gate hash in the dev records equals the frozen hash 63342c968cc7 (checked 2026-12-20).

### Phase 1: independence from the laptop (free only)
- [ ] 1.0 Decide the host: does Manikant have a card that Oracle or Google accept for identity verification?
- [ ] 1.1 Primary: an always-free VM running the worker. Oracle Always Free Ampere A1 (2 OCPU and 12 GB since the June 2026 cut; capacity can be unavailable). Fallback: Google Cloud e2-micro (us-west1, us-central1 or us-east1; 1 GB RAM, so add swap; 1 GB egress per month). Docker, a systemd unit, .env with mode 600, key-only SSH, no inbound ports except SSH, automatic security updates, dedicated API keys with low quotas.
- [ ] 1.2 Runbook docs/OPERATIONS.md and deploy/worker.service in the repo; restart on failure; log rotation.
- [ ] 1.3 Failover test: stop the service, the site shows "offline" within about 2 minutes; start it, it recovers. Retire the laptop as the default host and keep it as a fallback.
- [ ] 1.4 If no card works: a "reduced mode" on the site (review without the sandbox when the worker is offline, clearly labelled, API keys as Streamlit secrets). Decide at 1.0.
- [ ] 1.5 Visibility: show when the worker was last seen; optional free uptime pinger.

### Phase 2: engineering hygiene
- [ ] 2.1 CI: a GitHub workflow that runs pytest on every push and pull request (Linux, no secrets), plus the 12-scenario live sandbox selftest on the runner (it has Docker). This is testing the repository's own software, which the Actions terms allow.
- [ ] 2.2 Test speed: the suite takes about 8 s on Linux but 60 to 120 s on the laptop, although no single test takes more than about 1 s. The cost is process start and imports under Windows security scanning. Measure on the laptop (`--collect-only`, `--durations=15`), try pytest-xdist, consider a Defender exclusion for the repo and .venv; CI is the fast path.
- [ ] 2.3 Coverage: run coverage, list modules under about 80 percent, add tests for the gaps; keep the fake-Docker unit tests and add the real-Docker selftest in CI. Do not change the behaviour of frozen modules.
- [ ] 2.4 Reproducibility: record the exact package versions, Python version and Docker image digests used for the dev and held-out runs.
- [ ] 2.5 Repo polish: screenshots of the site and of the PR comment in the README, About text and topics, a licence decision, bump the Actions versions (Node 24 warning), optional branch protection.

### Phase 3: the science
Facts. Dev set: 51 bugs (thefuck 32, tornado 16, httpie 5, minus 2 excluded) gave 88 labelled findings, of which 21 were auto-posted (17 of 21 correct = 0.81, interval 0.60 to 0.92). BugsInPy has 502 bugs in 17 projects (counted from the repository on 2026-12-20): tqdm 9, black 23 and PySnooper 3 are the planned held-out set (35 bugs).
Power. The key metric depends on the number of AUTO-POSTED findings, not on the number of bugs. The same rate of 0.81 gives an interval of 0.60 to 0.92 with 21 auto-posts, 0.65 to 0.90 with 36, 0.70 to 0.89 with 60 and 0.72 to 0.87 with 100. More data narrows it slowly, so the report must give the estimate and the interval and say whether the 0.90 goal lies inside it. Do not claim the goal is met unless the lower bound supports it.
- [ ] 3.1 Decide the held-out set. Option A (as planned): tqdm, black, PySnooper. Option B (recommended): add luigi 33, sanic 5, cookiecutter 4 and fastapi 16 (pure Python, light dependencies) if their environments build; drop any whose environment fails BEFORE any model run and record why. Heavy or compiled projects (pandas, keras, matplotlib, spacy, ansible, scrapy) are out; youtube-dl (43) is possible but many of its tests touch the network.
- [ ] 3.2 Pre-registration amendment in docs/evaluation.md, dated and committed BEFORE any held-out model run: the exact projects, exclusion rules, metrics and the reporting rule.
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
- The worker runs strangers' code. On the laptop that is a personal machine: move it (Phase 1).
- API keys live in .env, in GitHub secrets and (planned) on the VM. Rotate them if they are ever exposed.