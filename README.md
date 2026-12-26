# Self-Correcting Code Review Agent with Confidence-Gated Human Escalation

An LLM code reviewer that does not simply post what the model says. For every finding it collects evidence that does not
depend on the reviewing model, turns that into a confidence score, and decides per finding: post it, or escalate it to a human.

- **Live demo:** https://code-review-agent-14.streamlit.app (paste the old and new version of a Python file)
- **PR bot demo:** https://github.com/Manikant-14/code-review-agent/pull/1 (the bot's comment on a real pull request)
- **Status:** deployed. The development-set evaluation is done; the held-out test has not been run yet.

> Honest summary of the results so far: on the development benchmark the confidence gate did **not** meet its goals
> (auto-post precision 0.81 against a goal of 0.90, escalation rate 0.76 against a goal of under 0.40), and a baseline that
> trusts the model's own confidence was not worse. The held-out test, run once with this configuration frozen, is what will
> count. Details below.

## What it does

- Input: the old and the new version of Python code (a diff). Output: findings (file, line, category, severity, message), each
  labelled **auto-post** (shown as "high confidence") or **escalate** ("needs your check").
- It reviews. It does not fix code. Python only.

## How a finding is judged

```
old + new code
   |
   v
reviewer (gpt-oss-120b on Groq)  ->  candidate findings
   |
   +--> static check   does ruff flag a line near the finding?                    -> static_overlap
   +--> sandbox        a second model writes a test, it runs in Docker; does it    -> sandbox_verified
   |                   fail the way the finding predicts?
   +--> critic         a different model tries to refute the finding               -> self_critique_agree
   |
   v
gate: weighted evidence, severity-adjusted threshold, a veto, and a rule that auto-posting
      needs at least one signal that does not come from an LLM
   |
   +--> auto_post   or   escalate
```

Signals and gate rules are specified in [docs/signals.md](docs/signals.md); the evaluation protocol, fixed before any results
were seen, is in [docs/evaluation.md](docs/evaluation.md).

## Results so far (development set)

51 bugs from BugsInPy (thefuck, tornado, httpie), each reviewed on the buggy change and on its fix: 102 runs, 88 labelled findings.

| Metric | Result (95% interval) | Goal |
|---|---|---|
| Precision of auto-posted findings | 0.81 (0.60 to 0.92) | above 0.90 |
| Escalation rate | 0.76 (0.66 to 0.84) | below 0.40 |

- The gate's confidence separates true from false findings only weakly (AUROC 0.56, interval 0.45 to 0.66). At the same escalation
  rate, trusting the model's own confidence gave precision 0.86 against the gate's 0.81.
- Three attempts to improve the signals (variants d, e and g) were rejected under adoption rules written before they were run.
  Tuning stopped and the configuration was frozen.
- If issues the dataset does not know about are counted as real, precision is 19 of 21 (0.905). This is a secondary number.
- Held-out test (tqdm, black, PySnooper), evaluated once: **not run yet**.
- Threats to validity: the bugs are public and the models may have seen them; patches are tiny (median 7 changed lines); labels rely
  on location plus an LLM judge; Python only; one model family for reviewer and critic.

## How it is deployed (all free)

```
Visitor --> Streamlit site (Community Cloud) --> job queue (MongoDB Atlas) <-- worker thread inside the same app
                                                                                |--> Groq and Gemini APIs
                                                                                '--> hosted sandbox (E2B microVM, internet off)

Pull request --> GitHub Action (GitHub's runners, Docker included) --> same review core --> one updating PR comment
```

- One review function, `review_change(old, new)` in `src/review.py`, is shared by the site and the PR bot.
- Code from strangers never runs on the site's own host. On the deployed site it runs in a hosted E2B microVM that is created with
  the internet off (no secrets inside; pytest and coverage are preinstalled in the template). The local setup uses a hardened
  Docker container instead: no network, a read-only filesystem, all capabilities dropped, an unprivileged user, a size-capped
  /tmp and memory, CPU and process limits. Either way their requirements are not installed (Python 3.11, standard library
  only), so findings in code that needs other packages stay at "needs your check". Both backends give the same verdict on 11
  of the 12 sandbox self-test scenarios; the twelfth (a repro that opens a network connection) legitimately differs and is
  pinned in scripts/e2b_parity.py.
- The site and the bot share a daily budget in the queue database (the same free API keys). The site shows "reviewer offline"
  when no worker is running, and a review that fails because of the service is refunded and never shown as "no issues".
  If the hosted sandbox is unavailable (credit used up, outage), reviews still run, findings stay at "needs your check" and
  the page says that some checks could not run.
- Submitted code is deleted from the queue when its review finishes (and every job expires after 24 hours). It is sent to the
  Groq and Gemini APIs, whose free tiers may log inputs under their own terms, and, on the deployed site, to E2B for the
  sandbox run; the site says so.
- The PR bot runs only for pull requests from the same repository (never forks), with a token that can read code and write
  comments, and updates a single comment per pull request.

## Run it yourself

Create a `.env` with `GROQ_API_KEY` and `GEMINI_API_KEY` (and `MONGODB_URI` for the queue, the site and the bot's budget).

```
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest -q

python -m src.review --old old.py --new new.py --sandbox --show-repro      # review one change (needs Docker for --sandbox)
python -m src.worker                                                         # process queued reviews (Docker, MONGODB_URI)
python -m streamlit run app.py                                               # the site
python -m src.pr_review --repo . --base <sha> --head <sha> --sandbox --out report.md   # what the PR bot does
```

The deployed setup needs no extra machine: set the secrets `MONGODB_URI`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `E2B_API_KEY`,
`SANDBOX_BACKEND = "e2b"` and `EMBEDDED_WORKER = "1"` on Streamlit Community Cloud. `EMBEDDED_WORKER=1` makes the app run the worker
loop in a thread of its own process, and `SANDBOX_BACKEND=e2b` sends the generated tests to E2B instead of local Docker. Both are
opt-in: unset, you get the standalone worker and Docker shown above. `python scripts/e2b_build_template.py` builds the E2B template
and `python scripts/e2b_parity.py` compares the two sandbox backends scenario by scenario.

## Repository map

- `src/` the pipeline: `reviewer`, `static_analysis`, `repro_gen` and `repro` and `sandbox`, `critic`, `gate`, `pipeline`;
  deployment: `review` (shared core), `jobs`, `worker`, `sandbox_e2b` (hosted sandbox), `pr_review`, `gh_comment`. `app.py` is the site.
- `benchmark/` the dataset, labelling, replay and metrics tools. `docs/` problem statement, signals, evaluation protocol, STATUS.
- `.github/workflows/pr-review.yml` the PR bot. `scripts/frozen_fingerprint.py` checks the frozen configuration.

## Frozen configuration

Models, prompts, signal weights, thresholds and review-input limits have not changed since the development pass.
`python scripts/frozen_fingerprint.py --against <revision>` checks that for any revision, a test pins the fingerprint, and the
tag `frozen-config-2026-12-20` marks the configuration the held-out run will use. See the last section of docs/evaluation.md.

## Known limitations

- The deployed site runs its worker inside the Streamlit app, so a review can start only while the app is awake; Community Cloud
  puts idle apps to sleep and the next visit wakes it. One review runs at a time.
- The hosted sandbox runs on a one-time free credit that expires on 2028-01-01 (no card is attached, so it cannot be overspent).
  After that, or during an outage, findings stay at "needs your check" until another sandbox is configured.
- E2B's "internet off" accepts the TCP handshake and then drops the traffic (DNS fails, no data flows), unlike Docker, which
  refuses the connection. The in-VM user has passwordless sudo (the provider's setup); the isolation boundary is the microVM,
  the missing network and the absence of secrets inside it.
- Free tiers: daily request limits cap how many reviews can run, and answers can vary between runs of the same model.
- A change that removes a check (for example a deleted validation) is usually reported but often stays at "needs your check":
  the generated test tends to assert nothing. A change that makes code crash usually verifies.
- Tiny public benchmark; results on real pull requests are unmeasured.