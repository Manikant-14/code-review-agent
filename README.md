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
Visitor --> Streamlit site (Community Cloud) --> job queue (MongoDB Atlas) <-- worker (author's computer, Docker)
                                                                                 |--> Groq and Gemini APIs
                                                                                 '--> hardened sandbox container

Pull request --> GitHub Action (GitHub's runners, Docker included) --> same review core --> one updating PR comment
```

- One review function, `review_change(old, new)` in `src/review.py`, is shared by the site and the PR bot.
- Code from strangers runs only inside a container with no network, a read-only filesystem, all capabilities dropped, an
  unprivileged user, a size-capped /tmp and memory, CPU and process limits. Their requirements are not installed (Python 3.11,
  standard library only), so findings in code that needs other packages stay at "needs your check".
- The site and the bot share a daily budget in the queue database (the same free API keys), the site shows "reviewer offline"
  when the worker is not running, and a review that fails because of the service is refunded and never shown as "no issues".
- Submitted code is deleted from the queue when its review finishes (and every job expires after 24 hours). It is sent to the
  Groq and Gemini APIs, whose free tiers may log inputs under their own terms; the site says so.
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

## Repository map

- `src/` the pipeline: `reviewer`, `static_analysis`, `repro_gen` and `repro` and `sandbox`, `critic`, `gate`, `pipeline`;
  deployment: `review` (shared core), `jobs`, `worker`, `pr_review`, `gh_comment`. `app.py` is the site.
- `benchmark/` the dataset, labelling, replay and metrics tools. `docs/` problem statement, signals, evaluation protocol, STATUS.
- `.github/workflows/pr-review.yml` the PR bot. `scripts/frozen_fingerprint.py` checks the frozen configuration.

## Frozen configuration

Models, prompts, signal weights, thresholds and review-input limits have not changed since the development pass.
`python scripts/frozen_fingerprint.py --against <revision>` checks that for any revision, a test pins the fingerprint, and the
tag `frozen-config-2026-12-20` marks the configuration the held-out run will use. See the last section of docs/evaluation.md.

## Known limitations

- The worker runs on the author's computer, so the site is live only while it is on; the PR bot has no such limit.
- Free tiers: daily request limits cap how many reviews can run, and answers can vary between runs of the same model.
- A change that removes a check (for example a deleted validation) is usually reported but often stays at "needs your check":
  the generated test tends to assert nothing. A change that makes code crash usually verifies.
- Tiny public benchmark; results on real pull requests are unmeasured.