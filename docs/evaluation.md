# Evaluation Protocol

Fixed before any results are seen. Changing a definition later must be logged as a deviation.

## Unit of evaluation
- A **run** = the reviewer applied to one review input: the `positive.diff` or the `negative.diff`
  of a case (plus full changed files via `git show`). One case therefore yields two runs.
- A run produces zero or more **findings**. Each finding passes through the signals and the gate
  and ends as `auto_post` or `escalate`.

## When a finding is correct (labeling)
A finding on a **positive** run is a true positive only if BOTH hold:
1. **Location:** same file as a `bug_locations` entry, and its line is within
   [start - W, end + W] of that entry. W = 3 (`LOCATION_MATCH_WINDOW`). A finding matching ANY
   location of the bug counts. Anchor-only locations (missing code) use start = end = anchor.
2. **Description:** a judge model answers yes to "does this finding describe the defect fixed by
   this patch?", given the finding text and the buggy->fixed patch only.

Everything else is a false positive. Findings on a **negative** run are false positives by default.

Judge rules:
- Different model from both the reviewer and the critic.
- Sees the finding text and the ground-truth patch. Never sees confidence, signals, or the gate decision.
- Validation: hand-label a random sample of 30 findings (15 judged yes, 15 judged no) and report
  judge agreement. Hand-check sampled negative-run findings for real latent issues.

## Metrics (all computed on the dev or test split separately, never pooled)
- **Auto-post precision** = true positives among auto-posted findings / auto-posted findings.
  Goal: > 90%.
- **Escalation rate** = escalated findings / all findings (positive and negative runs pooled).
  Goal: < 40%. Also reported separately for positive and negative runs.
- **Detection recall** = positive runs with at least one true-positive finding (any decision)
  / positive runs.
- **Auto-post recall** = positive runs with at least one auto-posted true positive / positive runs.
  This is the yield that needs no human.
- **False-positive load** = findings per negative run, split by auto-posted and escalated.
- **Operating curve:** auto-post precision vs escalation rate as the threshold scale is swept.
  Targets are goals, not promises; the curve is the headline result.

Duplicate findings on the same location within one run each count as findings for precision and
escalation, and count once toward run-level recall.

## Uncertainty
- Proportions over findings: Wilson 95% interval.
- Run-level and curve metrics: bootstrap over **cases** (cluster bootstrap), because findings from
  the same case are correlated. Positive and negative runs of one bug stay together.
- LLM nondeterminism: fixed temperature; repeat each run up to 3 times where budget allows and
  report the spread.

## Splits and leakage rules
- **Dev:** BugsInPy thefuck, tornado, httpie (Python 3.7). Used to build, tune, and train the
  calibrator.
- **Test:** held-out projects and Python versions, added later, evaluated once.
- Cross-validation on dev is grouped by **bug**: the positive and negative runs of one bug must be
  in the same fold. Where possible also group by project.
- The BugsInPy test files are ground truth for validation only. The reviewer, critic, and repro
  generator never see them.

## Threats to validity (to state in the paper)
- BugsInPy bugs are public; the models may have seen them.
- Patches are tiny (median 7 changed lines) compared to real PRs.
- Labels rely on location plus an LLM judge; agreement with hand labels is reported.
- Negative runs may contain real latent issues the dataset does not know about.
- Python only; one model family for reviewer and critic unless stated otherwise.


## Deviations log
- 2026-11-21 (Phase 3 step 3): the reviewer sees the annotated diff plus the enclosing function of each
  hunk (at most 80 lines per function, whole prompt capped at ~4,000 estimated tokens, read with
  `git show` at the buggy commit for positive runs and the fixed commit for negative runs), not the
  full changed files named in "Unit of evaluation". Reason: the Groq free tier allows 8K tokens/min and
  200K tokens/day on the reviewer model, and reasoning tokens count. Screening on 5 dev cases,
  location-only: found 5/5 with context vs 3/5 without (4/5 after the known thefuck-10 ground-truth gap),
  extra findings 0 vs 1, quiet on fixes 3/5 vs 2/5. n = 5, so this is a screen, not a ranking; the
  with/without comparison should be repeated on the pilot with the judge in place.

- 2026-11-22 (Phase 3 step 5b, ground truth): bug_locations now include one anchor location for each
  pure-insertion change group inside a mixed hunk (code the buggy version is missing) that lies outside
  the removed range and is not comment-only. Before, such insertions were dropped, so a reviewer pointing
  at a missing check could be scored as a miss. Seven cases changed: httpie-5, thefuck-10, thefuck-11,
  thefuck-13, thefuck-24, thefuck-28, tornado-5. A fix to the ground truth made before any scoring run;
  location matching is only a pre-filter before the judge, so the extra anchors cannot make a wrong finding
  count as correct. benchmark/refresh_locations.py regenerates locations from negative.diff and a test keeps
  meta.json in sync.
- 2026-11-22 (Phase 3 step 6b, judge): judge prompt j1 -> j2. j1 answered no to a finding whose wording was
  reversed relative to the patch: the reviewer sees the fixed->buggy diff, so it says "removed" where the
  patch adds code (pilot case tornado-4 f2). j2 adds one sentence telling the judge about the reversal; the
  yes/no rule is unchanged. The change was made after the pilot judge run, from the judge's own stated
  reason, not from hit counts. On the 12 pilot findings judged under both prompts, 1 verdict(s) changed (tornado-4:positive:s0:f2);
  the rest were identical. j1 verdicts stay in labels.jsonl and are ignored. j2 is frozen for dev-set
  judging; agreement with hand labels is the validation.



## Baselines and calibration (added 2026-11-22, before any dev-set run)
Baselines, each scored with the same labels and intervals as the system:
- No gate: every finding is auto-posted (the reviewer alone).
- Always escalate: a human reviews everything and nothing is auto-posted; the reference for escalation cost.
- Reviewer self-confidence: auto-post when the reviewer's own self_confidence is at or above a threshold;
  the full threshold sweep is reported as an operating curve. This is the baseline the gate must beat; treat
  it as a real opponent, not a strawman.
- Critic only: auto-post when the critic's confidence is at or above a threshold (once the critic node exists,
  Phase 4).
- Token log-probabilities: only for a provider that returns them; none is planned, so this baseline is dropped
  unless one is found.
Thresholds behind any headline number are not tuned on the data they are reported on (grouped cross-validation
by bug, Phase 5); curves show every threshold.

Calibration and ranking of a confidence score (self-confidence, critic confidence, gate confidence before and
after the calibrator), over all scored findings, positive and negative runs, with label = true positive as
defined above:
- Brier score, with the base-rate predictor (always predict the overall true-positive rate) as reference and
  the skill score 1 - Brier/reference.
- Expected calibration error over up to 5 equal-mass bins, identical scores never split across bins (scores
  cluster on a few values), with the reliability table (bin range, count, mean score, observed true-positive
  rate).
- AUROC: the probability that a random true positive scores above a random false positive, ties counting half.
  It isolates ranking quality, which a threshold gate depends on, from calibration, which Brier and ECE also mix in.
Intervals: cluster bootstrap over cases (B = 2000, fixed seed), as for the other run-level metrics.

Interval clarification: a percentile bootstrap collapses to a single point when every case succeeds or fails,
which is not certainty. Run-level proportions (detection recall, auto-post recall, fix-flag rate) are therefore
also reported with a Wilson interval (valid with one repeat per case), and the operating curve shows the Wilson
interval wherever its bootstrap band has zero width.

## Static analysis (added 2026-11-23, before any dev-set run)
- Engine and rules: `python -m ruff check --isolated --select F,E9` (pyflakes-class correctness rules plus
  syntax/IO errors). `--isolated` ignores the benchmark project's own ruff config, so results do not depend on it.
  Style and convention rules (E4, E7, W, C90 ...) are excluded on purpose: static_overlap is a non-LLM signal that
  can unlock an auto-post, so a style hit near an unrelated finding must not count as corroboration.
- Input: the full new-version file at the commit the reviewer saw (buggy commit for positive runs, fixed commit
  for negative runs). An issue is kept only if its row span touches a line the diff added.
- Overlap: a finding gets static_overlap = 1.0 if a kept issue in the same file has a row span intersecting
  [line - 3, line + 3]; otherwise the signal is unavailable (never 0.0). Non-Python files, and files that cannot be
  read or linted (ruff blocked, timeout), are unavailable and logged in the run's errors.
- The ruff version is stored in every signal record (data/signals/static.jsonl). A rule-set ablation (ruff default
  rules; F+E9+B) is planned for Phase 5 and is reported next to the headline numbers.

## Sandbox environment (added 2026-11-28, before any dev-set run)
- One image per distinct environment, not per project or per bug. Key = hash of the Python minor version, the bug's
  BugsInPy requirements.txt lines (comments, blanks and -e lines dropped) and the tooling pins. The 51 dev cases need
  6 distinct environments (httpie 2, thefuck 2, tornado 2). Images are built lazily, once each, with the network on.
- Build mirrors benchmark/verify_repro.py: requirements installed one line at a time (a failed pin is recorded in the
  image and reported, it does not abort), markupsafe<2.1 when jinja2 is present, then coverage==7.2.7 and pytest 7.4.4
  only if pytest is absent.
- Run: a throwaway tree from `git archive` of the commit the reviewer saw, PYTHONPATH=/src (plus the BugsInPy
  pythonpath), --network none, 512 MB, 1 CPU, 256 pids, hard kill at 30 s (config.SANDBOX_TIMEOUT_SECONDS). Timeouts,
  setup errors and collection errors make the signal unavailable, never 0.0.
- Fidelity check before any repro is generated: BugsInPy's own failing test, run through this sandbox, must give the
  same buggy/fixed exit codes as benchmark/repro_results (that check uses a 120 s limit; the 30 s limit is for repros),
  and a coverage + network-off self-test must pass. BugsInPy tests are used only to validate the environment and are
  never shown to the reviewer or the repro generator.
- Findings from the first real run (2026-11-28). (1) `git archive` applies core.autocrlf, so on Windows it produced CRLF
  trees and tornado-4's fixed test failed on byte-exact file sizes; extraction now forces core.autocrlf=false and
  core.eol=lf, as benchmark/verify_repro.py does. (2) httpie-4's ground-truth test calls
  socket.gethostbyname('httpbin.org') and talks to the real host, so it cannot run offline: with the network off both
  trees fail at that line, and with the network on the same image reproduces Phase 2 (buggy: assert 2 == 1, fixed:
  passes). `check` reports it as SKIP (src/sandbox.py NETWORK_GROUND_TRUTH). Repro runs stay offline.

## Sandbox verdict (added 2026-11-29, before any dev-set run)
- Applies to a pytest repro written by a model that is none of the reviewer, critic or judge, run on the tree the
  reviewer saw (buggy commit for positive runs, fixed commit for negative runs). The repro writer gets only what the
  reviewer got (diff plus enclosing function) and the finding; never the fixed commit, BugsInPy's tests or labels.
- Values: 1.0 = a test fails, the failure matches expected_failure, and the flagged statement executed. 0.0 = every
  test passes, the repro contains an assertion, and the flagged statement executed (the veto). Unavailable otherwise.
  This adds two conditions to docs/signals.md (coverage on 1.0, an assertion on 0.0); both only make a verdict
  harder to reach.
- Matching: an exception name (KeyError, requests.TooManyRedirects -> TooManyRedirects) must equal the type of the
  first failing exception and the traceback must pass through the flagged file. Any other expected_failure is a
  behaviour claim and needs an assertion-style failure (AssertionError, or pytest's Failed, which is DID NOT RAISE).
  A null expected_failure is unavailable and costs no LLM call.
- Flagged statement: the innermost statement containing the flagged line (a compound statement owns only its header
  lines), else the next statement within 3 lines. Executed means coverage lists that statement's first line.
- Collection or setup errors, timeouts, a failure of the wrong type, a failure outside the flagged file, a skipped
  test and an unexecuted flagged statement are all unavailable, never 0.0.
- The pytest outcome comes from a recorder plugin (src/sandbox.py SANDBOX_PLUGIN): exception type, traceback files
  and per-test outcomes, not parsed text.
- Known weakness, reported rather than hidden: a repro written from a wrong claim can encode the same misconception
  and verify a false finding. Pilot and dev reports include the share of sandbox_verified = 1.0 among findings the
  judge labels false, and the share of 0.0 among true ones (a true finding wrongly vetoed).

## Repro generation (added 2026-11-29, before any dev-set run)
- Writer model: gemini:gemini-3.5-flash-lite (exact id; no -latest or preview alias), a fourth role that differs from
  the reviewer, critic and judge. The pilot bake-off runs the same findings through gemini:gemini-3.1-flash-lite.
  Selection rule, fixed now: the model with fewer false verifications (sandbox_verified = 1.0 on a finding labeled
  false); on a tie, the one that verifies more true findings. The winner is frozen before any dev-set run. The pilot
  has few findings, so this is a plumbing and sanity check, not a measured difference.
- Input: the reviewer's own input (annotated diff plus enclosing function) and the finding (file, line, claim,
  expected_failure). Never the fixed commit, BugsInPy's tests or labels. Prompt version repro-v1, temperature 0.0.
  The model may decline by returning an empty test (verdict unavailable, reason no_repro).
- Attempts: at most 2. A second attempt happens only when the first test is not valid Python for the project's
  version or fails at collection, and it is shown the error output (at most 1200 characters). A test that runs and
  fails for the wrong reason is judged as it is, not retried. Findings without an expected_failure make no model call.
- The bake-off also runs each repro on the other commit's tree (the fixed one for a positive run) to measure the
  generator; that run never influences a verdict and does not exist at review time.
- Reported for every model: true findings verified 1.0 (yield), false findings verified 1.0 (false verification),
  true findings vetoed 0.0, and for verified true findings how many pass on the fixed tree.

### Deviation 2026-11-29: repro-v2 (made after the repro-v1 pilot bake-off, before any dev-set run)
- What the v1 pilot showed (data/signals/sandbox_*.jsonl, kept): for both writers 7 of 16 executable findings ended
  line_not_covered; in the thefuck cases the stored detail is a TypeError raised before the flagged line (the repro
  called the code with a newer signature than the commit has). One true finding (httpie-3) was vetoed by a repro that
  wrapped the call in pytest.raises for the very exception the bug causes, so it passed on the buggy tree and failed
  on the fixed one. One true finding (httpie-4) was verified by a repro that also fails on the fixed tree; that is
  the documented weakness and is not changed.
- Changes (prompt version repro-v2; v1 records stay in the file and are filtered out by version): (1) the prompt says
  the expected failure is what the bug causes and must not be wrapped in pytest.raises; (2) a test that wraps the
  expected exception in pytest.raises is rejected before running and counts as an attempt; (3) a test that never
  reaches the flagged statement gets the repair attempt too, shown the run output (or a note that the line never
  ran). Attempts stay capped at 2. Verdict rules are unchanged.
- Consequence to watch: repairs that make a repro reach the flagged line also make a false verification possible where
  v1 was shielded by unavailable. The v2 pilot reports false verifications next to the v1 numbers. The writer-model
  selection rule above is applied to the v2 results of both models.

### Repro writer decision (2026-12-01, after the repro-v2 pilot bake-off, before any dev-set run)
- Pilot v2, 18 findings (12 true, 6 false). gemini-3.5-flash-lite: true findings verified 3 (all 3 pass on the fixed
  tree), vetoed 1, unavailable 8; false findings verified 1, vetoed 2, unavailable 3. gemini-3.1-flash-lite: true
  verified 4 (3 pass on the fixed tree), vetoed 1, unavailable 7; false verified 0, vetoed 2, unavailable 4.
- The rule fixed in advance (fewer false verifications; on a tie, more true findings verified) selects
  gemini:gemini-3.1-flash-lite. config.MODELS["repro"] is set to it and is frozen for the dev pass.
- Caveats, not hidden: one finding separates the models on the deciding criterion, and with 6 false findings a true
  false-verification rate of roughly 40% is still consistent with 0 observed. In v1 the order of yield was the other
  way round. The single false verification (3.5, tornado-1 negative run) was a TypeError "'Mock' object is not
  iterable" raised inside project code because the test passed a Mock: a scaffolding artifact, handled by the
  deviation below. Both writers leave 4 of 12 true findings unavailable because the repro never reaches the flagged
  line even after the repair attempt, so the sandbox signal is sparse; that is reported as a result, not tuned away.
  The slowest 3.1 finding took 508 s (two attempts), a latency risk for the dev pass; wall time is reported there.

### Deviation 2026-12-01: mock_artifact (verdict rule, before any dev-set run)
- For an exception claim, a failure whose message names a Mock object ("'Mock' object ...", also MagicMock,
  AsyncMock, NonCallableMock) is unavailable with reason mock_artifact: the exception was caused by the test's own
  mock, not by the code under review. Behaviour claims are unchanged. The v2 pilot numbers above were produced before
  this guard; under it the 3.5 false verification would have been unavailable.

## Self-critique (added 2026-12-01, before any critic run)
- Role: a second model tries to refute each finding. Input: exactly what the reviewer saw (annotated diff plus
  enclosing function) and one claimed defect (file, line, claim, expected failure). The critic never sees the
  reviewer's self_confidence, severity or category, the sandbox result, or any label, so its verdict is independent of
  the other signals. Prompt version critic-v1, temperature 0.0, one call per finding, JSON reply
  {rebuttal, verdict, confidence}. The prompt is the same for every candidate and is not tuned on the pilot labels;
  changing it after results are seen is logged here as a deviation.
- Verdict rules: self_critique_agree = 1.0 for verdict "agree" (no concrete rebuttal); 0.0 for "rebut" with a
  non-empty rebuttal (at least 10 characters); unavailable (never a guess) for a "rebut" without a rebuttal, an
  unparseable reply or a failed call. The critic's own confidence and rebuttal text are logged on the finding and
  used only as features and as the critic-only baseline; the gate formula uses the binary verdict.
- Model choice (fourth distinct role: it must differ from the reviewer, judge and repro writer). Candidates, fixed now:
  groq:qwen/qwen3.8-27b, gemini:gemma-4-26b-a4b-it, gemini:gemini-3.5-flash-lite. Run on the same pilot findings that
  have a label (judge prompt j2, plus the location and negative-run rules). Selection rule, fixed before any run:
  (1) highest balanced accuracy = mean of [share of true findings agreed] and [share of false findings rebutted],
  a finding with no verdict counting as wrong; (2) tie: fewer true findings rebutted; (3) tie: fewer findings without
  a verdict; (4) tie: the candidate whose provider differs from the judge's and the repro writer's (not gemini).
  A candidate that cannot be run (unknown model id, quota) is excluded and the reason logged. The winner is frozen
  in config.MODELS["critic"] before any dev-set run. If the best balanced accuracy is at or below 0.5 (chance), the
  winner is frozen anyway and the critic is reported as no better than chance; Phase 5 ablations set its weight.
- What the pilot can and cannot show, stated in advance. With weights 0.5 sandbox / 0.3 critic renormalised, a finding
  whose only available signal besides the critic is sandbox_verified = 1.0 scores 1.0 on "agree" and 0.625 on "rebut",
  below the lowest auto-post threshold (0.65): a rebuttal acts as a veto on a sandbox-verified finding. When the
  sandbox signal is unavailable and static_overlap is too, the gate escalates whatever the critic says. The critic
  therefore only changes outcomes on the few findings with a non-LLM signal, and a pilot of 18 findings cannot show
  that it improves precision. It can show whether the critic wrongly vetoes true findings (recall cost) and whether
  it rebuts false ones. Both are reported with the counts, not only the shares; one finding moves a share by 8 to 17
  points. The pending hand-labels do not change the rule: it is applied to the labels above.
- Reported for the chosen critic on the dev pass: balanced accuracy, true findings rebutted, false findings agreed,
  findings without a verdict, and the critic's confidence as a baseline (AUROC, Brier skill, ECE) next to the
  reviewer's self-confidence.
- Known weaknesses, kept in the threats to validity: the critic reads the same text as the reviewer, so their errors
  are correlated; gemma-4-26b would share a family with the judge (gemma-4-31b), which could correlate critic and
  label errors; qwen3.8-27b is a preview model whose id may change.

### Critic decision (2026-12-01)
Pilot bake-off, prompt critic-v1, 18 labeled findings (12 true, 6 false), temperature 0.0:
- groq:qwen/qwen3.8-27b: true agreed 7, rebutted 4, no verdict 1; false rebutted 5, agreed 1. Balanced accuracy 17/12 / 2
  = 0.708. Its confidence was 0.95 on 13 of its 17 verdicts (AUROC 0.58, uninformative). One call failed
  (tornado-4:positive:s0:f0, counted as no verdict).
- gemini:gemini-3.5-flash-lite: true agreed 9, rebutted 3, no verdict 0; false rebutted 4, agreed 2. Balanced accuracy
  17/12 / 2 = 0.708. Confidence AUROC 0.34.
- gemini:gemma-4-26b-a4b-it: returned empty replies (invalid JSON) on several findings, calls took 40 to 756 s, and the
  script stopped after 3 errors in a row with 14 of 18 findings recorded: true agreed 5, no verdict 7; false rebutted 1,
  agreed 2, no verdict 3; balanced accuracy 0.292. Not retried: a candidate that cannot run is excluded.
- Rule outcome: qwen and flash-lite tie exactly on balanced accuracy. Rule 2 (fewer true findings rebutted) gives
  flash-lite (3 vs 4), and rule 3 agrees (0 vs 1 findings without a verdict); rule 4 is not reached.
  Frozen: config.MODELS["critic"] = "gemini:gemini-3.5-flash-lite". The "at or below chance" clause does not apply.
- Script bug, found when reading the results and fixed before freezing (not a definition change): the first
  `--compare` printed qwen as the rule winner because it compared balanced accuracy as floats, and the two exact ties
  differ in the last digit (0.7083333333333334 vs 0.7083333333333333), so the tie-breaks were never reached. rank_key
  now compares exact fractions from the counts (tests added, including this case). The recorded signal files are
  unchanged; only the ranking code was wrong.
- Reading it honestly: the winner is decided by one finding (rule 2: 3 vs 4), on 18 findings. The critic rebuts 3 of the
  12 true findings, which under the gate vetoes any of them that is sandbox-verified (cost measured in the pilot replay).
  Its confidence is not a usable signal on this sample (AUROC 0.34 for the chosen model, below chance), so the binary
  verdict stays the only critic input to the gate. The chosen critic is from the same provider and family as the repro
  writer (gemini-3.1-flash-lite, a different model); tie-break 4 would have preferred qwen but was not reached.
  Comparison with the reviewer's self-confidence is part of the dev-set report, not decided here.

## Pilot end-to-end replay (added 2026-12-02, before the replay)
- What runs: the saved pilot reviewer findings (no reviewer call) through the real pipeline (src/pipeline.py: ingest,
  review, static, sandbox, critic, gate, persist), written to data/pipeline/pilot-<mode>.jsonl with the version tags and
  the gate configuration hash on every record. Cached mode fills the sandbox and critic signals from the stored
  bake-off results of the frozen models and prompt versions (repro-v2 with gemini-3.1-flash-lite, critic-v1 with
  gemini-3.5-flash-lite); live mode runs the real sandbox and critic nodes on selected runs. Cached mode tests the wiring,
  the persistence and the gate on real data; live mode tests the integration of the real nodes on a few runs.
- The gate is the frozen one: weights, thresholds and the security floor as in src/config.py, nothing tuned on the pilot.
  Whatever the replay shows is reported as it is; a surprising result is a finding to state, not a reason to change the
  gate before the dev-set run. A change to any gate parameter after this point is logged here as a deviation first.
- Reported: auto-post and escalate counts by label (true, false), the reasons, the share of sandbox_verified = 1.0 among
  false findings and of 0.0 among true ones, the critic veto cost (true findings verified by the sandbox that the critic
  rebuts) and the critic catch (false findings verified by the sandbox that the critic rebuts), then the standard metrics
  with intervals from benchmark.evaluate (--policy decisions), next to the self-confidence threshold baseline.
- Status of a replayed run: error when ingest or review failed, incomplete when a stage hit a stop condition (daily quota,
  Docker unreachable); both are skipped by the evaluation harness and listed, never counted as zero findings.
- What it cannot show: 18 findings and 10 bugs are a sanity screen. No claim about the gate beating the baseline is made
  from the pilot; that comparison is the dev-set report.

### Pilot replay result (2026-12-02; cached mode, 20 runs, 18 labeled findings: 12 true, 6 false; screening only)
- Wiring: all 20 runs replayed with no errors. regate from the stored signals reproduced all 18 decisions (0 changed, no gate
  configuration drift). A live run of httpie-2:positive:s0 through the real Docker sandbox, repro writer and critic ended ok
  with no stage errors and gave signals and a decision identical to the cached run.
- Frozen gate: auto-posted 4, all true: precision 1.00 [0.51, 1.00] (Wilson, n = 4); escalation rate 0.78 [0.55, 0.91], so the
  goal of < 40% is NOT met (positive runs 0.71, negative runs 1.00 [0.51, 1.00]); auto-post recall 0.40 [0.10, 0.70] (Wilson
  [0.17, 0.69]); false positives auto-posted per negative run 0.00; fix-flag rate 0.40 [0.17, 0.69] (4 of 10 negative runs).
- Baselines on the same findings: no gate precision 0.67 [0.44, 0.84]. Self-confidence >= 0.85: precision 0.62, escalation
  0.11, auto-post recall 0.80. >= 0.90: precision 0.86 [0.67, 1.00], escalation 0.61, recall 0.60. >= 0.95: precision 1.00
  (n = 2), escalation 0.89, recall 0.20. The gate (escalation 0.78, precision 1.00, recall 0.40) lies between the 0.90 and 0.95
  points: no separation is visible. The baseline threshold was read off the curve after the fact; the gate was not tuned.
- Why escalation is high: 11 of 18 findings escalate as no_non_llm_support (7 true, 4 false), 3 as sandbox_veto (2 false,
  correct; 1 true, wrong), 4 pass the gate. static_overlap was unavailable on all 18. The sandbox verified 4 of 12 true findings
  (33%) and 0 of 6 false ones. Sandbox outcome of the 7 unsupported true findings: line_not_covered 4, no_expected_failure 2,
  wrong_failure_type 1; of the 4 unsupported false findings: no_assertion 2, wrong_failure_type 1, line_not_covered 1. The
  wrongly vetoed true finding (httpie-2:positive:s0:f0) ended clean_and_covered: the repro passed and covered the flagged line.
  The cause is sandbox yield, not the thresholds.
- Critic: changed no decision on the pilot (it rebutted 0 of the 4 sandbox-verified true findings, and no false finding was
  verified, so there was nothing to catch). Its confidence is not informative here (AUROC 0.34). The pilot does not decide the
  critic's value; Phase 5 ablations do.
- Calibration of the gate confidence (all 18 findings): AUROC 0.76 [0.62, 0.93]; Brier 0.25 against 0.22 for the base-rate
  predictor (skill -0.13 [-1.49, 0.49]); ECE 0.21 [0.08, 0.40]. The 7 findings at confidence 0.00 include 3 true ones (the critic
  rebutted and no other signal existed), so the score is an ordering and veto signal, not a probability; the calibrator
  addresses that in Phase 5.
- Reading: no false finding is auto-posted and the 4 that are posted are right, at 78% escalation and 0.40 auto-post recall.
  No gate parameter changed. No claim of beating the self-confidence baseline is made (n = 18).

## Phase 5 plan (pre-registered 2026-12-02, before the dev pass)
- Frozen for the dev pass: reviewer model and prompt, judge j2, repro-v2 with gemini-3.1-flash-lite, critic-v1 with
  gemini-3.5-flash-lite, and the gate weights, thresholds and security floor as in src/config.py (the configuration hash is
  stored on every record). A change to any of them is logged here as a deviation before it affects a result.
- Order: (1) full dev pass: reviewer on all dev cases (102 runs), judge j2 on the location-matched findings, then the pipeline
  with the real sandbox and critic nodes (live mode); (2) every ablation by offline replay from the stored signals, no quota;
  (3) generator variants only after reading step 1 (below); (4) the held-out test projects once, with the configuration frozen
  after dev.
- Reported next to the headline metrics (definitions above): the support rate (share of findings with at least one non-LLM
  signal), the sandbox outcome by reason for true and for false findings, and the critic's veto cost and catch, all as counts.
- Ablations: drop each signal; with and without the non-LLM-support rule; flat versus severity thresholds; formula versus the
  calibrator (grouped cross-validation by bug). They are reported, and none replaces the frozen configuration unless a rule for
  adopting it, naming the metric it must improve and the metric it must not worsen, is written here before that variant is
  evaluated on dev.
- Generator variants, named now so that they are not invented after seeing results: (a) the reviewer states an expected_failure
  for every finding (2 of the 7 unsupported true pilot findings had none); (b) the writer's retry is told which lines the
  failed test covered when the flagged line was not reached (4 of the 7); (c) more than 2 attempts. Each is a labeled variant
  (reviewer-v2, repro-v3, attempts) run on the same dev findings with the same metrics and its extra calls counted; the frozen
  versions stay in every table as the baseline. They are tried only if the dev pass shows these reasons dominate, not on the
  7 pilot findings.
- Unchanged from STATUS: hand-audit 30 judge labels; assign categories to the 51 cases; planted security cases for the floor;
  held-out test projects (tqdm, black, PySnooper) untouched until then and evaluated once. The hand-labelling of the 18 pilot
  findings is still open (Manikant) and gates the judge-agreement report.

### Variants after the dev pass (logged 2026-12-05, after reading the dev results, before any variant is run)
- What the dev pass showed with the frozen configuration (data/pipeline/dev-live.jsonl, 88 labeled findings): auto-post precision
  0.81 [0.60, 0.92] and escalation rate 0.76 [0.66, 0.84], so neither goal is met; at the same escalation the self-confidence
  baseline (score >= 0.95: precision 0.86, auto-post recall 0.35) is not worse than the gate (0.81, 0.31); the gate confidence has
  AUROC 0.56 [0.45, 0.66]. The sandbox verified 8 of 32 false findings (the pilot: 0 of 6). The critic rebutted 4 of those 8 and 5 of
  the 22 verified true findings. Of the unsupported true findings (28), 12 are line_not_covered, 7 wrong_failure_type,
  3 no_expected_failure, 3 no_assertion, 2 failure_outside_project, 1 collect_error.
- What reading the 8 false verifications and the 5 blocked true findings showed. src/repro.py has two oracles: when the expected
  failure names an exception it must be that exception, raised inside the flagged file, not from a mock; when it is a behaviour
  description, any assertion-style failure of the test's own assert counts once the flagged statement ran, so a test that restates
  the claim satisfies it by construction. 6 of the 8 false verifications are of the second kind (tornado-3:f0 even asserts a
  RuntimeError that the change removed on purpose); the other 2 are natural exceptions on inputs real callers do not produce
  (thefuck-3, thefuck-8). In 3 of the 5 blocked true findings the critic's reasoning is visibly unsound (thefuck-5, -7, -9), its
  verdict can contradict its own text, and its confidence is not informative.
- These issues were named after the dev results were read, so the variants below are exploratory: their dev numbers are
  development numbers and are optimistic, and only a result on the held-out test projects, run once with the configuration
  frozen after dev, counts as a claim. The frozen configuration stays as the baseline in every table and its stored signals are
  never overwritten: every variant writes its own file under its own version tag, and the ablation tool takes signal sets by version.
- Variants, tried in this order (cost rises from no calls to hours of Docker):
  d. oracle-strict (no new calls): a sandbox_verified = 1.0 that rests on a behaviour-type expected failure is treated as
     unavailable; verification by a named exception raised inside the flagged file keeps 1.0. Replayed offline with the real gate.
  e. critic-v2, evidence-aware (about 88 critic calls): the critic also sees the repro test and its failing output and judges
     whether the test shows a defect under realistic use through the project's public entry points (no impossible states, no
     restating the claim, intended behaviour changes are not defects); it gives the verdict first and the reason second.
  f. repro-v3: variant (b) named above plus two writer rules (take the expected behaviour from the code's docstrings, comments and
     callers and not from the claim; call the public entry point) and permission to return no test when the contract is unclear.
- Adoption rule for d, e and f, fixed now: a variant is carried to the held-out test run only if, on the 88 dev findings, (1) false
  findings auto-posted do not exceed the frozen 4, (2) true findings auto-posted are at least the frozen 17 minus 2, and (3) at
  least one of the two is strictly better (fewer false, or more true). Together they cannot raise escalation by more than 6 of 88
  findings, so a variant cannot win by escalating everything. The rule counts findings: a one-finding change is noise at this size,
  which is why the test set and not dev makes the claim, and why a variant that passes is still reported next to the frozen one.
- What none of them can do: execution cannot tell an intentional behaviour change from a defect (the tornado-3:f0 case); that limit
  belongs in the threats to validity and bounds what the gate can reach. The goals of < 40% escalation and > 90% precision may not
  both be reachable with these signals; if they are not, that is the result and it is reported as such.

### Variant d result and the scope of variant e (2026-12-05, d replayed offline, e not yet run)
- Variant d, replayed offline with the real gate on data/pipeline/dev-live.jsonl: verified findings by oracle kind were exception
  10 true / 2 false (false share 0.17) and behaviour 12 true / 6 false (0.33), a difference that is not significant (Fisher exact
  p = 0.42); the critic rebutted 3 of 10 true and 0 of 2 false exception-verified findings, and 2 of 12 true and 4 of 6 false
  behaviour-verified ones. The frozen replay reproduced the stored decisions (true 17, false 4). Variant d gave true 7, false 2,
  precision 0.78, escalation 0.90, so condition (2) of the adoption rule failed (7 < 15): d is rejected and is not carried to the
  test run. The 4 false findings that still pass the gate are 2 behaviour-type (thefuck-14:f1, thefuck-31) and 2 exception-type
  (thefuck-3, thefuck-8), so no rule on the oracle kind removes them without removing true findings.
- Scope of variant e, stated before it is run: the critic can change a decision only where a finding has non-LLM support and is
  not vetoed, which on dev is exactly the sandbox-verified set (support rate 30 of 88). critic-v2 is therefore run on those
  findings (about 30 calls, not the 88 first estimated), with the same model as the frozen critic (gemini-3.5-flash-lite) at
  temperature 0; for every other finding the v1 verdict is kept. The adoption rule is unchanged.

### Variant e result and the latent audit (2026-12-05, before any audit label exists)
- Variant e (critic-v2 on the 30 sandbox-verified findings, frozen model, temperature 0), replayed offline with the real gate:
  verdicts on verified true findings were defect 18, not_defect 4 (critic-v1: agree 17, rebut 5); on verified false findings
  defect 6, not_defect 2 (v1: agree 4, rebut 4). Auto-posts true 18, false 6 (precision 0.75, escalation 0.73) against the frozen
  true 17, false 4 (0.81, 0.76). Condition (1) of the adoption rule failed (6 > 4): e is rejected and not carried to the test run.
  It recovered thefuck-5, -7 and -9 (unsound v1 blocks) but lost two sound catches (httpie-5:negative:s0:f1, thefuck-4:negative:s0:f0)
  and newly blocked two true findings (thefuck-27, tornado-3:f0). Reading: showing the critic the failing test anchors it to the
  test (24 of 30 verdicts are defect), so critic-v1's blindness to the sandbox is what makes it independent evidence; requiring
  both critics gives true 15, false 4, which fails condition (3). Variants d and e are rejected and f is not started: no variant
  tuned on these 88 findings is carried forward.
- What the data pointed to instead: all 8 false verifications, and so all 4 false auto-posts (thefuck-14:negative:s0:f1,
  thefuck-31:negative:s0:f0, thefuck-3:negative:s0:f0, thefuck-8:negative:s0:f0), are negative-run findings, false by the
  pre-registered rule with no human check. A blind hand audit of the sandbox-verified negative-run findings
  (python -m benchmark.handlabel sample ... --negatives-from-pipeline) says whether they are real latent issues in the fixed code.
  How the answers are used, fixed before they exist: the headline numbers do not change; a separate latent-adjusted row counts an
  auto-posted negative-run finding marked real_issue = yes as a true finding and counts no and unsure as false; it is reported next
  to the headline with the number of findings audited, and it covers only the sandbox-verified negative-run findings. The labeler
  had read the repro tests of these findings before labeling, so the audit is not fully blind, and the report says so.

### Deviation: the audit labels are LLM pre-labels reviewed by the human (2026-12-05, before any audit label exists)
- The blind human audit could not be done by hand in the time available. Instead every item on the audit sheet (18 judge verdicts
  and the 8 sandbox-verified negative-run findings) is pre-labeled by a model that took no part in producing the findings or the
  labels (groq:qwen/qwen3.8-27b at temperature 0; the reviewer is gpt-oss-120b, the judge gemma-4-31b, the critic and the repro
  writer gemini flash-lite). It sees only the claim, the patch and, for the latent question, the fixed code in context, never the
  sandbox result, the repro test, the critic, the judge's verdict or the gate decision. The human then reads every item with the
  rater's label and reasoning in front of them and changes the ones they disagree with; each final label records whether it is the
  rater's or the human's (column source).
- What this changes about the claims: it is not an independent human audit. It measures agreement between two models (judge and
  rater) and a human's corrections to the rater, and a reviewer who is shown an answer tends to accept it, so the corrections
  understate the rater's errors. The latent-adjusted row is reported with that provenance, as LLM-prelabeled and human-reviewed,
  with the number of items the human changed. The rule for using the labels is unchanged: yes counts as a true finding in that
  row, no and unsure as false, and the headline numbers do not change.
- A blind human label of the 8 latent items, made without the rater's answers in view, is still wanted when there is time, and
  would replace these labels where the two differ.
### AI-assisted label changes (2026-12-11)
3 of 26 rater labels were changed: thefuck-3:negative:s0:f0 (no to yes), httpie-5:negative:s0:f1 (yes to no), thefuck-14:negative:s0:f1 (yes to no). An AI assistant (Claude) suggested them after reading the code; the author accepted them. The label file records them as 'human', but they are not independent human labels. Only some items were re-checked.

### Variant g: differential oracle (logged 2026-12-11, before it is run)
- Deviation: this reopens tuning on dev, which was stopped after variant e. Dev numbers for g are exploratory; only the held-out test counts as a claim.
- Rule: each stored repro with sandbox_verified = 1.0 is run unchanged on the base tree of the reviewed change. It stays 1.0 only if all its tests pass there; otherwise it becomes unavailable. No LLM calls.
- Adoption rule: same as d and e (false auto-posts at most 4, true auto-posts at least 15, at least one strictly better than frozen).
- Threat to validity: dev positive cases are reversed bug fixes, so their base is the fixed code, which may favour this check compared with real pull requests.

### Variant g result (2026-12-11)
- 30 sandbox-verified findings, all still failing on the head tree. Frozen: true 17, false 4 (precision 0.81). Variant g: true 13, false 3 (0.81). Condition (2) failed (13 < 15): g is rejected. Dev tuning stops; the frozen configuration goes to the held-out test.
- Latent-adjusted row for the frozen configuration: 19 of 21 auto-posts (0.905), with thefuck-3 and thefuck-8 counted as real (8 sandbox-verified negative-run findings audited; LLM pre-labels with AI-assisted changes, not blind human labels). The headline stays 0.81.

## Deployment and the frozen configuration (added 2026-12-20, after the dev pass, before the held-out run)
Purpose: record that the deployment work (public site, worker, PR bot) did not change anything the dev results depend on, and how
that can be checked.
- Frozen since the dev pass: reviewer, critic and repro models and prompts, temperatures, signal weights, thresholds, severity
  categories and the review-input limits (values in src/config.py; prompt constants in src/reviewer.py, src/critic.py,
  src/repro_gen.py and src/review_input.py).
- Check: scripts/frozen_fingerprint.py hashes those values. `python scripts/frozen_fingerprint.py --against d9dc672` reports
  IDENTICAL (gate configuration hash 63342c968cc7). tests/test_frozen_config.py pins the fingerprint, so a change fails the test
  suite and has to be logged here first.
- Shared code that deployment touched, and why the benchmark path is unaffected:
  - src/review_input.py: the body of build_review_input moved into build_from_diff, so the site and the bot build the reviewer's
    text with the same code. The text, token estimate, notes and budget flag of all 204 benchmark variants (51 cases, positive and
    negative, with and without context) were compared by hash before and after the move and are identical.
  - src/sandbox.py, src/repro.py, src/repro_gen.py, src/nodes.py: run_sandbox gained hardened=False (off by default). The flag is
    passed down only when a caller sets it, so benchmark calls are unchanged; the verdict logic is untouched.
  - New and not used by the benchmark: src/review.py, src/pr_review.py, src/jobs.py, src/worker.py, src/gh_comment.py, app.py and the
    GitHub workflow.
- The live environment differs from the benchmark environment on purpose: a Python 3.11 image with only pytest and coverage (no
  project requirements), and a container that is read-only, unprivileged and without capabilities. The 12 verdict scenarios of
  `python -m src.repro selftest --live` gave the expected verdict in all 12 under that setup.
- Live results are not evidence for the metrics: submitted code has no labels, the environment differs and the inputs are
  self-selected. They are never added to the dev or the test set.
- Observed in live use, recorded as a limitation and not as a result: for a change that removes a check (the bank-transfer example)
  the frozen repro writer produced a test with no assertion (verdict no_assertion), so the finding stays escalated; for a change
  that makes a call crash (a removed empty-list guard) it verifies. This matches the reasons for unsupported true findings in the dev
  pass. The writer prompt was not changed.
- The held-out run will use the configuration of the git tag frozen-config-2026-12-20, or a later commit with the same fingerprint.
- Update 2026-12-25 (hosted sandbox backend; no deviation from the frozen configuration). The live site now runs the generated tests in an E2B
  microVM (SANDBOX_BACKEND=e2b) and its worker inside the Streamlit app (EMBEDDED_WORKER=1). Both are opt-in; the benchmark path, the dev
  results and the held-out run use local Docker exactly as before. `python scripts/frozen_fingerprint.py --against frozen-config-2026-12-20`
  reports IDENTICAL after the change (gate 63342c968cc7; prompts reviewer v1, critic critic-v1, repro repro-v2).
  - Code touched: src/sandbox.py gained a 3-line branch in run_sandbox that fires only for tags starting `e2b:` (Docker calls are
    unchanged; the verdict logic is untouched); new: src/sandbox_e2b.py, scripts/e2b_parity.py, scripts/e2b_build_template.py; src/review.py
    gained `live_backend` (default docker); src/worker.py gained `start_background`.
  - Backend parity: the 12 scenarios of `python -m src.repro selftest --live` run through the hardened Docker sandbox and through E2B gave
    identical verdicts on 11. The twelfth probes the network: Docker refuses the connection (`None wrong_failure_type`), E2B accepts the TCP
    handshake and drops the traffic, so the test passes without asserting anything (`None no_assertion`). Neither can confirm a finding.
    scripts/e2b_parity.py pins the E2B value for that scenario as the one documented difference.
  - Offline check: E2B's "internet off" is verified on data, not on connect(): DNS lookup fails, an HTTP request to a raw IP gets no reply, a
    TLS handshake fails, a UDP DNS query gets no answer. The same four tests fail in an online sandbox (positive control).
  - Environment: template python:3.11 (3.11.18 when built; the local image tracks the current 3.11 patch release), coverage 7.2.7, pytest
    7.4.4, 1 vCPU, 512 MB. The runner script and pytest recorder are the Docker path's own (`sandbox.RUN_SH`, `sandbox.SANDBOX_PLUGIN`).
  - Not equivalent to Docker: no read-only root and dropped capabilities (the microVM is the boundary), passwordless sudo for the in-VM user,
    and code leaves the machine (the site says that submitted code is sent to E2B).
  - Live results remain outside the metrics, as before.

## Held-out test: pre-registration (2026-12-27, before any model has seen a held-out bug)
- Projects, in processing order: tqdm (9 bugs), black (23), PySnooper (3), cookiecutter (4), sanic (5), fastapi (16), luigi (33):
  93 bugs, every bug of each project, none picked by hand. BugsInPy commit: 11c5f1eea954a42132cfd06bf257766a7963e0fd.
- Deviation from the earlier plan (tqdm, black, PySnooper only): luigi, sanic, cookiecutter and fastapi are added because 51 dev
  bugs gave only 21 auto-posted findings, so 35 bugs would give a very wide interval. This was decided after the dev results were
  read and before any held-out result exists. The three original projects are also reported on their own.
- Exclusions, all made before the first model call and listed with their reason: (1) the bug does not reproduce (its test must fail
  on the buggy tree and pass on the fixed tree; benchmark/verify_repro.py); (2) the filters of benchmark/build_cases.py (test fails
  on a symbol the fix introduced, patch only touches tests, empty diff, no code location). A project is dropped only if it has no
  case left. A case that reproduces stays in the set even if the offline sandbox check fails: its sandbox signal is unavailable.
- Harness and environment fixes are allowed only before the first model call, apply to a whole project and are logged here.
- Configuration: the tag frozen-config-2026-12-20 or a commit with the same fingerprint (scripts/frozen_fingerprint.py).
- One run. A run is repeated only after an infrastructure failure, and each repeat is logged. No metric is computed until the run
  ends. If it cannot be finished, only projects that are complete are reported, in the processing order above.
- Metrics, labelling, intervals and baselines: as defined in this document, on split "test" only, never pooled with dev. The
  30-finding judge audit applies. A goal (auto-post precision above 0.90, escalation rate below 0.40) is called met only if the whole
  95% interval is on the right side of it.

### Harness fixes for the held-out projects (2026-12-29, before any model call)
Found by rehearsing benchmark/verify_repro.py without Docker. The dev environments are unchanged (same image keys for all 51 cases).
- All projects: UTF-16 requirements files are decoded; verify_repro installs the same requirement list as the sandbox build and,
  like it, adds pytest 7.4.4 if absent.
- black: _black_version.py (written by its installer) is added to each checkout.
- PySnooper: decorator, future, python_toolbox and six are added.
- cookiecutter (Python 3.6): coverage 6.2, freezegun, future, pytest 7.0.1, pytest-cov and pytest-mock are added; its
  `tox <test>` command is run as pytest.
- Not yet checked: the offline sandbox images for held-out cases.
- sanic (2026-12-29, before any model call): requests-async 0.5.0 is no longer on PyPI, so it is installed from the 0.5.0 tag on GitHub.
- PySnooper (2026-12-29, before any model call): the tests/ helpers of the fixed commit come with its test file. Without them bug 2 failed on an ImportError instead of the bug.
