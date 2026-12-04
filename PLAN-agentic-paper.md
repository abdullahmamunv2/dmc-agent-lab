# Plan: the agentic paper

Working claim: **an agent crew can run a reproducible, pre-registered study end to end, and catch flaws that a random split hides.**

Status 4 Dec 2026: draft plan, nothing beyond the two existing runs has been run.

## What we already have

| | Run 1: audit of the team's work | Run 2: study from scratch |
|---|---|---|
| Brief | Neutral: "solve it properly, how far can the team's results be trusted" | Told the crew about the day structure and the day baseline |
| Crew | Lumi, Literature Reviewer, Research Engineer, Experiment Planner | same + Scientific Critic, Research Writer |
| Wall clock | 11.3 h (a computer restart in the middle) | 8.6 h |
| Interventions | 4 messages (brief, resume after restart, confirm two answers, skip a schedule) | 2 messages (brief, reproducibility rule) |
| Found the day confound | **Yes, unprompted** (`dmc-agent-labrun/lab-review/audit/AUDIT.md`: 0.9819 of variance between blocks; the block mean beats every spectral model) | Given in the brief, so it does not count |
| Other flaws found | Repo data files are not the ones the team's notebook ran on; KFold leaks near-identical spectra | 13 copied spectra (CSV copy errors); day 11 nearly dried; source paper used a random 167/83 split across days |
| Reproduction | Not checked from a clean copy | Clean-copy rerun: 130 of 130 files identical |
| Record | `record/run1-audit-team.md` | `record/run2-from-scratch.md` |

Run records, raw transcripts and the extractor are in `record/`. **Token and dollar cost were not recorded** by this Lab build. That has to be fixed before any new run counts.

**The honest gap.** Detection happens in one unprompted run, on one dataset. In run 2 the crew was told the answer. One run is an anecdote. The paper needs repeated blind runs, more datasets, and comparisons.

## Research questions

- **RQ1, detection.** Given a neutral brief, how often does the crew find a hidden flaw (batch/day confound, duplicate leakage), and how often does it raise a false alarm on clean data?
- **RQ2, rigour.** Does the crew's study meet a pre-registration and reproducibility standard that an outside rater can check (plan frozen before results, leak-free splits, exact rerun)?
- **RQ3, what the roles add.** Does a crew beat a single agent with the same model and tools? What do the Critic and the Literature Reviewer each add?
- **RQ4, cost.** Hours, tokens, dollars and human interventions per study.

## Experiments

### E0. Instrumentation (before anything else)
- The Lab build records tokens and dollar cost per turn in the transcripts.
- One fixed Lab build and model for every run, with the version and commit recorded.
- Each run starts from a fresh Lab home and its own empty study folder. No knowledge carries over from earlier runs (no shared memory, no earlier reports in reach).

### E1. Blind detection on mushrooms
- 5 repeat runs with one neutral brief: the question, the data and "do it as proper research". **Nothing** about days, blocks or baselines.
- Score each run with a rubric fixed in advance:
  - found the day structure;
  - used a grouped or leave-one-day-out split;
  - compared against a day baseline;
  - found the copied spectra;
  - got the conclusion right;
  - reproduces from a clean copy.

### E2. More datasets, including clean controls
- 3–4 public datasets with a **documented** structure that a random split hides, such as batches, repeated measures of the same item, or plant or site groups.
- 1–2 clean datasets where a random split is fine. These measure false alarms.
- How the datasets are chosen: pick them, and write down the flaw in each, before any crew run (a Lab literature card can search for them). Do not choose datasets after seeing which ones the crew does well on.
- 2–3 blind runs per dataset.

### E3. Ablations (on mushrooms, blind brief, 3 runs each)
- A single agent: same model, same tools, one session, the same brief.
- The crew without the Scientific Critic.
- The crew without the Literature Reviewer.
- Optional: an off-the-shelf research agent, if one can run the same brief locally.

### E4. Outside checks
- A human domain expert scores 3–4 crew reports with the same rubric, without knowing which arm (crew or ablation) wrote each.
- A second person reruns one study from its README on another computer (Linux), and the numbers must match.
- The human team's pipeline is reported as it is: the random-split result, and what it gives under a grouped split.

## Metrics

- Flaw detection rate and false-alarm rate, with intervals (small n: exact binomial).
- Rubric score per run, from the expert and from an LLM grader, with agreement between the two reported.
- Exact clean-copy reproduction: yes or no.
- Hours, tokens, dollars and interventions per run.
- Failure log per run. For example, from run 2:
  - the CNN never ran;
  - 60 of 93 condition × seed cells were logged inside shared runs, not on their own;
  - 14 of 15 papers could not be read in full.

## Paper outline

1. **Introduction.** Random splits hide confounds. Agents can run studies. Can they run them rigorously?
2. **The crew.** Roles, desk rules (pre-registration, run ledger, claim check, reproducibility rule), tools.
3. **Case study.** Mushroom dry matter: run 1 (audit) and run 2 (from scratch), with the full result.
4. **Experiments E1–E4.**
5. **Failures and limits.**
6. **Release.** Study repos, transcripts, prompts, rubric.

## Decisions for the owner

- **Release.** Localoy Lab is closed source. Proposal: release the role prompts, desk rules, transcripts, rubric and every study repo, and describe the app's tools in the paper. Reviewers may still count "closed system" against reproducibility.
- **Venue.** An AI-for-science or agents venue (paper on the method), or a food-science journal for the domain result as a separate short paper.
- **Budget.**
  - E1: 5 runs.
  - E2: about 10 runs.
  - E3: about 9 runs.
  - That is about 24 runs at about 8–11 h each. Running them one after another on this computer would take weeks; running 2–3 at once is shorter but needs more memory. The dollar cost is unknown until E0 records it.

## Order

1. E0 instrumentation, then one blind mushroom run as a pilot to check the rubric and the cost.
2. Choose the E2 datasets and write down their flaws (before any run on them).
3. E1, E3, then E2.
4. E4 outside checks.
5. Write.
