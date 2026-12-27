# Third Shift

**Cut the Rework 2 · Round 2 · Filippo Gombac**

One open model handles all eight jobs, reviews drafts and updates decisions through six months of changes. It scored **87.77/90** on the four public practice companies. The [entry](submission/full/) covers all 18 Round 2 companies, including the corrected O09 file. It runs locally on a CPU using the Python standard library.

**[Open the interactive scorecard](https://filobayesian.github.io/cut-the-rework-third-shift/)** · [Submitted commit 072573c](https://github.com/filobayesian/cut-the-rework-third-shift/tree/072573c86470b00d6fc4778e51fa81739cb4114a) · [One-page write-up](WRITEUP.md) · [Benchmarks](reports/BENCHMARKS.md) · [Submission](submission/) · [Run declaration](run.json) · [Audit](reports/audit.json)

## What happens when a company renames the work?

In a [practice test](https://filobayesian.github.io/cut-the-rework-third-shift/#example), a checklist says “authenticate the authorisation form” and a log says “cross-check recorded permission”. My Round A model, Second Shift, missed all four versions of the consent check after the rewrite. Third Shift linked all four and kept a person responsible. It uses repeated links between checklists and logs, plus evidence from earlier approvals.

[![Scorecard showing both models before and after the rewrite, with job scores for the selected row](reports/preview.png)](https://filobayesian.github.io/cut-the-rework-third-shift/)

Select either row in the [scorecard](https://filobayesian.github.io/cut-the-rework-third-shift/#comparison) to see its job scores. Choose **Hold out an industry** for the industry comparison or **More tests** for other wording and context changes.

[Download for offline use](https://github.com/filobayesian/cut-the-rework-third-shift/raw/refs/heads/main/docs/index.html) · [View the HTML](docs/index.html) · [Inspect the consent check](reports/example.json)

## The result

The biggest improvement came when the words changed and the underlying work stayed the same. On the original practice set, the two releases are within one hundredth of a point. On a synthetic combined rewrite, Third Shift keeps its original score and beats the frozen Round A release on **all eight jobs and draft review under both scorers**.

| Evaluation | Paired companies | Second Shift | Third Shift |
| --- | ---: | ---: | ---: |
| Unchanged practice | 4 | 87.76 | **87.77** |
| Practice with one set of rewritten instructions | 4 | 76.73 | **87.77** |
| Practice with new terms for eight actions and nine objects | 4 | 56.53 | **87.77** |
| Practice with the combined rewrite | 4 | 36.50 | **87.77** |
| Hold out one company at a time | 14 | 88.11 | **88.11** |
| Hold out one industry at a time | 14 | 88.12 | **88.12** |
| Same industry folds with synthetic energy wording | 14 | 85.66 | **88.12** |
| Same industry folds with synthetic education wording | 14 | 85.65 | **88.12** |
| Same industry folds with synthetic freight wording | 14 | 85.93 | **88.12** |
| Same industry folds with the combined rewrite | 14 | 38.03 | **88.12** |
| Same industry folds with anonymous task codes | 14 | 24.20 | **87.87** |
| Anonymous codes without company context | 14 | 19.44 | **62.12** |

These are public chain scores out of 90 using the official graded weights. Each row uses the same inputs for both versions. The organisers also average in job-alone companies, measure cost on their hardware and rerun leading entries on four sealed companies. Their scores are unknown.

The combined rewrite changes instructions, activity and object aliases, legal wording, staffing notes, monthly messages, process names and role titles. The anonymous test assigns a different opaque token to each action and object spelling in each company, and replaces instructions with procedure numbers. The [test transformations](experiments/scenarios.py) are separate from the model. These scenarios reuse the same synthetic records, so the scores describe robustness to these particular changes.

## A check the first version failed

I froze the predictor before writing [two further tests](experiments/sector.py). Both mix familiar and unfamiliar terms, with vocabulary from energy in one and education in the other. The tests change 67% of public task titles in the industry folds. Third Shift initially scored 87.99 on each and reached 88.12 after the fixes below. A field-by-field check rejects edits to identifiers, permissions, numeric data, approval history or answer keys.

In each practice rewrite, the first reader dropped a required access check. Two legal clauses looked similar because they contained the same placeholders for the law, task and process. The reader incorrectly inferred who had to decide. That affected the reset and removed agent assignments, putting Job 5 behind Second Shift.

The [corrected reader](shift/reading.py) requires direct evidence before inferring a human-only decision and recognises inflected authority terms. In the absence of that evidence it retains the check. The education test exposed a second problem. A process called “Withdrawal” obscured the longer object “withdrawal risk index” in notes and rules. [Name matching](shift/lexicon.py) now protects that longer phrase.

The fitted parameters are unchanged. Across the two rewrites of 18 public companies, the complete predictions matched the original wording **36 times out of 36**, up from **25** with the first reader. This preserves mistakes as well as correct decisions. The [comparison](reports/BENCHMARKS.md#a-new-wording-test-exposed-a-lost-control) shows the first result alongside the corrections. The evaluation separately reconstructs [the first reader](experiments/archive/reading.py.txt), checks its [source manifest](experiments/sector_lock.sha256) and verifies all 36 original [prediction hashes](experiments/archive/sector_digests.json). Only those first results were blind to the new wording.

## What happened on another industry vocabulary

I [froze the corrected reader](experiments/freight_lock.sha256) before writing a [freight wording test](experiments/freight.py). This time I changed one of three spellings for every object and two of four spellings for every action. In the industry folds the frozen reader scored **87.54** to Second Shift’s **85.93** with full context and **77.40** to **76.59** with human context alone. Every company improved over Round A, but the full model still lost 0.58 points compared with its original wording.

Two ambiguities mattered. An activity involving “considering” something could make a genuine complaint sound hypothetical. A requirement for a personal signature sometimes preserved the task without reserving the decision to a person. In public company T10, that changed the first project in the plan.

The revision now looks for speculation outside a task or process name and distinguishes an explicit personal signature duty from a waiver or a mention of personal data. On the [informed retest](reports/BENCHMARKS.md#a-second-freeze-before-the-freight-test), the industry score returned to **88.12** and simulated compliance rose from **99.2% to 100%** with full context. Human context alone reached **78.37**, with **50.7%** simulated compliance. All 36 [earlier freight predictions](experiments/archive/freight_digests.json) are replayed and checked. These are repeated public companies, so the first results carry more weight as evidence about unfamiliar wording.

## What is new in Third Shift

This builds on my published [Second Shift entry](https://github.com/filobayesian/cut-the-rework-second-shift/tree/42189c7fa291b0ba3045138340df8cd524636ef6). The [frozen reference](reference/README.md) includes the original model and trainer with a 20-file checksum manifest. It is used only for evaluation. Both versions use the public vocabulary and initial policy defaults from the WORK-SELF starter kit. [NOTICE](NOTICE) includes the source credits and licence terms.

| Job | How the model makes the decision |
| --- | --- |
| 1 · Scan | [Align](shift/alignment.py) repeated checklist and log labels within one company. Use unambiguous links first, reject conflicting known meanings and infer [log columns](shift/lexicon.py) from their values. |
| 2 · Find hotspots | [Estimate sponsor preferences](shift/hotspots.py) from signed priorities. Separate genuine staff reports of delays from speculation and retain compatible volume and error-rate pairs. |
| 3 · Unify and sort | A [fitted reader](shift/reading.py) learns how strongly past decisions identify instruction types. It uses supervision, repeated forms and character similarity for unfamiliar wording. It distinguishes legal duties, protected controls and ordinary local preferences. |
| 4 · Work contracts | Reuse the fitted policy trees and separate reviewers from performers. For work seen only in notes, [compare plausible contracts](shift/uncertainty.py) and retain the strongest supported evidence and deadline requirements. |
| 5 · Agent slots | Infer missing skills and data domains from allowed decisions and [behavioural signals](shift/behaviour.py). Check reliability and read access. [Screen private content](shift/context.py) before selecting guides and reviewer instructions. |
| 6 · Staffing | Apply the [eligibility gates and team ranker](shift/staff.py). Resolve capacity corrections despite unrelated dates, ticket numbers and counts. Keep multiple possible department preferences when the history is inconclusive. |
| 7 · Plan | [Schedule](shift/plan.py) eligible work within monthly limits. [Condition the forecast](shift/workload.py) on observed rework and signed volume evidence without relaxing the contracts. |
| 8 · Manage change | Interpret [monthly notices](shift/events.py) in sequence, recompute affected decisions and issue stop calls. Updated wording support covers role changes, staffing, system retirements and surges. |
| Draft review | [Second Look](shift/review.py) evaluates proposals directly from the company evidence. It does not read submitted files. On practice it matched 678 of 680 verdicts and every required correction. |

## Run it

Use Python 3.10 or later. No package installation, network access, API key, model download or GPU is needed once the kit is local. Run the commands from this folder. The competition files themselves are distributed by WORK-SELF.

For a **fresh rebuild**, place the eight official ZIP files from the [pinned Round 2 kit](https://github.com/wolfmagdelinic-creator/cut-the-rework-kit/tree/fba3abfc8be8895f89d1fd5b4d5e6eac15857de6/round-2) together. The following command checks [all eight hashes](kit.sha256) before extraction and verifies that the correction sequences are contiguous. It fits the model, runs the tests, generates every prediction, performs the paired comparisons and checks the deterministic reports and submission against this release.

```sh
python3 -B -S rebuild.py --kit /path/to/round-2 --out fresh-build --check --workers 4
```

For an **already extracted kit**, let `KIT` point to the folder containing `data/`, `ctr2/` and `baselines/`. Choose a separate empty destination for each prediction run.

```sh
export KIT=/path/to/extracted/round-2
python3 -B -S run.py --data "$KIT/data/open_round" --out predictions --arm full
python3 -B -S export.py --data "$KIT/data/open_round" --out fresh-release
python3 -B -S audit.py --kit "$KIT" --root fresh-release --replay
```

To inspect one practice company and independently review its drafts, run the following.

```sh
python3 -B -S run.py --data "$KIT/data/dev/D01" --out example-output --workers 1
python3 -B -S review.py --data "$KIT/data/dev/D01" --out example-review --explain
PYTHONPATH="$KIT" python3 -B -S -m ctr2.score --company "$KIT/data/dev/D01" --sub example-output
```

For focused checks, run the following commands separately. The quick comparison covers a smaller set of changes on practice. Omit `--splits dev --fast` for all paired comparisons.

```sh
ROUND_2_KIT="$KIT" python3 -B -S -m unittest discover -s tests
python3 -B -S train.py --kit "$KIT" --out refitted.json
python3 -B -S compare.py --kit "$KIT" --out fresh-comparison --splits dev --fast
python3 -B -S history_check.py --kit "$KIT" --out fresh-history.json
python3 -B -S audit.py --kit "$KIT" --root . --replay
python3 -B -S isolation.py --kit "$KIT" --root . --out fresh-isolation.json
python3 -B -S package.py --out ../Third-Shift-copy.zip
```

## What the evidence supports

- **Fair comparison.** [The harness](compare.py) verifies the original release, refits both versions and removes answer directories from prediction inputs. Each industry fold omits both companies in the target industry. Each company fold omits just that company. The vocabulary and manually written rules are shared across folds. All-training fits must reproduce both shipped models byte for byte.
- **Two scorers.** On original practice the graded Job 7 score rises from 98.39 to 98.43 while strict stays at 100. No job wins on both scorers in that setting. Supplying earlier approved answers raises standalone practice Job 4 from 98.69 to 98.72 graded and from 97.71 to 97.78 strict. The [results](reports/comparison.json) separate these proxies from full chains.
- **Robustness and failures.** The harness attempted 1,296 predictions across 87 settings with 44 fits. Third Shift finished 648 of 648. The frozen Round A model completed 646. It failed on T05 and T12 in the separate combined prose and shuffled-column test. The report excludes those two pairs from that comparison and gives the Third Shift result on all 14 separately. Both models completed the combined rewrite reported above.
- **Controls.** In the combined rewrite across industry folds, Second Shift dropped 120 required controls. Third Shift lost none and leaked no private items. On original practice, [prioritising exact approvals alone](reports/ablations.json) would raise the total from 87.77 to 87.82 but reduce simulated compliance from 100% to 96.6%. The shipped model protects evidence and escalation requirements.
- **Unseen industries.** [Four-fold historical checks](reports/history.json) held out entire past processes and requests, removing supplied earlier jobs, corrections, sponsor examples, drafts and events. Across the 12 energy and education companies, the models tied on every aggregate, including 1,170 of 1,231 contracts and 79 of 96 staffing plans. Past decisions cover Jobs 1–6 only. This check provides no evidence of an improvement on the live answers.
- **Remaining uncertainty.** In practice only 7 of 25 departments had a uniquely identifiable staffing preference. Third Shift recovered all 88 teams that the plausible policies agreed on, and 16 of the 32 disputed teams. [Individual results](reports/companies.json) include regressions as well as improvements.
- **Title coverage.** Of 44,597 Round 2 checklist rows, 38,321 (85.9%) had a complete title absent from training. In 29,635 rows (66.5%), at least one action or object spelling was outside the initial vocabulary. [Both readers mapped every row to the same action and object](reports/wording.json). Mapping coverage does not measure correctness.
- **Competition inputs.** Four companies run the full chain. The other fourteen each have a single scored job with approved upstream inputs. All eighteen get draft verdicts. The [paired output comparison](reports/timing.json) found changes to 15 contract entries, three plans and one draft decision. Their correctness is unknown. No live answers or hand labels were used.

## Reproducibility and cost

[Submission](submission/) contains the three required arms `full`, `off` and `untrained`, the human-only and card-off arms, five correction prefixes and five independent repeats. Full context adds 14.20 practice points over `off` and 12.89 over `untrained`.

This structured predictor has no prompt interface. The untrained run uses job identifiers, output schemas and [public defaults](shift/initial.py) with company records, the card, human context and any required earlier jobs. It loads no fitted model and uses no past decision examples or tools. This is the interpretation recorded in [run.json](run.json). For an equal-input comparison, `dev/omit_examples/untrained` also removes examples from Second Shift.

The [release audit](reports/audit.json) verified 270 company folders and 3,660 files, replayed 180 runs and confirmed identical outputs with one worker, multiple workers and five distinct repeat seeds. In a separate [file access check](isolation.py), I renamed the input directories and copied only the inference code and allowed files to a temporary directory. I left out the fitted model for the untrained arm. [All 180 results](reports/isolation.json) matched byte for byte.

I verified the model fit, ran 106 tests and compared all prediction files on CPython 3.10.20, 3.11.9, 3.12.7 and 3.13.0. The published evaluator reports use 3.11.9. Use that version to reproduce the same report bytes.

On a local arm64 Mac, [four alternating serial comparisons](reports/timing.json) gave median times of **153 ms per company** for Second Shift and **161 ms** for Third Shift. The separate [submission measurement](cost.json) uses up to six workers. The model uses zero language-model tokens and zero training GPU hours. Operating-simulator token counts measure a different quantity.

The [published scorecard](docs/index.html) is an exact copy of the [offline report](reports/scorecard.html). After regenerating the report, copy it to `docs/index.html` before packaging. The packager checks that both files match.

Third Shift is released under [Apache 2.0](LICENSE) with the included [third-party notices](NOTICE). The official archives and answer directories are excluded from the package.

