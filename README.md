# FURINA-artifacts

Anonymous artifact for a double-blind submission. It contains every per-item
artifact behind the reported numbers, the prompts that produced them, the
aggregation scripts, and the paper source.

Everything here can be recomputed without re-running a single forward pass:
each table is a deterministic function of the JSONL files in this repository,
and the mapping from table/figure to file is reproduced below.

## Layout

```
paper_data/      aggregated JSON reports used verbatim in the text
ablation/        per-item selection results (one row per question)
a5gen/           per-item generation drafts, gate verdicts, blind judge scores
multi_splits/    split definition and pair counts (seed 42)
prompts/         system prompts for the five agents (A1 profiler, A2 critic, A3 arbiter, A4 writer, A5 examiner)
scripts/         aggregation, figure generation, and training code
figs/            figures exactly as they appear in the paper (PDF, editable SVG)
paper/           LaTeX source and compiled PDF of the submission
router_e2e_output.jsonl, gate_e2e.jsonl   end-to-end routing run
```

`dumps/` (1.1 GB of raw decoder caches) and the source parquet snapshots
(415 MB) are **not** included; they are only needed to re-run inference, not
to verify a number. A DOI-minted archival deposit will be made upon
acceptance.

## Artifact map

| Quantity | File |
|---|---|
| Split sizes and pair counts | `multi_splits/split_summary.json` |
| SO validation accuracies, CIs, McNemar, ECE | `paper_data/stats_suite.json`; per-item files in `ablation/` |
| SO test result | `a5gen/student_combo_test_results.jsonl`; `paper_data/so_val_test_summary.json` |
| CV candidate-size, vote and gold-letter distributions | `paper_data/cv_payloads_report.json` |
| CV accuracies and disagreement subsets | `ablation/student_cv_*.jsonl`; `paper_data/cv_a4only_report.json` |
| 14B replication | `ablation/student_cv14b_*.jsonl` |
| Tau sweep, candidate strata, cost table | `paper_data/robustness_report.json` |
| Generation scores (n=90, n=300) | `ablation/gates.jsonl`; `a5gen/gates_expand300.jsonl` |
| Three-dimensional scores | `a5gen/gates_expand300_d3.jsonl` |
| C2 format control (neutral rendering) | `paper_data/gates_neutral300.jsonl`; `paper_data/neutral_notes_report.json` |
| A4-exp composition and leak audit | `paper_data/expand300_report.json`; `a5gen/records_expand300.jsonl` |
| End-to-end routing | `router_e2e_output.jsonl`, `gate_e2e.jsonl`, `a5gen/gates_challenge450.jsonl`, `paper_data/challenge450_summary.json` |
| Teacher and frontier baselines; A5 audit | `ablation/`; `scripts/_baseline_author_mcnemar.py` |
| Teacher-correctness split | `paper_data/teacher_subset_report.json`; `scripts/teacher_val_trajectories.jsonl` |

## Figures

| Figure | File |
|---|---|
| Figure 1, the Stack Overflow page | `figs/fig01_so.png` |
| Figure 2, corpus distribution | `figs/fig02_corpus.pdf` |
| Figure 3, DualMode overview | `figs/fig03_overview.pdf` |
| Figure 4, judge scores | `figs/fig04_a5_scores.pdf` |
| Figure 5, both branches on 450 questions | `figs/fig05_e2e_grid.pdf` |
| Figure 6, CrossValidated and 14B | `figs/fig06_cv_ablation.pdf` |
| Figure 7, deletion grid on Stack Overflow | `figs/fig07_so_ablation.pdf` |

Every figure is shipped as a vector PDF together with an editable SVG whose text
stays selectable; Figure 1 is a screenshot and is therefore a PNG.

## Reproducing a table

```bash
python scripts/make_mvd_figs.py            # regenerates Figures 2, 3, 5 and 7
python scripts/_challenge450_summary.py    # 2x2 and sign test for Table "routing"
python scripts/_teacher_subset.py          # teacher-correctness split
python scripts/_baseline_author_mcnemar.py # baseline McNemar tests
python scripts/eval_neutral_notes.py       # raw-vs-neutral difference
```

Conventions: accuracies are reported to four decimals and differences in
percentage points to two; differences are computed from per-item booleans,
not from rounded accuracies, so a table can disagree with a rounded column
in the last digit.

## Integrity

`CHECKSUMS.md5` lists MD5 digests of the per-item JSONL files. The submission
quotes the first eight hex characters for the larger files (for example
`9dc99067` for `a5gen/student_combo_test_results.jsonl`); these match the
first eight characters of the digests below.

## What is deliberately absent

- Raw Stack Exchange snapshots and model weights (redistribution terms, see
  Sec. "Reproducibility" of the paper).
- Human ratings: a 200-question, two-annotator set was collected but is
  outside the scope of this submission; the generation results here are
  evaluator-relative.

## License

Code and derived artifacts: CC BY 4.0 (see `LICENSE`). The underlying Stack
Exchange content remains under CC BY-SA 4.0 and is only redistributed here in
derived, aggregated form.
