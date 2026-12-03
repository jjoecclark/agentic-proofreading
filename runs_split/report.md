# Outer-harness report

report_version 4. Run **split_only** (task kinds: split). Best harness: **h004**. Spend of this run in the ledger: **$468.46** (18672 requests).

## Rounds

Score = mean of the per-kind hit rates over the kinds present (merge, split, no-merge, no-split). Test is run every round for the record only: it never decides what is kept and the meta-agent never sees it.

| round | harness | train score | val score | val merge | val split | val no-merge | val no-split | test score | test merge | test split | test no-merge | test no-split | meta $ | probe $ | eval $ | kept | why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | h000 | 2.0% | 0.0% | - | 0/25 (0%) | - | - | 4.0% | - | 1/25 (4%) | - | - | 6.17 | 12.91 | 11.10 | yes | first harness |
| 1 | h001 | 2.0% | 4.0% | - | 1/25 (4%) | - | - | 4.0% | - | 1/25 (4%) | - | - | 3.09 | 15.78 | 15.39 | yes | val +4.0 pp, train +0.0 pp: kept (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 2 | h002 | 4.0% | 12.0% | - | 3/25 (12%) | - | - | 8.0% | - | 2/25 (8%) | - | - | 3.88 | 10.70 | 21.11 | yes | val +8.0 pp, train +2.0 pp: kept (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 3 | h003 | 8.0% | 16.0% | - | 4/25 (16%) | - | - | 12.0% | - | 3/25 (12%) | - | - | 3.95 | 13.21 | 23.18 | yes | val +4.0 pp, train +4.0 pp: kept (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 4 | h004 | 10.0% | 20.0% | - | 5/25 (20%) | - | - | 12.0% | - | 3/25 (12%) | - | - | 21.01 | 19.38 | 43.42 | yes | val +4.0 pp, train +2.0 pp: kept (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 5 | h005 | 8.0% | 8.0% | - | 2/25 (8%) | - | - | 8.0% | - | 2/25 (8%) | - | - | 13.83 | 19.31 | 52.18 | no | val -12.0 pp, train -2.0 pp: rejected (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 6 | h006 | 16.0% | 16.0% | - | 4/25 (16%) | - | - | 12.0% | - | 3/25 (12%) | - | - | 5.69 | 19.21 | 52.20 | no | val -4.0 pp, train +6.0 pp: rejected (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
| 7 | h007 | 10.0% | 16.0% | - | 4/25 (16%) | - | - | 4.0% | - | 1/25 (4%) | - | - | 7.86 | 18.92 | 51.63 | no | val -4.0 pp, train +0.0 pp: rejected (keep if val >= +0.5 with train >= 0, or train >= +2 with val >= 0) |
