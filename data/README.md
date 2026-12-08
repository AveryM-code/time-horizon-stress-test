# Data: source, license and attribution
Every file under `data/metr/` was published by **[METR](https://metr.org)** (Model Evaluation & Threat Research). This project redistributes the files under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## A fixed copy
These files are final, so the project keeps one fixed copy of them:
- METR's `eval-analysis-public` repository, which holds the run-level data, has had no commits since 2026-03-06.
- On 2026-09-08, METR marked its [time-horizons page](https://metr.org/time-horizons/), which holds the per-task counts and published estimates, as "no longer actively updated".

METR's later measurements, published on 2026-11-20 in [a separate update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), use a different setup and task suite, and are not part of this data; see the main [README](../README.md#newer-measurements-are-not-included).

## Sources
| File in `data/metr/` | Published by METR at |
|---|---|
| `time-horizon-1-1/runs.jsonl.gz` | [`reports/time-horizon-1-1/data/raw/runs.jsonl`](https://github.com/METR/eval-analysis-public/tree/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw) in [METR/eval-analysis-public](https://github.com/METR/eval-analysis-public) |
| `time-horizon-1-0/runs.jsonl.gz` | [`reports/time-horizon-1-0/data/raw/runs.jsonl`](https://github.com/METR/eval-analysis-public/tree/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-0/data/raw) in the same repository |
| `release_dates.yaml` | [`data/external/release_dates.yaml`](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/data/external/release_dates.yaml) in the same repository |
| `task_results_1_1.yaml` | <https://metr.org/assets/task_results_1_1.yaml>, linked from <https://metr.org/time-horizons/> |
| `benchmark_results_1_1.yaml` | <https://metr.org/assets/benchmark_results_1_1.yaml>, linked as "raw data" from <https://metr.org/time-horizons/> |

The run files hold one row per attempt by each model at each task, for models released up to 2026-02-05. `task_results_1_1.yaml` holds each model's number of successes and runs on each Time Horizon 1.1 task. It covers the same models plus three that METR added to its page after the run data was last updated: Gemini 3.1 Pro (released 2026-02-19), GPT-5.4 (2026-03-05) and Claude Mythos Preview (early) (2026-04-07). For every model in both files, the counts match the run data exactly (checked by the test suite). `benchmark_results_1_1.yaml` holds METR's own estimates, which the dashboard uses only to check its re-implementation.

`MANIFEST.json` records the exact URL of each file, the Git commit the run data was taken from, when each file was retrieved, and the SHA-256 checksum of each file as downloaded.

## License
METR's [time-horizons page](https://metr.org/time-horizons/) states: "The data and plots on this page are licensed under CC BY 4.0. Please attribute to METR." This covers `task_results_1_1.yaml` and `benchmark_results_1_1.yaml`, which are linked from that page. The `eval-analysis-public` repository, which holds the run-level data, does not itself include a LICENSE file. This project treats that data as covered by the same CC BY 4.0 terms, since it is the data behind the same published results, and attributes it to METR accordingly.

## Changes made
- The two `runs.jsonl` files are stored gzip-compressed. Their contents are otherwise byte-for-byte identical to METR's originals (the checksums in `MANIFEST.json` are of the uncompressed files).
- No other file is modified.
- When loading, the dashboard expands the per-task counts of the three models above into one row per run (successes first), takes each task's family and source from the run data, and adds the runs to the Time Horizon 1.1 data. Only the counts affect the fit, so the order of the expanded runs does not matter.
- Every figure the dashboard shows is recomputed from these files by this project's own code, so it may differ from METR's published figures. This project is independent and is not affiliated with or endorsed by METR.

## Citation
If you use these data, please cite METR (these entries are copied from METR's repository README, its Time Horizon 1.1 post, and its time-horizons page):

```bibtex
@article{metr2025horizon,
  title={Measuring AI Ability to Complete Long Tasks},
  author={METR},
  journal={arXiv preprint arXiv:2503.14499},
  year={2025}
}

@misc{metr-2026-time-horizon-1-1,
  title        = {Time Horizon 1.1},
  author       = {METR},
  howpublished = {\url{https://metr.org/blog/2026-01-29-time-horizon-1-1/}},
  year         = {2026}
}

@misc{metr-2026-time-horizons,
  title        = {Task-Completion Time Horizons of Frontier AI Models},
  author       = {METR},
  howpublished = {\url{https://metr.org/time-horizons/}},
  year         = {2026},
  month        = {09}
}
```
