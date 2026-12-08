# Stress-testing METR's time-horizon trend 

**Live dashboard:** _https://metr-th1-stress-test.streamlit.app/_

[METR](https://metr.org) measures how long a task an AI agent can complete, in terms of how long the task takes a skilled human, and finds that this **time horizon** has doubled about every 7 months since 2019 ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)). The finding is widely cited in AI forecasting and policy discussions. It also rests on a chain of analysis choices: which models to fit, from what date, at what success rate, with which tasks and weights.

This interactive dashboard re-implements METR's analysis from scratch, using the run-level data and per-task counts METR has published, and lets you change each of those choices to see how much the doubling time moves.

## What it shows 
With METR's final Time Horizon 1.1 data, which covers models released up to April 2026:

- **The re-implementation matches METR's published numbers.** With METR's choices, it gives doubling times of 187.8 days (2019 onward) and 128.7 days (2023 onward), the same as METR's published 187.8 and 128.7. For all 26 models in METR's published table, each 50% horizon agrees with METR's to within 0.2%.
- **The start date matters most.** The doubling time is about 6.2 months for a trend from 2019, 4.2 months from 2023 and 3.4 months from 2024. Recent progress has been faster than the long-run average.
- **The success threshold matters little.** Defining the horizon at anywhere from 10% to 90% success moves the doubling time only between about 6.1 and 6.7 months.
- **Across 144 combinations of reasonable choices**, the median doubling time is 4.2 months, and the middle 80% of results fall between 3.3 and 6.2 months. METR's headline specification sits at the slow end of that range.

The data is a fixed copy (see [Data and attribution](#data-and-attribution)), so these numbers do not change over time.

## Features 
| Section | What you can do |
|---|---|
| **Trend** | See each model's horizon (with bootstrap intervals) and the fitted trend, read off the doubling time and its confidence interval, and see when the trend line would reach a one-day, one-week or one-month horizon. |
| **Sensitivity** | Vary one choice at a time: the trend's start date, the success rate that defines the horizon, and which single model is excluded. |
| **Specification curve** | Run all 144 combinations of six choices at once and see the whole distribution of doubling times, with METR's headline specification marked. |
| **Model fits** | Inspect any model's fitted success curve against its observed success rates, to judge how well the logistic model fits. |
| **About and data** | Read the method, check the re-implementation against METR's published numbers, and see the limitations, METR's newer (not comparable) measurements, and the data's provenance, checksums and license. |

The sidebar switches between sections and controls every choice: task suite, whether to add older models from the previous suite, success threshold, run weighting, task sources, trend window, frontier-only fitting, the 16-hour reliability cutoff, models to exclude, and the bootstrap settings.

## Method 
1. **Per-model curves:** For each model, a weighted logistic regression of success on log2(human task minutes), with METR's light L2 penalty, solved by Newton's method in NumPy (`horizonModel.py`). The time horizon is the task length at which the curve crosses the chosen success rate.
2. **Uncertainty:** METR's hierarchical bootstrap: resample task families, then tasks within them, then runs within each task. The run-level step is drawn as a binomial count of successes per task, which has the same distribution as resampling runs one at a time but lets all 1,000 resamples be fit at once in a few seconds.
3. **Trend:** A least-squares line through log(horizon) against release date, fit to the models that set a record when released (METR's rule). The doubling time is ln(2) / slope, and its interval is derived from refitting the line to every bootstrap sample (`trendModel.py`).

The test suite checks the math on synthetic data, and also checks that the code reproduces METR's published run weights, per-model horizons and doubling times from the real data.

## Run it locally
```bash 
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt 
streamlit run app.py
```

Run the tests with `pytest`.

## Project layout 
```
app.py              Streamlit dashboard (layout, sidebar, sections)
horizonModel.py     Logistic fits and the hierarchical bootstrap
trendModel.py       Frontier rule, trend fit, doubling times, sensitivity sweeps
charts.py           Plotly figures and formatting helpers
dataLoader.py       Loads the fixed copy of METR's data
data/
  README.md         Data sources, license and attribution
  metr/             METR's files, with a MANIFEST.json of sources and checksums 
tests/              pytest suite 
```

## Limitations 
- **The data stops in April 2026.** METR stopped updating its Time Horizon 1.1 results on September 8, 2026. The newest model here is Claude Mythos Preview (early), released April 7, 2026.
- **Three models are measured from summary counts.** For Gemini 3.1 Pro, GPT-5.4 and Claude Mythos Preview (early), METR published each task's number of successes and runs, but not the runs themselves. Those counts determine the fit exactly, and the dashboard reproduces METR's horizons for all three, but details of individual runs cannot be checked.
- **The agent scaffold changes between models.** METR chooses a scaffold for each model.
 GPT-5.4 was run with METR's ReAct agent, where the OpenAI models from o1 to GPT-5.3-Codex used Triframe; Gemini 3.1 Pro was run with Triframe, where Gemini 3 Pro used ReAct.
- **Long horizons rest on few tasks, most with estimated times.** Only 31 of the 228 Time Horizon 1.1 tasks take humans 8 hours or more, and 26 of those have human times estimated by METR rather than measured. The longest task is 30 hours. METR states that measurements above 16 hours are unreliable, so Claude Mythos Preview (early), at 17 hours, is left out of the trend by default.
- **A narrow kind of work.** The tasks are self-contained and scored automatically, mostly in software engineering, machine learning and cybersecurity.
- **A re-analysis only.** This dashboard does not re-run any models or tasks, so it inherits every limit of METR's task suites, human baselines and agent scaffolds. The "if the trend continued" dates are straight-line extrapolations, not forecasts.

## Newer measurements are not included 
On November 20, 2026, METR published [an update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) that measures models released up to September 2026. It is not included here, because it was measured differently: every model was rerun with a single ReAct-style scaffold at "xhigh" or higher reasoning effort, on a 222-task version of Time Horizon 1.1 and on new, harder task suites. Measured this way, the same models score far higher (GPT-5.4's 50% horizon is about 1,190 minutes, against the 342 used here), and ten models, from Claude Opus 4.6 to Claude Opus 5.5, are beyond the old suite's longest task. The update's headline doubling time of about 3.6 months is fit to Time Horizon 1.1 combined with the new TH2 suite, so it is a different quantity from the doubling times here. Its data appears only in its charts, with no license stated, so it is cited rather than reused.

## Data and attribution 
All data is from **METR** and is used under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Run-level data and release dates are taken from [METR/eval-analysis-public](https://github.com/METR/eval-analysis-public)
(commit `52cb829`, March 6, 2026). Per-task counts, the only source for the three models above, and METR's published estimates, used only for validation, are taken from [metr.org/time-horizons](https://metr.org/time-horizons/) (last updated September 8, 2026).
METR no longer updates either source, so the project keeps one fixed copy of the files in [`data/metr/`](data/metr/). See [`data/README.md`](data/README.md) for exact sources, the changes made, and how to cite METR. This project is independent and is not affiliated with or endorsed by METR.

The code is released under the MIT License (see [`LICENSE`](LICENSE)).
