# Streamlit dashboard: stress-testing METR's time-horizon trend.
#
# METR reports that the length of tasks AI agents can complete (measured in how long
# the tasks take skilled humans) has doubled roughly every 7 months. This dashboard
# re-implements METR's analysis from its public data and lets the reader change each
# analysis choice, to see how much the doubling time depends on it.
#
# Run locally with:  streamlit run app.py

import datetime
import itertools
import warnings

import numpy as np
import pandas as pd
import streamlit as st

import charts
import dataLoader
import horizonModel
import trendModel

st.set_page_config(page_title="Stress-testing METR's time-horizon trend", layout="wide")

# The few rules the theme in .streamlit/config.toml cannot express: ruled, uppercase
# headings in the manner of a printed archive
st.markdown("""<style>
h1 {text-align: center; text-transform: uppercase; letter-spacing: 2px; border-bottom: 3px double #4a453e;}
h2, h3 {border-bottom: 1px solid #4a453e;}
[data-testid="stSidebar"] h2 {text-transform: uppercase; border-bottom-width: 2px;}
</style>""", unsafe_allow_html=True)

TODAY = datetime.date.today()
EARLIEST = datetime.date(2019, 1, 1)
METR_HEADLINE_MONTHS = 7
SECTIONS = ["Trend", "Sensitivity", "Specification curve", "Model fits", "About and data"]
TASK_SOURCES = ["HCAST", "RE-Bench", "SWAA"]
TASK_SOURCE_HELP = ("HCAST: 1 minute to 30 hours of software, ML, cybersecurity and reasoning work. "
                    "RE-Bench: about 8-hour AI research-engineering tasks. "
                    "SWAA: very short (1-40 second) software actions, mainly to anchor the curves of early models.")

# METR's headline specification, as published for Time Horizon 1.1 on
# https://metr.org/time-horizons/ (these are also the sidebar's defaults)
DEFAULTS = {
    "suite": "TH1.1",
    "stitch": True,
    "successPercent": 50,
    "weighting": "invsqrt",
    "sources": TASK_SOURCES,
    "window": (EARLIEST, TODAY),
    "frontierOnly": True,
    "dropUnreliable": True,
    "exclude": [],
    "bootstrapCount": 1000,
    "confidencePercent": 95,
    "seed": 0,
}

# Number of bootstrap samples for each of the many fits behind the specification curve
SPEC_CURVE_BOOTSTRAP = 200

# Fewest models a trend may rest on in the start-date sweep; trends through two or
# three points swing wildly and say little
SWEEP_MIN_MODELS = 5

# Choices varied in the specification curve
# Column: Name of the column holding the choice; Label: Its description; Options: Its values
SPEC_DIMENSIONS = [
    ("suite", "Task suite", ["TH1.1 + early TH1.0", "TH1.0"]),
    ("weighting", "Weighting", ["Diversity", "Per task", "Per run"]),
    ("threshold", "Success rate", ["50%", "80%"]),
    ("start", "Window start", ["2019", "2023", "2024"]),
    ("modelSet", "Models", ["Frontier only", "All"]),
    ("tasks", "Tasks", ["All sources", "No SWAA"]),
]
SPEC_WEIGHTINGS = {"Diversity": "invsqrt", "Per task": "equal", "Per run": "none"}
HEADLINE_SPEC = ("TH1.1 + early TH1.0", "Diversity", "50%", "2019", "Frontier only", "All sources")

# The models METR published only as per-task counts, as a phrase for captions
# (ex. "Gemini 3.1 Pro, GPT-5.4 and Claude Mythos Preview (early)")
COUNT_ONLY_NAMES = " and ".join([", ".join(list(dataLoader.COUNT_ONLY_MODEL_IDS)[:-1]),
                                 list(dataLoader.COUNT_ONLY_MODEL_IDS)[-1]])

# METR's newer measurements, made with a different setup and not included here
NOVEMBER_UPDATE_URL = "https://metr.org/blog/2026-11-20-q4-2026-capability-update/"


# ---------- Cached data and model fits ----------

@st.cache_data(show_spinner=False)
def getData():
    (published, publishedDoubling) = dataLoader.loadPublishedResults()
    return dataLoader.loadManifest(), dataLoader.loadReleaseDates(), published, publishedDoubling


@st.cache_resource(show_spinner=False)
def getSuite(suite, sources):
    return horizonModel.TaskSuite(dataLoader.loadRuns(suite), list(sources))


@st.cache_data(show_spinner=False, max_entries=64)
def getFits(suite, sources, weighting, bootstrapCount, seed):
    return getSuite(suite, sources).fit(weighting, bootstrapCount, seed)


# Returns the agents from the TH1.0 suite that were released before any agent in
# TH1.1. METR adds these (GPT-2, GPT-3 and GPT-3.5) to its TH1.1 trend, since they
# were never re-run on the newer suite.
def earlyAgents(releaseDates, sources):
    firstNew = min(releaseDates[a] for a in getSuite("TH1.1", sources).agents)
    return [a for a in getSuite("TH1.0", sources).agents if releaseDates[a] < firstNew]


# Returns (fits, stitched agents) for one specification. When stitching, the TH1.0
# fits use a different seed, so the two suites are resampled independently.
def getSpecFits(releaseDates, suite, stitch, sources, weighting, bootstrapCount, seed):
    fits = getFits(suite, sources, weighting, bootstrapCount, seed)
    if suite != "TH1.1" or not stitch:
        return fits, []
    stitched = earlyAgents(releaseDates, sources)
    older = getFits("TH1.0", sources, weighting, bootstrapCount, seed + 1)
    return fits.combinedWith(older, stitched), stitched


def dayOf(date):
    return trendModel.toDays([pd.Timestamp(date)])[0]


# Formats a day number as a month (ex. "Mar 2027"). A trend that never rises never
# reaches a milestone, and dates past 2200 are not shown exactly, since the
# extrapolation means nothing there (and pandas cannot represent dates past 2262).
def monthOf(day):
    if not np.isfinite(day):
        return "never (trend not rising)"
    if day > dayOf("2200-01-01"):
        return "after 2200"
    return f"{trendModel.fromDays([day])[0]:%b %Y}"


# Returns the (low, high) bounds of a confidence interval for each column of
# bootstrap estimates, ignoring resamples with no estimate. Columns with no
# estimates at all (ex. a model with no defined horizon) get NaN bounds.
def intervalBounds(bootstrapValues, confidencePercent):
    tail = 50 * (1 - confidencePercent / 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(bootstrapValues, [tail, 100 - tail], axis=0)


# Formats rows of values as a Markdown table under the given headings
def markdownTable(headings, rows):
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def showChart(fig):
    st.plotly_chart(fig, config={"displaylogo": False})


# Computes the doubling time for each combination of SPEC_DIMENSIONS
@st.cache_data(show_spinner=False)
def specificationCurve(endDate):
    releaseDates = getData()[1]
    rows = []
    for (suiteChoice, weightingChoice, tasksChoice) in itertools.product(
            SPEC_DIMENSIONS[0][2], SPEC_DIMENSIONS[1][2], SPEC_DIMENSIONS[5][2]):
        sources = tuple(s for s in TASK_SOURCES if tasksChoice == "All sources" or s != "SWAA")
        suite = "TH1.0" if suiteChoice == "TH1.0" else "TH1.1"
        (fits, unused) = getSpecFits(releaseDates, suite, True, sources,
                                     SPEC_WEIGHTINGS[weightingChoice], SPEC_CURVE_BOOTSTRAP, 0)
        days = trendModel.toDays([releaseDates[a] for a in fits.agents])
        for thresholdChoice in SPEC_DIMENSIONS[2][2]:
            (horizons, bootstrapHorizons) = fits.horizons(int(thresholdChoice.rstrip("%")) / 100)
            for (startChoice, modelsChoice) in itertools.product(SPEC_DIMENSIONS[3][2], SPEC_DIMENSIONS[4][2]):
                trend = trendModel.fitTrend(fits.agents, days, horizons, bootstrapHorizons,
                                            startDay=dayOf(startChoice + "-01-01"), endDay=dayOf(endDate) + 1,
                                            frontierOnly=modelsChoice == "Frontier only",
                                            maxMinutes=trendModel.RELIABLE_MAX_MINUTES)
                rows.append({"suite": suiteChoice, "weighting": weightingChoice, "threshold": thresholdChoice,
                             "start": startChoice, "modelSet": modelsChoice, "tasks": tasksChoice,
                             **trendModel.summarize(trend)})
    return pd.DataFrame(rows)


# Returns the sidebar's choices as a specification-curve key, or None if they
# are not one of the combinations the curve covers
def currentSpecKey(settings):
    starts = {datetime.date(int(y), 1, 1): y for y in SPEC_DIMENSIONS[3][2]}
    sources = set(settings["sources"])
    if (settings["window"][0] not in starts or settings["successPercent"] not in (50, 80) or settings["exclude"]
            or not settings["dropUnreliable"] or settings["window"][1] != TODAY or (settings["suite"] == "TH1.1" and not settings["stitch"])
            or sources not in ({"HCAST", "RE-Bench", "SWAA"}, {"HCAST", "RE-Bench"})):
        return None
    weighting = {v: k for (k, v) in SPEC_WEIGHTINGS.items()}[settings["weighting"]]
    return ("TH1.0" if settings["suite"] == "TH1.0" else "TH1.1 + early TH1.0", weighting, f"{settings['successPercent']}%",
            starts[settings["window"][0]], "Frontier only" if settings["frontierOnly"] else "All",
            "All sources" if "SWAA" in sources else "No SWAA")


# ---------- Sidebar ----------

def resetToHeadline():
    for (key, value) in DEFAULTS.items():
        st.session_state[key] = value


# Draws the sidebar and returns (chosen section, dict of analysis choices)
def sidebar(releaseDates):
    for (key, value) in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    bar = st.sidebar
    bar.header("Sections")
    section = bar.radio("Section", SECTIONS, key="section", label_visibility="collapsed")

    bar.header("Analysis choices")
    bar.button("Reset to METR's choices", on_click=resetToHeadline)
    bar.radio("Task suite", list(dataLoader.SUITES), key="suite", format_func=lambda s: dataLoader.SUITES[s]["label"],
              help="METR rebuilt its task suite in January 2026 (TH1.1), adding longer tasks. "
                   "TH1.0 is the suite behind the original 2025 paper.")
    bar.checkbox("Add GPT-2, GPT-3 and GPT-3.5 from TH1.0", key="stitch", disabled=st.session_state["suite"] != "TH1.1",
                 help="These models were never re-run on TH1.1, so METR uses their TH1.0 estimates "
                      "to extend the TH1.1 trend back to 2019.")
    bar.slider("Success rate defining the horizon", 10, 90, step=5, key="successPercent", format="%d%%",
               help="METR's headline uses 50%: the task length at which the model succeeds half the time.")
    bar.radio("How runs are weighted", list(horizonModel.WEIGHTINGS), key="weighting",
              format_func=horizonModel.WEIGHTINGS.get,
              help="METR down-weights large families of similar tasks (by 1/sqrt of family size).")
    bar.multiselect("Task sources", TASK_SOURCES, key="sources", help=TASK_SOURCE_HELP)
    bar.slider("Release-date window", min_value=EARLIEST, max_value=TODAY, key="window", format="MMM YYYY",
               help="Only models released in this window are used to fit the trend.")
    bar.checkbox("Fit only frontier models", key="frontierOnly",
                 help="METR fits its trend only to models that set a new record when released.")
    bar.checkbox("Exclude horizons over 16 hours", key="dropUnreliable",
                 help="METR says measurements above 16 hours are unreliable with the current task suite.")

    # Offer each agent in the chosen suite(s), dropping stale choices from another suite
    sources = tuple(s for s in TASK_SOURCES if s in st.session_state["sources"]) or tuple(TASK_SOURCES)
    options = list(getSuite(st.session_state["suite"], sources).agents)
    if st.session_state["suite"] == "TH1.1" and st.session_state["stitch"]:
        options += earlyAgents(releaseDates, sources)
    options.sort(key=lambda a: releaseDates[a])
    st.session_state["exclude"] = [a for a in st.session_state["exclude"] if a in options]
    bar.multiselect("Exclude specific models", options, key="exclude", format_func=dataLoader.displayName,
                    help="Treat these models as though they had never been measured.")
    bar.selectbox("Bootstrap samples", [200, 500, 1000], key="bootstrapCount",
                  help="METR uses 1,000. Fewer resamples are faster but give noisier intervals.")
    bar.selectbox("Confidence level", [80, 90, 95], key="confidencePercent", format_func=lambda c: f"{c}%")
    bar.number_input("Random seed", min_value=0, max_value=10_000, step=1, key="seed")
    bar.caption("Data: [METR](https://metr.org), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
                "METR's final Time Horizon 1.1 results, frozen at models released up to April 2026. "
                "Not affiliated with or endorsed by METR.")
    return section, {key: st.session_state[key] for key in DEFAULTS}


# ---------- Sections ----------

def trendSection(models, trend, settings, publishedDoubling, stitched):
    confidence = settings["confidencePercent"]
    if trend is None:
        st.warning("Fewer than two models are left to fit with these choices. Widen the window, "
                   "include more models, or turn off \"Fit only frontier models\".")
        return
    (low, high) = trend.doublingInterval()
    st.markdown(markdownTable(["Measure", "Value"], [
        ["Doubling time", f"{charts.formatMonths(trend.doublingDays())} ({trend.doublingDays():.0f} days)"],
        [f"{confidence}% interval", f"{charts.formatMonths(low)} to {charts.formatMonths(high)} ({low:.0f} to {high:.0f} days)"],
        ["Models in the fit", len(trend.agents)],
        ["Fit quality (R²)", f"{trend.rSquared:.2f}"]]))
    if trend.growingFraction() < 1:
        st.caption(f"In {1 - trend.growingFraction():.1%} of bootstrap samples the trend does not rise at all; "
                   "those resamples are excluded from the interval, as in METR's code.")
    allTime = publishedDoubling.get("all_time_stitched", {}).get("point_estimate")
    since2023 = publishedDoubling.get("from_2023_on", {})
    if allTime and since2023:
        st.caption(f"For comparison, METR publishes {allTime:.0f} days for its 2019-onward TH1.1 trend and "
                   f"{since2023['point_estimate']:.0f} days (95% interval {since2023['ci_low']:.0f} to "
                   f"{since2023['ci_high']:.0f}) from 2023 on. The default choices reproduce both.")

    # Draw the trend from its first model to a little past the newest release
    grid = pd.date_range(models.loc[models["inFit"], "releaseDate"].min(),
                         models["releaseDate"].max() + pd.Timedelta(days=180), freq="7D")
    (point, bandLow, bandHigh) = trend.band(trendModel.toDays(grid))
    trendLine = pd.DataFrame({"date": grid, "point": point, "low": bandLow, "high": bandHigh})
    showChart(charts.trendChart(models, trendLine, [pd.Timestamp(d) for d in settings["window"]],
                                settings["successPercent"], confidence))
    st.caption("Filled points are fit; open points are shown for context only. Vertical lines mark the trend "
               "window, and bars show each model's bootstrap interval."
               + (" Squares are estimates from the older TH1.0 suite." if stitched else "")
               + (f" {COUNT_ONLY_NAMES} are measured from METR's per-task counts rather than its run data "
                  "(see About and data)." if settings["suite"] == "TH1.1" else ""))

    st.subheader("If the trend simply continued")
    st.caption("Where the fitted line crosses some milestones. This is a straight-line extrapolation, not a "
               "forecast, and task suites cannot yet measure horizons much past 16 hours.")
    rows = []
    for (minutes, label) in charts.MILESTONES:
        (pointDay, lowDay, highDay) = trend.reachDay(minutes)
        passed = " (already past, on the trend line)" if np.isfinite(pointDay) and pointDay < dayOf(TODAY) else ""
        rows.append([label, monthOf(pointDay) + passed, f"{monthOf(lowDay)} to {monthOf(highDay)}"])
    st.markdown(markdownTable(["Milestone", f"{settings['successPercent']}% horizon reached", f"{confidence}% interval"], rows))

    st.subheader("Model-by-model numbers")
    table = models[["name", "releaseDate", "horizon", "low", "high", "status", "measuredFrom"]].sort_values("releaseDate")
    table = table.assign(releaseDate=table["releaseDate"].dt.date)
    table.columns = ["Model", "Released", f"{settings['successPercent']}% horizon (min)", "Low (min)", "High (min)",
                     "In the trend?", "Measured from"]
    st.dataframe(table.round(2), hide_index=True)


def sensitivitySection(fits, days, horizons, bootstrapHorizons, trend, settings, trendArguments, startDay):
    st.markdown("Each part below holds every other choice fixed and varies one, refitting the trend "
                "(and its bootstrap interval) each time.")
    reference = (METR_HEADLINE_MONTHS * charts.DAYS_PER_MONTH, "METR's 2025 headline: about 7 months")

    st.subheader("When does the trend start?")
    sweep = trendModel.startDateSweep(fits.agents, days, horizons, bootstrapHorizons, trendArguments, minModels=SWEEP_MIN_MODELS)
    if sweep.empty:
        st.info("Too few models to vary the start date with these choices.")
    else:
        sweep["startDate"] = trendModel.fromDays(sweep["startDay"])
        later = np.flatnonzero(sweep["startDay"].to_numpy() >= startDay)
        showChart(charts.sweepChart(sweep, "startDate", "Trend window starts at",
                                    [f"Window starts {charts.formatDate(d)}" for d in sweep["startDate"]],
                                    later[0] if len(later) else None, reference))
        fastest = sweep.loc[sweep["doublingDays"].idxmin()]
        slowest = sweep.loc[sweep["doublingDays"].idxmax()]
        st.caption(f"Depending only on where the window starts, the doubling time runs from "
                   f"{charts.formatMonths(fastest['doublingDays'])} (starting {fastest['startDate']:%b %Y}) to "
                   f"{charts.formatMonths(slowest['doublingDays'])} (starting {slowest['startDate']:%b %Y}). "
                   f"Each point needs at least {SWEEP_MIN_MODELS} models in the fit; later starts rest on "
                   "fewer models, so their intervals widen.")

    st.subheader("What counts as \"can complete\"?")
    rows = []
    for percent in range(10, 95, 5):
        (h, b) = fits.horizons(percent / 100)
        rows.append({"successPercent": percent,
                     **trendModel.summarize(trendModel.fitTrend(fits.agents, days, h, b, startDay=startDay, **trendArguments))})
    sweep = pd.DataFrame(rows).dropna(subset=["doublingDays"]).reset_index(drop=True)
    current = np.flatnonzero(sweep["successPercent"].to_numpy() == settings["successPercent"])
    showChart(charts.sweepChart(sweep, "successPercent", "Success rate defining the horizon (%)",
                                [f"{p}% time horizon" for p in sweep["successPercent"]],
                                current[0] if len(current) else None, reference))
    st.caption("If each model's success curve had the same steepness, the doubling time would not depend on the "
               "success rate at all. Horizons at rates far from 50% extrapolate beyond most of the observed data.")

    st.subheader("Does one model carry the result?")
    if trend is None or len(trend.agents) < 3:
        st.info("Need at least three models in the fit to leave one out.")
        return
    results = trendModel.leaveOneOut(fits.agents, days, horizons, bootstrapHorizons, trend, {**trendArguments, "startDay": startDay})
    full = trend.doublingDays()
    rows = [[dataLoader.displayName(r.excludedAgent), f"{r.doublingDays / charts.DAYS_PER_MONTH:.1f}",
             f"{r.low / charts.DAYS_PER_MONTH:.1f} to {r.high / charts.DAYS_PER_MONTH:.1f}",
             f"{(r.doublingDays - full) / charts.DAYS_PER_MONTH:+.1f}"]
            for r in results.sort_values("doublingDays").itertuples()]
    st.markdown(markdownTable(["Model excluded", "Doubling time (months)", "Interval (months)", "Change (months)"], rows))
    st.caption(f"With every model, the doubling time is {charts.formatMonths(full)}. Excluding a frontier model "
               "can promote another model to the frontier, just as if the excluded model had never existed.")


def specificationSection(settings):
    st.markdown("A [specification curve](https://doi.org/10.1038/s41562-020-0912-z) runs the analysis under "
                "every reasonable combination of choices at once, then sorts the results. If the conclusion "
                "holds across most of the curve, it does not hinge on any one choice.")
    endDate = settings["window"][1]
    with st.spinner("Fitting each combination of choices (about 15 seconds the first time)..."):
        specs = specificationCurve(endDate).dropna(subset=["doublingDays"])
    key = specs[[c for (c, label, options) in SPEC_DIMENSIONS]].apply(tuple, axis=1)
    specs = specs.assign(isHeadline=key == HEADLINE_SPEC, isCurrent=key == currentSpecKey(settings))
    months = specs["doublingDays"] / charts.DAYS_PER_MONTH
    st.markdown(markdownTable(["Measure", "Value"], [
        ["Specifications", len(specs)],
        ["Median doubling time", f"{months.median():.1f} months"],
        ["Middle 80% of results", f"{months.quantile(0.1):.1f} to {months.quantile(0.9):.1f} months"],
        [f"Fraction faster than {METR_HEADLINE_MONTHS} months", f"{(months < METR_HEADLINE_MONTHS).mean():.0%}"]]))
    showChart(charts.specificationCurveChart(specs, SPEC_DIMENSIONS))
    st.caption(f"Each specification uses {SPEC_CURVE_BOOTSTRAP} bootstrap samples, excludes horizons over "
               f"16 hours, and ends its window at {endDate:%b %Y}. Your current choices are marked only if they "
               "are one of these combinations.")
    table = specs.drop(columns=["isHeadline", "isCurrent"]).sort_values("doublingDays").round(2)
    table.columns = [label for (c, label, options) in SPEC_DIMENSIONS] + ["Doubling time (days)", "Low (days)",
                                                                          "High (days)", "Models in fit", "R²"]
    st.dataframe(table, hide_index=True)


def modelFitSection(fits, models, settings, stitched, sources):
    st.markdown("Each model's horizon is derived from a logistic curve fit to its successes and failures across "
                "tasks of different lengths. Check how well the curve describes the data before trusting "
                "the horizon read off it.")
    choices = models.sort_values("releaseDate")["agent"].tolist()
    fitted = models.loc[models["inFit"]].sort_values("releaseDate")["agent"].tolist()
    agent = st.selectbox("Model", choices, index=choices.index((fitted or choices)[-1]),
                         format_func=dataLoader.displayName)
    suiteName = "TH1.0" if agent in stitched else settings["suite"]
    suite = getSuite(suiteName, sources)
    successRate = settings["successPercent"] / 100
    confidence = settings["confidencePercent"]

    bins = pd.DataFrame(suite.binnedSuccessRates(agent, settings["weighting"], 4.0 ** np.arange(-4, 7)))
    row = models.set_index("agent").loc[agent]
    longest = suite.minutes.max()
    minutes = np.geomspace(suite.minutes.min() / 2, max(longest, np.nan_to_num(row["high"])) * 2, 200)
    (point, bootstrapValues) = fits.successCurve(agent, minutes)
    (low, high) = intervalBounds(bootstrapValues, confidence)
    curve = pd.DataFrame({"minutes": minutes, "point": point, "low": low, "high": high})
    showChart(charts.modelFitChart(bins, curve, (row["horizon"], row["low"], row["high"]), successRate, confidence))

    slope = fits.slopes[fits.agents.index(agent)]
    notes = [f"**{row['name']}**, released {charts.formatDate(row['releaseDate'])}, evaluated on the {suiteName} suite."]
    if agent in dataLoader.COUNT_ONLY_MODEL_IDS:
        notes.append("METR published only its number of successes and runs on each task, not the individual runs; "
                     "those counts fully determine the curve below.")
    if np.isfinite(slope) and slope < 0:
        notes.append(f"Each doubling of task length cuts its odds of success by a factor of {2 ** -slope:.2f}.")
        notes.append(f"Its {settings['successPercent']}% horizon is {charts.formatMinutes(row['horizon'])} "
                     f"({confidence}% interval {charts.formatMinutes(row['low'])} to {charts.formatMinutes(row['high'])}).")
        if row["horizon"] > longest:
            notes.append(f"That is longer than the suite's longest task ({charts.formatMinutes(longest)}), "
                         "so it is an extrapolation of the curve.")
    else:
        notes.append("Its fitted curve does not fall with task length, so it has no defined horizon.")
    st.markdown(" ".join(notes))
    st.caption("Circles show the weighted success rate within bins of task length (each bin spans a factor of 4); "
               "larger circles carry more weight. The fit itself uses every task individually.")


def aboutSection(manifest, releaseDates, published, publishedDoubling):
    st.subheader("What this dashboard does")
    st.markdown(
        "[METR](https://metr.org) measures AI agents' **time horizon**: the length of task, measured by how long it "
        "takes skilled humans, that an agent completes with a given probability. Across models released since 2019, "
        "METR finds that this horizon has doubled roughly every 7 months "
        "([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)), and faster in recent years "
        "([Time Horizon 1.1](https://metr.org/blog/2026-01-29-time-horizon-1-1/)). The trend is widely cited in AI "
        "forecasting and policy discussions, so it matters how much it depends on the analyst's choices.\n\n"
        "This dashboard re-implements METR's analysis from the run-level data and per-task counts METR has "
        "published, then lets you vary each choice:\n"
        "1. **Per-model curves.** For each model, a weighted logistic regression of success on log2(task length), "
        "with METR's light L2 penalty, solved by Newton's method in NumPy. The horizon is where the curve crosses "
        "the chosen success rate.\n"
        "2. **Uncertainty.** METR's hierarchical bootstrap: resample task families, then tasks within them, then "
        "runs within each task. The run-level step is drawn as a binomial count of successes per task, which has "
        "the same distribution as resampling runs one by one but is much faster.\n"
        "3. **Trend.** A least-squares line through log(horizon) against release date, fit to frontier models by "
        "METR's rule (a model counts if its horizon beats every earlier model's). The doubling time is "
        "ln(2) / slope; its interval is derived from refitting the line to every bootstrap sample.")

    st.subheader("Checking the re-implementation against METR")
    (fits, stitched) = getSpecFits(releaseDates, "TH1.1", True, tuple(TASK_SOURCES), "invsqrt", 1000, 0)
    modelIds = {}
    for suite in ("TH1.1", "TH1.0"):
        modelIds.update(dataLoader.agentModelIds(getSuite(suite, tuple(TASK_SOURCES)).runs))
    metr = published.set_index("modelId")["p50"]
    (horizons, bootstrapHorizons) = fits.horizons(0.5)
    rows = [[dataLoader.displayName(a), charts.formatMinutes(metr[modelIds[a]]), charts.formatMinutes(h),
             f"{h / metr[modelIds[a]] - 1:+.3%}"]
            for (a, h) in sorted(zip(fits.agents, horizons), key=lambda t: releaseDates[t[0]]) if modelIds[a] in metr.index]
    days = trendModel.toDays([releaseDates[a] for a in fits.agents])
    for (label, key, start) in [("Doubling time, 2019 onward", "all_time_stitched", "2019-01-01"),
                                ("Doubling time, 2023 onward", "from_2023_on", "2023-01-01")]:
        trend = trendModel.fitTrend(fits.agents, days, horizons, bootstrapHorizons, startDay=dayOf(start),
                                    endDay=dayOf(TODAY) + 1, maxMinutes=trendModel.RELIABLE_MAX_MINUTES)
        metrDays = publishedDoubling.get(key, {}).get("point_estimate", np.nan)
        rows.append([label, f"{metrDays:.1f} days", f"{trend.doublingDays():.1f} days",
                     f"{trend.doublingDays() / metrDays - 1:+.3%}"])
    st.markdown("Every 50% horizon METR publishes for these models, and both published doubling times, "
                "set against this dashboard's results with METR's choices:")
    st.markdown(markdownTable(["Quantity", "METR", "This dashboard", "Difference"], rows))
    st.caption(f"{COUNT_ONLY_NAMES} are fit from METR's per-task counts; every other model is fit from its run data.")

    # Figures for the limitations, computed from the data itself
    suite = getSuite("TH1.1", tuple(TASK_SOURCES))
    tasks = suite.runs.groupby("task_id")[["human_minutes", "human_source"]].first()
    longTasks = tasks[tasks["human_minutes"] >= 8 * 60]
    estimated = (tasks["human_source"] == "estimate")
    newest = max(suite.agents, key=lambda a: releaseDates[a])
    overLimit = [f"{dataLoader.displayName(a)}, at {charts.formatMinutes(h)},"
                 for (a, h) in zip(fits.agents, horizons) if h > trendModel.RELIABLE_MAX_MINUTES]

    st.subheader("Limitations")
    st.markdown(
        f"1. **The data stops in {releaseDates[newest]:%B %Y}.** On September 8, 2026, METR marked its Time Horizon "
        f"1.1 results as no longer updated, so this dashboard runs on a fixed copy of them. The newest model is "
        f"{dataLoader.displayName(newest)}, released {charts.formatDate(releaseDates[newest])}. Later models are "
        "not covered; see the next part.\n"
        f"2. **Three models are measured from summary counts.** For {COUNT_ONLY_NAMES}, METR published each task's "
        "number of successes and runs but not the runs themselves. Those counts determine the curve and its "
        "bootstrap exactly, and the table above reproduces METR's horizons for all three. Details of individual "
        "runs (scores, costs, errors) cannot be checked, and each task's family and source are matched from the "
        "run data by task ID.\n"
        "3. **The agent scaffold changes between models.** METR chooses the scaffold (the software that gives a "
        "model its tools and runs its loop) separately for each model. GPT-5.4 was run with METR's ReAct agent, "
        "where the OpenAI models from o1 to GPT-5.3-Codex used Triframe; Gemini 3.1 Pro was run with Triframe, "
        "where Gemini 3 Pro used ReAct. Part of the gap between two models may come from the scaffold rather than "
        "the model.\n"
        f"4. **Long horizons rest on few tasks, most with estimated times.** Only {len(longTasks)} of the "
        f"{len(tasks)} TH1.1 tasks take humans 8 hours or more, and the human times of "
        f"{(longTasks['human_source'] == 'estimate').sum()} of those are METR's estimates rather than timed human "
        f"attempts ({estimated.sum()} of {len(tasks)} tasks overall). The longest task is "
        f"{charts.formatMinutes(tasks['human_minutes'].max())}. METR states that \"measurements above 16 hrs are "
        "unreliable with our current task suite\""
        + (f". {' '.join(overLimit)} {'is' if len(overLimit) == 1 else 'are'} above that, so the trend leaves "
           f"{'it' if len(overLimit) == 1 else 'them'} out by default.\n" if overLimit else ".\n")
        + "5. **A narrow kind of work.** The tasks are self-contained and scored automatically, mostly in software "
        "engineering, machine learning and cybersecurity. Horizons on them may not carry over to messier "
        "real-world work, a limitation METR itself discusses ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)).\n"
        "6. **An independent re-implementation.** This is not METR's code. It reproduces METR's published numbers "
        "with METR's choices (table above), but the alternative choices in the sidebar are this project's own, and "
        "METR has not checked the results under them.")

    st.subheader("Newer measurements (November 2026)")
    st.markdown(
        f"On November 20, 2026, METR published [an update]({NOVEMBER_UPDATE_URL}) that measures models released "
        "up to September 2026. Its results are not included here, because they were measured differently and "
        "mixing them into this trend would mislead:\n"
        "- **A new setup.** Every model was rerun with METR's ReAct-style scaffold at \"xhigh\" or higher reasoning "
        "effort, with token and time limits chosen per task, on a 222-task version of TH1.1 and on new suites.\n"
        "- **Higher horizons for the same models.** Measured this way, GPT-5.4's 50% horizon on TH1.1 is about "
        f"1,190 minutes, against the {metr['gpt_5_4']:.0f} minutes METR published before and used here.\n"
        "- **Past the suite's reach.** For ten models, from Claude Opus 4.6 to Claude Opus 5.5, the update places "
        "the 50% horizon on TH1.1 beyond its longest task (30 hours), where it cannot be measured.\n"
        "- **A different headline.** Its doubling time of about 3.6 months (95% interval 2.1 to 4.9) is fit to "
        "TH1.1 combined with TH2, a new suite of harder tasks, so it measures something different from the "
        "doubling times here.\n\n"
        "The update's data appears only in its charts, with no license stated, so it is cited here rather than reused.")

    st.subheader("Data and license")
    st.markdown(
        "All data is from METR, stored here as a fixed copy since METR no longer updates it:\n"
        f"- **Run data and release dates**, one row per attempt, from METR's "
        f"[eval-analysis-public]({manifest['repository']}) repository at commit "
        f"[`{manifest['commit'][:10]}`]({manifest['repository']}/tree/{manifest['commit']}) "
        f"({manifest['commitDate'][:10]}), still its latest commit as of December 2026.\n"
        f"- **Per-task counts and METR's published estimates**, from METR's "
        f"[time-horizons page]({manifest['page']}) (last updated {manifest['pageLastUpdated']}). The counts are the "
        f"only source for {COUNT_ONLY_NAMES}; the published estimates are used only for the check above.\n\n"
        "METR licenses this data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): \"The data and "
        "plots on this page are licensed under CC BY 4.0. Please attribute to METR.\" Changes: the run files are "
        "stored gzip-compressed, the per-task counts of the three models above are expanded into one row per run, "
        "and every figure here is recomputed by this project's own code, so results may differ from METR's. This "
        "project is independent and is not affiliated with or endorsed by METR.")
    st.markdown(markdownTable(["File", "Source", "Retrieved", "SHA-256 of the original"],
                              [[f["path"], f"[link]({f['source']})", f["retrievedAt"][:10], f"`{f['sha256'][:16]}...`"]
                               for f in manifest["files"]]))

    st.subheader("How to cite METR's work")
    st.caption("As requested by METR in its repository and on its website.")
    st.code("@article{metr2025horizon,\n"
            "  title={Measuring AI Ability to Complete Long Tasks},\n"
            "  author={METR},\n"
            "  journal={arXiv preprint arXiv:2503.14499},\n"
            "  year={2025}\n}\n\n"
            "@misc{metr-2026-time-horizon-1-1,\n"
            "  title        = {Time Horizon 1.1},\n"
            "  author       = {METR},\n"
            "  howpublished = {\\url{https://metr.org/blog/2026-01-29-time-horizon-1-1/}},\n"
            "  year         = {2026}\n}\n\n"
            "@misc{metr-2026-time-horizons,\n"
            "  title        = {Task-Completion Time Horizons of Frontier AI Models},\n"
            "  author       = {METR},\n"
            "  howpublished = {\\url{https://metr.org/time-horizons/}},\n"
            "  year         = {2026},\n"
            "  month        = {09}\n}", language="bibtex")


# Explains in a few words why a model is or is not part of the trend fit
def modelStatus(row, settings, startDay, endDay, day):
    if row.inFit:
        return "In the fit"
    if row.agent in settings["exclude"]:
        return "Excluded by you"
    if not np.isfinite(row.horizon):
        return "No defined horizon"
    if not (startDay <= day < endDay):
        return "Outside the window"
    if settings["dropUnreliable"] and row.horizon > trendModel.RELIABLE_MAX_MINUTES:
        return "Over 16 hours"
    return "Not a frontier model" if settings["frontierOnly"] else "Not in the fit"


# ---------- Page ----------

def main():
    (manifest, releaseDates, published, publishedDoubling) = getData()
    (section, settings) = sidebar(releaseDates)
    st.title("Stress-testing METR's Time-Horizon Trend")
    st.markdown("*An independent re-analysis of METR's public data on how long a task AI agents can complete*")
    st.markdown("METR finds that the length of tasks AI agents can complete has doubled about every "
                f"{METR_HEADLINE_MONTHS} months since 2019. That number rests on a chain of analysis choices. "
                "This dashboard rebuilds METR's analysis from its public data so you can change those choices "
                "(in the sidebar) and see how much the answer moves.")
    st.caption("The data is METR's final Time Horizon 1.1 release, covering models released up to April 2026. "
               f"METR has since [measured newer models]({NOVEMBER_UPDATE_URL}) with a different setup; those results "
               "are not comparable and are not included. See About and data for this and other limitations.")
    st.header(section)

    sources = tuple(s for s in TASK_SOURCES if s in settings["sources"])
    if not sources:
        st.warning("Select at least one task source in the sidebar.")
        st.stop()
    if settings["window"][0] >= settings["window"][1]:
        st.warning("The release-date window is empty; widen it in the sidebar.")
        st.stop()
    with st.spinner("Fitting each model's curve and its bootstrap samples..."):
        (fits, stitched) = getSpecFits(releaseDates, settings["suite"], settings["stitch"], sources,
                                       settings["weighting"], settings["bootstrapCount"], settings["seed"])

    # Each model's horizon at the chosen success rate, and the trend through them
    (horizons, bootstrapHorizons) = fits.horizons(settings["successPercent"] / 100)
    days = trendModel.toDays([releaseDates[a] for a in fits.agents])
    startDay = dayOf(settings["window"][0])
    trendArguments = {
        "endDay": dayOf(settings["window"][1]) + 1,
        "frontierOnly": settings["frontierOnly"],
        "exclude": settings["exclude"],
        "maxMinutes": trendModel.RELIABLE_MAX_MINUTES if settings["dropUnreliable"] else None,
        "confidence": settings["confidencePercent"] / 100,
    }
    trend = trendModel.fitTrend(fits.agents, days, horizons, bootstrapHorizons, startDay=startDay, **trendArguments)
    (low, high) = intervalBounds(bootstrapHorizons, settings["confidencePercent"])
    models = pd.DataFrame({"agent": fits.agents, "name": [dataLoader.displayName(a) for a in fits.agents],
                           "releaseDate": [releaseDates[a] for a in fits.agents], "horizon": horizons,
                           "low": low, "high": high, "stitched": [a in stitched for a in fits.agents],
                           "measuredFrom": ["Per-task counts" if a in dataLoader.COUNT_ONLY_MODEL_IDS else
                                            "TH1.0 run data" if a in stitched else "Run data" for a in fits.agents],
                           "inFit": trend.mask if trend is not None else False})
    models["status"] = [modelStatus(r, settings, startDay, trendArguments["endDay"], d) for (r, d) in zip(models.itertuples(), days)]

    if section == "Trend":
        trendSection(models, trend, settings, publishedDoubling, stitched)
    elif section == "Sensitivity":
        sensitivitySection(fits, days, horizons, bootstrapHorizons, trend, settings, trendArguments, startDay)
    elif section == "Specification curve":
        specificationSection(settings)
    elif section == "Model fits":
        modelFitSection(fits, models, settings, stitched, sources)
    else:
        aboutSection(manifest, releaseDates, published, publishedDoubling)


main()
