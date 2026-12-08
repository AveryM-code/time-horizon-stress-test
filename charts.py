# Builds the dashboard's Plotly figures, plus helpers for formatting durations.
#
# The figures are deliberately plain: one ink color for the data being analyzed, a
# lighter gray for context, and marker shapes (not colors) to set special points apart.

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

INK = "#2c2924"
CONTEXT = "#9a9387"
BAND = "rgba(44, 41, 36, 0.12)"
WHISKER = "rgba(44, 41, 36, 0.35)"
PAPER = "#f4f1ea"
GRID = "#e2ddd0"
FONT = "Georgia, 'Times New Roman', serif"
DAYS_PER_MONTH = 365.25 / 12

# Tick marks for task-length axes, about 4x apart (lengths are in human-minutes)
DURATION_TICKS = [(1 / 60, "1 sec"), (4 / 60, "4 sec"), (15 / 60, "15 sec"), (1, "1 min"),
                  (4, "4 min"), (15, "15 min"), (60, "1 hr"), (240, "4 hr"), (960, "16 hr"),
                  (2400, "40 hr"), (10020, "167 hr")]

# Milestones for "when would the trend reach..." (in human-minutes)
# 167 hours is the average work month (40 hours/week * 52 weeks / 12 months)
MILESTONES = [(8 * 60, "One work day (8 hours)"),
              (40 * 60, "One work week (40 hours)"),
              (167 * 60, "One work month (167 hours)")]


# Formats a task length in human-minutes for reading (ex. "45 sec", "12 min", "3.5 hr")
def formatMinutes(minutes):
    if minutes is None or not np.isfinite(minutes):
        return "n/a"
    if minutes < 1:
        return f"{minutes * 60:.0f} sec"
    if minutes < 60:
        return f"{minutes:.1f} min" if minutes < 10 else f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} hr" if minutes < 600 else f"{minutes / 60:.0f} hr"


def formatMonths(days):
    return "n/a" if days is None or not np.isfinite(days) else f"{days / DAYS_PER_MONTH:.1f} months"


# Formats a date like "Feb 5, 2026"
def formatDate(date):
    return f"{date:%b} {date.day}, {date:%Y}"


# Applies the shared plain style to a figure
def styleFigure(fig, height):
    fig.update_layout(template="simple_white", height=height, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font=dict(family=FONT, size=13, color=INK), margin=dict(l=10, r=10, t=30, b=10),
                      hoverlabel=dict(bgcolor=PAPER, font_family=FONT),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", traceorder="normal"))
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    return fig


# Sets a log-scale task-length axis with readable tick labels
# Axis: "x" or "y"
# Low, High: Range of lengths (in minutes) that the axis must show
def durationAxis(fig, axis, low, high, title):
    ticks = [(v, label) for (v, label) in DURATION_TICKS if low / 2 <= v <= high * 2]
    update = fig.update_xaxes if axis == "x" else fig.update_yaxes
    update(type="log", title_text=title, tickvals=[v for (v, label) in ticks], ticktext=[label for (v, label) in ticks])


# Adds a shaded confidence band between Low and High
def addBand(fig, x, low, high, name, **subplot):
    fig.add_trace(go.Scatter(x=x, y=high, mode="lines", line_width=0, hoverinfo="skip", showlegend=False), **subplot)
    fig.add_trace(go.Scatter(x=x, y=low, mode="lines", line_width=0, fill="tonexty", fillcolor=BAND,
                             hoverinfo="skip", name=name), **subplot)


# Each model's horizon over its release date, with the fitted trend and its band
# Models: DataFrame with columns name, releaseDate, horizon, low, high, inFit, stitched, status
# TrendLine: DataFrame with columns date, point, low, high (or None if no trend)
# Window: (start, end) of the trend window, as Timestamps
def trendChart(models, trendLine, window, successPercent, confidencePercent):
    fig = go.Figure()
    if trendLine is not None:
        addBand(fig, trendLine["date"], trendLine["low"], trendLine["high"], f"Trend, {confidencePercent}% interval")
        fig.add_trace(go.Scatter(x=trendLine["date"], y=trendLine["point"], mode="lines", name="Fitted trend",
                                 line=dict(color=INK, width=1.5), hoverinfo="skip"))
    groups = [(~models["inFit"], "Not in trend fit", "circle-open", CONTEXT),
              (models["inFit"] & ~models["stitched"], "In trend fit", "circle", INK),
              (models["inFit"] & models["stitched"], "In trend fit (TH1.0 estimate)", "square", INK)]
    for (mask, name, symbol, color) in groups:
        group = models[mask]
        if group.empty:
            continue
        text = [f"<b>{r.name}</b><br>Released {formatDate(r.releaseDate)}<br>{successPercent}% horizon: "
                f"{formatMinutes(r.horizon)} ({formatMinutes(r.low)} to {formatMinutes(r.high)})<br>{r.status}"
                for r in group.itertuples()]
        fig.add_trace(go.Scatter(
            x=group["releaseDate"], y=group["horizon"], mode="markers", name=name, text=text,
            hovertemplate="%{text}<extra></extra>", marker=dict(color=color, symbol=symbol, size=8),
            error_y=dict(type="data", symmetric=False, array=group["high"] - group["horizon"],
                         arrayminus=group["horizon"] - group["low"], color=WHISKER, width=0)))
    for edge in window:
        fig.add_vline(x=edge, line=dict(color=CONTEXT, width=1))
    styleFigure(fig, 500)
    finite = models[np.isfinite(models["horizon"])]
    high = finite["high"].max() if trendLine is None else max(finite["high"].max(), trendLine["point"].max())
    durationAxis(fig, "y", finite["low"].clip(lower=1e-3).min(), high, f"{successPercent}% time horizon (log scale)")
    fig.update_xaxes(title_text="Model release date")
    return fig


# How the doubling time changes as one choice is varied, with the current choice marked
# Sweep: DataFrame with the swept value in column X, plus doublingDays, low, high, models
# CurrentRow: Position of the row matching the current choice, or None
# Reference: (days, label) for a reference line, or None
# Labels: Description of each swept value, for the hover text
def sweepChart(sweep, x, xTitle, labels, currentRow=None, reference=None):
    fig = go.Figure()
    months = sweep[["doublingDays", "low", "high"]] / DAYS_PER_MONTH
    addBand(fig, sweep[x], months["low"], months["high"], "Confidence interval")
    text = [f"{label}<br>Doubling time: {d:.1f} months ({lo:.1f} to {hi:.1f})<br>Models in fit: {n}"
            for (label, d, lo, hi, n) in zip(labels, months["doublingDays"], months["low"], months["high"], sweep["models"])]
    fig.add_trace(go.Scatter(x=sweep[x], y=months["doublingDays"], mode="lines+markers", name="Doubling time",
                             line=dict(color=INK, width=1.5), marker=dict(color=INK, size=5),
                             text=text, hovertemplate="%{text}<extra></extra>"))
    if currentRow is not None:
        fig.add_trace(go.Scatter(x=[sweep[x].iloc[currentRow]], y=[months["doublingDays"].iloc[currentRow]],
                                 mode="markers", name="Current choice", hoverinfo="skip",
                                 marker=dict(color=INK, symbol="square-open", size=14, line_width=2)))
    if reference is not None:
        fig.add_hline(y=reference[0] / DAYS_PER_MONTH, line=dict(color=CONTEXT, width=1, dash="dot"),
                      annotation_text=reference[1], annotation_position="top left")
    styleFigure(fig, 360)
    fig.update_xaxes(title_text=xTitle)
    fig.update_yaxes(title_text="Doubling time (months)", rangemode="tozero")
    return fig


# A specification curve: each combination of analysis choices, sorted by the doubling
# time it produces, with a grid underneath showing which choices made it
# Specs: DataFrame with one row per specification: doublingDays, low, high, models,
#    isHeadline, isCurrent, plus one column per dimension
# Dimensions: List of (column, label, options) describing the choice grid
def specificationCurveChart(specs, dimensions):
    specs = specs.sort_values("doublingDays").reset_index(drop=True)
    rank = np.arange(1, len(specs) + 1)
    months = specs[["doublingDays", "low", "high"]] / DAYS_PER_MONTH
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03)
    text = [" · ".join(str(specs.at[i, c]) for (c, label, options) in dimensions)
            + f"<br>Doubling time: {months.at[i, 'doublingDays']:.1f} months ({months.at[i, 'low']:.1f} to "
            f"{months.at[i, 'high']:.1f})<br>Models in fit: {specs.at[i, 'models']}" for i in specs.index]
    fig.add_trace(go.Scatter(
        x=rank, y=months["doublingDays"], mode="markers", name="Specification", text=text,
        hovertemplate="%{text}<extra></extra>", marker=dict(color=INK, size=5),
        error_y=dict(type="data", symmetric=False, array=months["high"] - months["doublingDays"],
                     arrayminus=months["doublingDays"] - months["low"], color=WHISKER, width=0, thickness=1)), row=1, col=1)
    for (column, name, symbol) in [("isHeadline", "METR's headline choices", "diamond-open"),
                                   ("isCurrent", "Your current choices", "square-open")]:
        if specs[column].any():
            fig.add_trace(go.Scatter(x=rank[specs[column]], y=months.loc[specs[column], "doublingDays"], mode="markers",
                                     name=name, hoverinfo="skip",
                                     marker=dict(color=INK, symbol=symbol, size=15, line_width=2)), row=1, col=1)

    # The choice grid: one row per option, with a mark under each specification using it
    rowLabels = [f"{label}: {option}" for (column, label, options) in dimensions for option in options]
    for (column, label, options) in dimensions:
        for option in options:
            used = (specs[column] == option).to_numpy()
            fig.add_trace(go.Scatter(x=rank[used], y=[f"{label}: {option}"] * used.sum(), mode="markers",
                                     showlegend=False, hoverinfo="skip",
                                     marker=dict(color=INK, size=4, symbol="square")), row=2, col=1)
    styleFigure(fig, 700)
    fig.update_yaxes(title_text="Doubling time (months)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=rowLabels[::-1], showgrid=False, row=2, col=1)
    fig.update_xaxes(title_text="Specifications, sorted by doubling time", row=2, col=1)
    return fig


# One model's fitted success curve against its observed success rates, with its
# horizon at the chosen success rate marked
# Bins: DataFrame from TaskSuite.binnedSuccessRates
# Curve: DataFrame with columns minutes, point, low, high
# Horizon: (point, low, high) horizon at SuccessRate, in minutes
def modelFitChart(bins, curve, horizon, successRate, confidencePercent):
    fig = go.Figure()
    addBand(fig, curve["minutes"], curve["low"], curve["high"], f"Fitted curve, {confidencePercent}% interval")
    fig.add_trace(go.Scatter(x=curve["minutes"], y=curve["point"], mode="lines", name="Fitted logistic curve",
                             line=dict(color=INK, width=1.5), hoverinfo="skip"))
    text = [f"Tasks of {formatMinutes(lo)} to {formatMinutes(hi)}<br>{tasks} tasks, {runs} runs"
            for (lo, hi, tasks, runs) in zip(bins["low"], bins["high"], bins["tasks"], bins["runs"])]
    fig.add_trace(go.Scatter(x=bins["minutes"], y=bins["successRate"], mode="markers",
                             name="Observed success rate (size = weight)", text=text,
                             hovertemplate="%{text}<br>Weighted success rate: %{y:.0%}<extra></extra>",
                             marker=dict(color=INK, symbol="circle-open", line_width=1.5,
                                         size=6 + 20 * np.sqrt(bins["weight"] / bins["weight"].max()))))
    fig.add_hline(y=successRate, line=dict(color=CONTEXT, width=1, dash="dot"))
    if np.isfinite(horizon[0]):
        fig.add_trace(go.Scatter(
            x=[horizon[0]], y=[successRate], mode="markers", name=f"{successRate:.0%} time horizon",
            marker=dict(color=INK, symbol="square-open", size=14, line_width=2),
            error_x=dict(type="data", symmetric=False, array=[horizon[2] - horizon[0]],
                         arrayminus=[horizon[0] - horizon[1]], color=INK, thickness=2, width=6),
            hovertemplate=f"{successRate:.0%} time horizon: {formatMinutes(horizon[0])}<extra></extra>"))
    styleFigure(fig, 440)
    durationAxis(fig, "x", curve["minutes"].min(), curve["minutes"].max(), "Task length for a skilled human (log scale)")
    fig.update_yaxes(title_text="Probability of success", range=[-0.03, 1.03], tickformat=".0%")
    return fig
