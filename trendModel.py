# Fits METR's exponential trend to agents' time horizons over their release dates,
# and reports how quickly horizons double.
#
# Following METR: the trend is a least-squares line through log(horizon) against
# release date, fit to the agents that were at the frontier when released. Its
# confidence interval is derived from refitting the line to each bootstrap sample of
# the horizons (see horizonModel.py).

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")
DAYS_PER_MONTH = 365.25 / 12

# METR's time-horizons page notes that "measurements above 16 hrs are unreliable
# with our current task suite", and leaves them out of its published trend
RELIABLE_MAX_MINUTES = 16 * 60


# Converts dates to (fractional) days since 1970, so they can be regressed on
def toDays(dates):
    return np.asarray((pd.to_datetime(np.asarray(dates)) - EPOCH) / pd.Timedelta(days=1), dtype=float)


def fromDays(days):
    return EPOCH + pd.to_timedelta(np.asarray(days, dtype=float), unit="D")


# Marks which agents were at the frontier when released, by METR's rule: an agent
# counts if its horizon is at least as long as every eligible horizon released on
# or before its own release date
# Days: Release day of each agent
# Horizons: Point-estimate horizon of each agent
# Eligible: Boolean mask of the agents to consider
def frontierMask(days, horizons, eligible):
    candidates = eligible & np.isfinite(horizons)
    frontier = np.zeros(len(days), dtype=bool)
    best = -np.inf
    for day in np.unique(days[candidates]):
        releasedToday = candidates & (days == day)
        best = max(best, horizons[releasedToday].max())
        frontier |= releasedToday & (horizons >= best)
    return frontier


# Fits log(horizon) = intercept + slope * day by least squares, separately for each
# row of Horizons. Entries that are NaN or not positive are excluded from their row's fit.
# Days: 1-D array of release days
# Horizons: Array of shape (agents,) or (rows, agents)
# Returns (intercepts, slopes, r-squared values), one per row; NaN for rows with
#    fewer than two usable points
def fitLogLinear(days, horizons):
    horizons = np.atleast_2d(np.asarray(horizons, dtype=float))
    usable = np.isfinite(horizons) & (horizons > 0)
    logs = np.log(np.where(usable, horizons, 1))
    counts = usable.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        dayMeans = np.where(usable, days, 0).sum(axis=1) / counts
        logMeans = np.where(usable, logs, 0).sum(axis=1) / counts
        dayDeviations = np.where(usable, days[None, :] - dayMeans[:, None], 0)
        logDeviations = np.where(usable, logs - logMeans[:, None], 0)
        slopes = (dayDeviations * logDeviations).sum(axis=1) / (dayDeviations ** 2).sum(axis=1)
        intercepts = logMeans - slopes * dayMeans
        residuals = logDeviations - slopes[:, None] * dayDeviations
        rSquared = 1 - (residuals ** 2).sum(axis=1) / (logDeviations ** 2).sum(axis=1)

    tooFew = counts < 2
    slopes[tooFew] = np.nan
    intercepts[tooFew] = np.nan
    rSquared[tooFew] = np.nan
    return intercepts, slopes, rSquared


# This class represents one fitted trend: its point estimate and its bootstrap refits
class TrendResult:
    # Agents: Names of the agents the trend was fit to
    # Mask: Boolean mask of those agents, over all agents passed to fitTrend
    # Intercept, Slope, RSquared: Point-estimate line (log-minutes per day)
    # BootstrapIntercepts, BootstrapSlopes: The line refit to each bootstrap sample
    # Confidence: Width of the reported confidence intervals (ex. 0.95)
    def __init__(self, agents, mask, intercept, slope, rSquared, bootstrapIntercepts, bootstrapSlopes, confidence):
        self.agents = agents
        self.mask = mask
        self.intercept = intercept
        self.slope = slope
        self.rSquared = rSquared
        self.bootstrapIntercepts = bootstrapIntercepts
        self.bootstrapSlopes = bootstrapSlopes
        self.confidence = confidence

    # Percentiles bounding the confidence interval (ex. 2.5 and 97.5 for 95%)
    def percentiles(self):
        tail = 50 * (1 - self.confidence)
        return tail, 100 - tail

    # Time for horizons to double, in days, at the point estimate
    def doublingDays(self):
        return np.log(2) / self.slope if self.slope > 0 else np.nan

    # Returns (low, high) bounds on the doubling time, in days. As in METR's code,
    # resamples where the trend does not rise are excluded, since they have no
    # doubling time; growingFraction() reports how many resamples that leaves.
    def doublingInterval(self):
        growing = self.bootstrapSlopes[self.bootstrapSlopes > 0]
        if len(growing) == 0:
            return np.nan, np.nan
        return tuple(np.percentile(np.log(2) / growing, self.percentiles()))

    # Fraction of bootstrap samples in which horizons grow over time
    def growingFraction(self):
        valid = np.isfinite(self.bootstrapSlopes)
        return (self.bootstrapSlopes[valid] > 0).mean() if valid.any() else np.nan

    # Returns the trend line and its confidence band (in minutes) at each day
    # in GridDays, as (point, low, high)
    def band(self, gridDays):
        gridDays = np.asarray(gridDays, dtype=float)
        point = np.exp(self.intercept + self.slope * gridDays)
        valid = np.isfinite(self.bootstrapSlopes)
        bootstrapValues = np.exp(self.bootstrapIntercepts[valid, None] + self.bootstrapSlopes[valid, None] * gridDays[None, :])
        low, high = np.percentile(bootstrapValues, self.percentiles(), axis=0)
        return point, low, high

    # Returns the day on which the trend reaches the given horizon, as (point, low,
    # high). Resamples where the trend does not rise never reach it, and count as
    # "never" (infinitely late) in the interval.
    def reachDay(self, targetMinutes):
        point = (np.log(targetMinutes) - self.intercept) / self.slope if self.slope > 0 else np.nan
        valid = np.isfinite(self.bootstrapSlopes)
        slopes = self.bootstrapSlopes[valid]
        intercepts = self.bootstrapIntercepts[valid]
        with np.errstate(divide="ignore", invalid="ignore"):
            days = np.where(slopes > 0, (np.log(targetMinutes) - intercepts) / slopes, np.inf)
        low, high = np.percentile(days, self.percentiles())
        return point, low, high


# Fits METR's exponential trend to a set of agents' horizons
# Agents, Days: Names and release days of all candidate agents
# Horizons, BootstrapHorizons: Horizons at some success rate, from HorizonFits.horizons()
# StartDay, EndDay: Trend window; agents released on or after StartDay and before
#    EndDay are eligible
# FrontierOnly: If true, fit only agents at the frontier when released (METR's rule);
#    otherwise fit every eligible agent
# Exclude: Agents to exclude entirely, as though they had never been measured
# MaxMinutes: If set, exclude agents whose horizon point estimate exceeds this
# Confidence: Width of confidence intervals
# Returns a TrendResult, or None if fewer than two agents are left to fit
def fitTrend(agents, days, horizons, bootstrapHorizons, startDay, endDay, frontierOnly=True,
             exclude=(), maxMinutes=None, confidence=0.95):
    agents = list(agents)
    eligible = (days >= startDay) & (days < endDay) & np.isfinite(horizons) & (horizons > 0)
    eligible &= ~np.isin(agents, list(exclude))
    if maxMinutes is not None:
        eligible &= horizons <= maxMinutes
    mask = frontierMask(days, horizons, eligible) if frontierOnly else eligible
    if mask.sum() < 2:
        return None

    (intercept, slope, rSquared) = fitLogLinear(days[mask], horizons[mask])
    (bootstrapIntercepts, bootstrapSlopes, unused) = fitLogLinear(days[mask], bootstrapHorizons[:, mask])
    fitted = [a for (a, m) in zip(agents, mask) if m]
    return TrendResult(fitted, mask, intercept[0], slope[0], rSquared[0], bootstrapIntercepts, bootstrapSlopes, confidence)


# Returns a one-row summary of a trend, for tables and sweeps
def summarize(trend):
    if trend is None:
        return {"doublingDays": np.nan, "low": np.nan, "high": np.nan, "models": 0, "rSquared": np.nan}
    (low, high) = trend.doublingInterval()
    return {"doublingDays": trend.doublingDays(), "low": low, "high": high,
            "models": len(trend.agents), "rSquared": trend.rSquared}


# Refits the trend with each possible window start date, from the earliest
# release up to the last date that still leaves MinModels agents to fit
# TrendArguments: Keyword arguments for fitTrend, other than StartDay
def startDateSweep(agents, days, horizons, bootstrapHorizons, trendArguments, minModels=3):
    rows = []
    for day in np.unique(days[np.isfinite(horizons)]):
        trend = fitTrend(agents, days, horizons, bootstrapHorizons, startDay=day, **trendArguments)
        if trend is None or len(trend.agents) < minModels:
            continue
        rows.append({"startDay": day, **summarize(trend)})
    return pd.DataFrame(rows)


# Refits the trend once with each of its agents excluded, to show how much the
# result leans on any single model. Excluding a frontier agent can promote
# another agent to the frontier, just as if the excluded agent had never existed.
def leaveOneOut(agents, days, horizons, bootstrapHorizons, trend, trendArguments):
    rows = []
    exclude = list(trendArguments.get("exclude", ()))
    otherArguments = {k: v for (k, v) in trendArguments.items() if k != "exclude"}
    for agent in trend.agents:
        refit = fitTrend(agents, days, horizons, bootstrapHorizons, exclude=exclude + [agent], **otherArguments)
        rows.append({"excludedAgent": agent, **summarize(refit)})
    return pd.DataFrame(rows)
