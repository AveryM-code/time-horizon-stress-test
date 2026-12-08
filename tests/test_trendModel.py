# Tests for trendModel.py: the frontier rule, the trend fit, and agreement with
# the doubling times METR publishes

import numpy as np
import pandas as pd
import pytest

import dataLoader
import horizonModel
import trendModel


def testExactExponentialGivesExactDoublingTime():
    days = np.array([0.0, 100.0, 250.0, 400.0])
    horizons = 3.0 * 2 ** (days / 200)
    (intercept, slope, rSquared) = trendModel.fitLogLinear(days, horizons)
    assert np.log(2) / slope[0] == pytest.approx(200)
    assert rSquared[0] == pytest.approx(1)


def testFitSkipsMissingHorizons():
    days = np.array([0.0, 100.0, 200.0])
    (unused, slopes, unused2) = trendModel.fitLogLinear(days, [[1.0, np.nan, 4.0], [1.0, np.nan, np.nan]])
    assert np.log(2) / slopes[0] == pytest.approx(100)
    assert np.isnan(slopes[1])


def testFrontierRule():
    # B does not beat A; C ties A's record; D and E share a date, and only the better one counts
    days = np.array([0, 10, 20, 30, 30])
    horizons = np.array([5.0, 3.0, 5.0, 8.0, 7.0])
    frontier = trendModel.frontierMask(days, horizons, np.ones(5, dtype=bool))
    assert frontier.tolist() == [True, False, True, True, False]


def testExcludingAModelCanPromoteAnother():
    days = np.array([0.0, 10.0, 20.0])
    horizons = np.array([1.0, 4.0, 3.0])
    bootstrapValues = np.tile(horizons, (5, 1))
    agents = ["a", "b", "c"]
    full = trendModel.fitTrend(agents, days, horizons, bootstrapValues, 0, 100)
    withoutB = trendModel.fitTrend(agents, days, horizons, bootstrapValues, 0, 100, exclude=["b"])
    assert full.agents == ["a", "b"]
    assert withoutB.agents == ["a", "c"]


def testTooFewModelsGivesNoTrend():
    days = np.array([0.0, 10.0])
    horizons = np.array([2.0, 1.0])
    assert trendModel.fitTrend(["a", "b"], days, horizons, np.tile(horizons, (3, 1)), 0, 100) is None


# METR's published Time Horizon 1.1 doubling times, which use the 50% horizon,
# diversity weighting, frontier models only, and exclude horizons over 16 hours
def testReproducesMetrPublishedDoublingTimes():
    releaseDates = dataLoader.loadReleaseDates()
    (unused, publishedDoubling) = dataLoader.loadPublishedResults()
    newer = horizonModel.TaskSuite(dataLoader.loadRuns("TH1.1")).fit("invsqrt", 20)
    older = horizonModel.TaskSuite(dataLoader.loadRuns("TH1.0")).fit("invsqrt", 20)
    firstNew = min(releaseDates[a] for a in newer.agents)
    fits = newer.combinedWith(older, [a for a in older.agents if releaseDates[a] < firstNew])

    days = trendModel.toDays([releaseDates[a] for a in fits.agents])
    (horizons, bootstrapHorizons) = fits.horizons(0.5)
    end = trendModel.toDays([pd.Timestamp("2030-01-01")])[0]
    for (key, start) in [("all_time_stitched", "2019-01-01"), ("from_2023_on", "2023-01-01")]:
        trend = trendModel.fitTrend(fits.agents, days, horizons, bootstrapHorizons,
                                    trendModel.toDays([pd.Timestamp(start)])[0], end,
                                    maxMinutes=trendModel.RELIABLE_MAX_MINUTES)
        assert trend.doublingDays() == pytest.approx(publishedDoubling[key]["point_estimate"], rel=1e-3)
