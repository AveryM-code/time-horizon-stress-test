# Tests for horizonModel.py: the logistic fit, the bootstrap, and agreement
# with the weights, counts and horizons METR publishes

import numpy as np
import pytest

import dataLoader
import horizonModel


def testFitRecoversKnownCurve():
    generator = np.random.default_rng(0)
    x = generator.uniform(-4, 10, 20000)
    y = (generator.random(len(x)) < horizonModel.sigmoid(3.0 - 0.8 * x)).astype(float)
    (intercepts, slopes) = horizonModel.fitLogistic(x, y, np.full(len(x), 1 / len(x)))
    assert intercepts[0] == pytest.approx(3.0, abs=0.1)
    assert slopes[0] == pytest.approx(-0.8, abs=0.03)


def testFitIsAtTheMinimum():
    # At the fitted parameters, the gradient of the penalized loss should vanish
    generator = np.random.default_rng(1)
    x = generator.normal(size=300)
    y = (generator.random(300) < horizonModel.sigmoid(0.5 - x)).astype(float)
    w = generator.random(300)
    w /= w.sum()
    (a, s) = horizonModel.fitLogistic(x, y, w)
    p = horizonModel.sigmoid(a[0] + s[0] * x)
    assert np.sum(w * (p - y)) == pytest.approx(0, abs=1e-9)
    assert np.sum(w * (p - y) * x) + horizonModel.REGULARIZATION * s[0] == pytest.approx(0, abs=1e-9)


def testBatchedFitsMatchSeparateFits():
    generator = np.random.default_rng(2)
    x = generator.normal(size=50)
    y = (generator.random(50) < 0.5).astype(float)
    weights = generator.random((4, 50))
    (batchA, batchS) = horizonModel.fitLogistic(x, y, weights)
    for row in range(4):
        (a, s) = horizonModel.fitLogistic(x, y, weights[row])
        assert batchA[row] == pytest.approx(a[0], abs=1e-8)
        assert batchS[row] == pytest.approx(s[0], abs=1e-8)


def testOneSidedDataHasNoFit():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 1.0, 1.0])
    (a, s) = horizonModel.fitLogistic(x, y, [[1, 1, 1], [0, 0, 0]])
    assert np.isnan(a).all() and np.isnan(s).all()


def testHorizonMinutes():
    # sigmoid(4 - 1 * log2(m)) = 0.5 at log2(m) = 4, so m = 16 minutes
    assert horizonModel.horizonMinutes(np.array(4.0), np.array(-1.0), 0.5) == pytest.approx(16)
    # At 80% success, log2(m) = 4 - logit(0.8)
    assert horizonModel.horizonMinutes(np.array(4.0), np.array(-1.0), 0.8) == pytest.approx(2 ** (4 - np.log(4)))
    # A curve that rises with task length has no horizon
    assert np.isnan(horizonModel.horizonMinutes(np.array(4.0), np.array(0.5), 0.5))


@pytest.fixture(scope="module")
def runsTH11():
    return dataLoader.loadRuns("TH1.1")


def testBootstrapResamplesWholeFamilies(runsTH11):
    suite = horizonModel.TaskSuite(runsTH11)
    counts = suite.bootstrapTaskCounts(50, np.random.default_rng(3))
    familyDraws = np.zeros(50)
    for tasks in suite.familyTasks:
        perFamily = counts[:, tasks].sum(axis=1)
        # A family drawn c times contributes exactly c * (its size) task draws
        assert (perFamily % len(tasks) == 0).all()
        familyDraws += perFamily / len(tasks)
    assert (familyDraws == len(suite.familyTasks)).all()


@pytest.mark.parametrize("suiteKey", list(dataLoader.SUITES))
def testWeightsMatchMetrColumns(suiteKey):
    runs = dataLoader.readRunFile(suiteKey)
    suite = horizonModel.TaskSuite(runs)
    agentIndex = {a: i for (i, a) in enumerate(suite.agents)}
    taskIndex = {t: j for (j, t) in enumerate(suite.taskIds)}
    rows = runs["alias"].map(agentIndex).to_numpy()
    columns = runs["task_id"].map(taskIndex).to_numpy()
    for (weighting, column) in [("equal", "equal_task_weight"), ("invsqrt", "invsqrt_task_weight")]:
        mine = suite.runWeights(weighting)[rows, columns]
        assert np.allclose(mine, runs[column].to_numpy(), atol=1e-9)


# METR's per-task counts must say the same thing as its run data, for every
# agent that appears in both; this is what makes the count-only agents usable
def testTaskCountsMatchRunData():
    runs = dataLoader.readRunFile("TH1.1")
    cells = runs.groupby(["alias", "task_id"])["score_binarized"].agg(["sum", "count"])
    counts = dataLoader.loadTaskCounts()
    shared = sorted(set(counts) & set(runs["alias"]))
    assert len(shared) >= 15
    for agent in shared:
        for task in counts[agent]["tasks"]:
            assert tuple(cells.loc[(agent, task["task_id"])]) == (task["n_successes"], task["n_runs"]), agent


def testCountOnlyAgentsAreAdded(runsTH11):
    for (agent, modelId) in dataLoader.COUNT_ONLY_MODEL_IDS.items():
        rows = runsTH11[runsTH11["alias"] == agent]
        tasks = dataLoader.loadTaskCounts()[agent]["tasks"]
        assert len(rows) == sum(t["n_runs"] for t in tasks)
        assert rows["score_binarized"].sum() == sum(t["n_successes"] for t in tasks)
        assert (rows["model"] == modelId).all()


# Every 50% horizon METR publishes for a TH1.1 agent, including the count-only ones
def testReproducesMetrPublishedHorizons(runsTH11):
    fits = horizonModel.TaskSuite(runsTH11).fit("invsqrt")
    (horizons, unused) = fits.horizons(0.5)
    (published, unused) = dataLoader.loadPublishedResults()
    published = published.set_index("modelId")["p50"]
    modelIds = dataLoader.agentModelIds(runsTH11)
    checked = set()
    for (agent, horizon) in zip(fits.agents, horizons):
        if modelIds[agent] in published.index:
            assert horizon == pytest.approx(published[modelIds[agent]], rel=2e-3), agent
            checked.add(agent)
    assert len(checked) >= 20
    assert set(dataLoader.COUNT_ONLY_MODEL_IDS) <= checked
