# Fits METR-style "time horizon" curves to AI agent run data.
#
# METR models each agent's chance of succeeding at a task as a logistic function
# of log2(how many minutes the task takes a skilled human). The agent's time horizon
# is the task length at which that chance falls to some threshold (50% in METR's
# headline results). This file re-implements that fit from scratch in NumPy, along
# with METR's hierarchical bootstrap (resampling task families, then tasks, then
# runs), so that each choice in the pipeline can be varied from the dashboard.
#
# Method: Kwa et al. (METR), "Measuring AI Ability to Complete Long Tasks" (2025),
# https://arxiv.org/abs/2503.14499, and https://github.com/METR/eval-analysis-public

import numpy as np

# METR fits with scikit-learn's LogisticRegression(C=1/regularization) using a
# regularization of 1e-5: a very light L2 penalty on the slope only
REGULARIZATION = 1e-5

# The three ways of weighting runs that METR's pipeline supports
# Invsqrt: Each task's runs share one unit of weight, scaled down by the square root of
#    the number of tasks in its family, so large families of similar tasks do not dominate
# Equal: Each task's runs share one unit of weight
# None: Every run counts the same
WEIGHTINGS = {
    "invsqrt": "Diversity-weighted (METR default)",
    "equal": "Each task weighted equally",
    "none": "Each run weighted equally",
}


def sigmoid(z):
    # Written with tanh so it cannot overflow for large |z|
    return 0.5 * (1 + np.tanh(0.5 * z))


def logit(p):
    return np.log(p) - np.log1p(-p)


# Returns the weighted negative log-likelihood (plus the slope penalty) of each
# row's curve; used to keep Newton's method from overshooting
def logisticLoss(intercepts, slopes, x, y, weights, regularization):
    z = intercepts[:, None] + slopes[:, None] * x[None, :]
    # log(1 + e^z) - y*z is the negative log-likelihood of one observation
    nll = np.logaddexp(0, z) - y[None, :] * z
    return (weights * nll).sum(axis=1) + 0.5 * regularization * slopes ** 2


# Fits P(success) = sigmoid(intercept + slope * x) by weighted maximum likelihood,
# using Newton's method. Many fits that share the same points but weight them
# differently (ex. bootstrap samples) are solved at once, one per row of Weights.
# X: 1-D array of the n predictor values (here, log2 of human-minutes)
# Y: 1-D array of the n outcomes, each in [0,1]
# Weights: Array of shape (n,) or (fits, n)
# Regularization: L2 penalty on the slope, as in scikit-learn
# Returns (intercepts, slopes), each with one entry per fit. Both are NaN for any
#    fit where all of the weight is on successes or all of it is on failures,
#    since no curve is defined there.
def fitLogistic(x, y, weights, regularization=REGULARIZATION, maxIterations=100, tolerance=1e-9):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    nFits = weights.shape[0]

    successWeight = weights @ y
    failureWeight = weights @ (1 - y)
    valid = (successWeight > 0) & (failureWeight > 0)

    # Start each fit from a flat curve at its overall success rate
    totalWeight = np.where(valid, successWeight + failureWeight, 1)
    meanRate = np.clip(successWeight / totalWeight, 1e-6, 1 - 1e-6)
    intercepts = logit(meanRate)
    slopes = np.zeros(nFits)

    active = valid.copy()
    for iteration in range(maxIterations):
        if not active.any():
            break
        rows = np.flatnonzero(active)
        a, s, w = intercepts[rows], slopes[rows], weights[rows]
        p = sigmoid(a[:, None] + s[:, None] * x[None, :])

        # Gradient of the loss
        residual = w * (p - y[None, :])
        g0 = residual.sum(axis=1)
        g1 = residual @ x + regularization * s

        # Hessian of the loss, and the Newton step it implies
        curvature = w * p * (1 - p)
        h00 = curvature.sum(axis=1)
        h01 = curvature @ x
        h11 = curvature @ (x * x) + regularization
        determinant = h00 * h11 - h01 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            d0 = (h11 * g0 - h01 * g1) / determinant
            d1 = (h00 * g1 - h01 * g0) / determinant

        # A fit whose Hessian is singular cannot be solved; drop it
        singular = ~(determinant > 0)
        if singular.any():
            valid[rows[singular]] = False
            d0[singular] = 0
            d1[singular] = 0

        # Halve the step wherever a full Newton step would increase the loss
        stepSize = np.ones(len(rows))
        oldLoss = logisticLoss(a, s, x, y, w, regularization)
        for halving in range(40):
            newLoss = logisticLoss(a - stepSize * d0, s - stepSize * d1, x, y, w, regularization)
            worse = newLoss > oldLoss + 1e-12 * np.abs(oldLoss)
            if not worse.any():
                break
            stepSize[worse] /= 2
        intercepts[rows] = a - stepSize * d0
        slopes[rows] = s - stepSize * d1

        # A fit has converged once its step is negligible
        converged = np.maximum(np.abs(stepSize * d0), np.abs(stepSize * d1)) < tolerance
        active[rows[converged | singular]] = False

    intercepts[~valid] = np.nan
    slopes[~valid] = np.nan
    return intercepts, slopes


# Returns the task length (in human-minutes) at which a fitted curve predicts the
# given success rate. Works elementwise on arrays of fits.
# SuccessRate: Probability in (0,1), ex. 0.5 for METR's headline "50% time horizon"
def horizonMinutes(intercepts, slopes, successRate):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        minutes = np.exp2((logit(successRate) - intercepts) / slopes)
    # A curve that does not fall as tasks get longer has no meaningful horizon
    return np.where(slopes < 0, minutes, np.nan)


# This class represents one task suite's runs, collapsed to one cell per (agent, task)
# pair. Since every run of a given task has the same length and the same weight,
# run counts and success counts per cell are all the fit and bootstrap need.
class TaskSuite:
    # Agents: Sorted list of agent names
    # TaskIds, TaskSources: Task ID and source benchmark of each task
    # Minutes: Human completion time of each task
    # FamilyTasks: List holding, for each task family, the indices of its tasks
    # RunCounts, SuccessCounts: Integer arrays of shape (agents, tasks); 0 where
    #    an agent never attempted a task
    # Runs: The run table this suite was built from (one row per run)
    def __init__(self, runs, taskSources=None):
        if taskSources is not None:
            runs = runs[runs["task_source"].isin(taskSources)]
        if runs.empty:
            raise ValueError("No runs left after filtering task sources to " + str(taskSources))
        self.runs = runs

        tasks = runs.groupby("task_id").agg(family=("task_family", "first"),
                                            source=("task_source", "first"),
                                            minutes=("human_minutes", "first"))
        self.taskIds = tasks.index.to_numpy()
        self.taskSources = tasks["source"].to_numpy()
        self.minutes = tasks["minutes"].to_numpy(dtype=float)
        familyCodes, families = tasks["family"].factorize()
        self.familyTasks = [np.flatnonzero(familyCodes == f) for f in range(len(families))]

        cells = runs.groupby(["alias", "task_id"])["score_binarized"].agg(["count", "sum"])
        self.agents = sorted(runs["alias"].unique())
        self.runCounts = cells["count"].unstack().reindex(index=self.agents, columns=self.taskIds).fillna(0).to_numpy(dtype=int)
        self.successCounts = cells["sum"].unstack().reindex(index=self.agents, columns=self.taskIds).fillna(0).to_numpy(dtype=int)

    # Returns an array of shape (agents, tasks) holding the weight of a single run
    # of each task, normalized so that each agent's runs sum to 1. These match the
    # equal_task_weight and invsqrt_task_weight columns in METR's data, recomputed
    # so that they stay correct when task sources are filtered out.
    # Weighting: Key of WEIGHTINGS
    def runWeights(self, weighting):
        attempted = self.runCounts > 0
        safeRuns = np.where(attempted, self.runCounts, 1)
        if weighting == "none":
            weights = np.where(attempted, 1.0, 0.0)
        elif weighting == "equal":
            weights = np.where(attempted, 1.0 / safeRuns, 0.0)
        elif weighting == "invsqrt":
            # Count how many tasks each agent attempted in each task's family
            familySizes = np.zeros(self.runCounts.shape)
            for tasks in self.familyTasks:
                familySizes[:, tasks] = attempted[:, tasks].sum(axis=1, keepdims=True)
            weights = np.where(attempted, 1.0 / (safeRuns * np.sqrt(np.maximum(familySizes, 1))), 0.0)
        else:
            raise ValueError("Unknown weighting: " + str(weighting))
        totals = (weights * self.runCounts).sum(axis=1, keepdims=True)
        return weights / totals

    # Draws the number of times each task appears in each of N hierarchical bootstrap
    # resamples: task families are resampled with replacement, then the tasks within
    # every resampled family. Returns an array of shape (n, tasks).
    def bootstrapTaskCounts(self, n, generator):
        nFamilies = len(self.familyTasks)
        familyCounts = generator.multinomial(nFamilies, np.full(nFamilies, 1 / nFamilies), size=n)
        taskCounts = np.zeros((n, len(self.taskIds)), dtype=np.int64)
        for (f, tasks) in enumerate(self.familyTasks):
            k = len(tasks)
            # Resampling k tasks within each of c copies of a family is the same as
            # drawing c*k tasks from it at once
            taskCounts[:, tasks] = generator.multinomial(familyCounts[:, f] * k, np.full(k, 1 / k))
        return taskCounts

    # Fits each agent's curve to the original data and to bootstrapCount resamples of it
    # Weighting: Key of WEIGHTINGS
    # BootstrapCount: Number of bootstrap samples (0 for point estimates only)
    # Seed: Random seed, so results are reproducible
    def fit(self, weighting="invsqrt", bootstrapCount=0, seed=0):
        generator = np.random.default_rng(seed)
        weights = self.runWeights(weighting)
        logMinutes = np.log2(self.minutes)

        # Row 0 is the original data: every task appears once
        taskCounts = np.vstack([np.ones((1, len(self.taskIds)), dtype=np.int64),
                                self.bootstrapTaskCounts(bootstrapCount, generator)])

        intercepts = np.full((bootstrapCount + 1, len(self.agents)), np.nan)
        slopes = np.full((bootstrapCount + 1, len(self.agents)), np.nan)
        for (i, agent) in enumerate(self.agents):
            attempted = self.runCounts[i] > 0
            runs = self.runCounts[i, attempted]
            successes = self.successCounts[i, attempted]

            # Each appearance of a task brings all of that task's runs with it, which
            # are then resampled with replacement. The number of successes drawn is
            # therefore binomial, with one trial per run drawn.
            draws = taskCounts[:, attempted] * runs
            drawnSuccesses = np.vstack([successes[None, :],
                                        generator.binomial(draws[1:], successes / runs)])

            # Collapse each task to two weighted points: its successes and its failures
            x = np.concatenate([logMinutes[attempted], logMinutes[attempted]])
            y = np.concatenate([np.ones(attempted.sum()), np.zeros(attempted.sum())])
            w = weights[i, attempted]
            pointWeights = np.hstack([w * drawnSuccesses, w * (draws - drawnSuccesses)])
            (intercepts[:, i], slopes[:, i]) = fitLogistic(x, y, pointWeights)

        return HorizonFits(self.agents, intercepts[0], slopes[0], intercepts[1:], slopes[1:])

    # Returns each agent's weighted success rate within bins of task length, for
    # plotting against its fitted curve
    # BinEdges: Edges of the length bins, in human-minutes
    def binnedSuccessRates(self, agent, weighting, binEdges):
        i = self.agents.index(agent)
        attempted = self.runCounts[i] > 0
        taskWeight = self.runWeights(weighting)[i] * self.runCounts[i]
        successRate = np.divide(self.successCounts[i], self.runCounts[i],
                                out=np.zeros(len(self.taskIds)), where=attempted)
        rows = []
        for (low, high) in zip(binEdges[:-1], binEdges[1:]):
            inBin = attempted & (self.minutes >= low) & (self.minutes < high)
            if not inBin.any():
                continue
            binWeight = taskWeight[inBin].sum()
            rows.append({
                "low": low,
                "high": high,
                # Geometric mean of the task lengths in the bin, weighted like the fit
                "minutes": np.exp2(np.average(np.log2(self.minutes[inBin]), weights=taskWeight[inBin])),
                "successRate": np.average(successRate[inBin], weights=taskWeight[inBin]),
                "tasks": int(inBin.sum()),
                "runs": int(self.runCounts[i, inBin].sum()),
                "weight": binWeight,
            })
        return rows


# This class represents fitted curves for a set of agents: a point estimate from the
# original data, plus one fit per bootstrap sample
class HorizonFits:
    # Agents: List of agent names
    # Intercepts, Slopes: Point-estimate curve parameters, one per agent
    # BootstrapIntercepts, BootstrapSlopes: Arrays of shape (resamples, agents)
    def __init__(self, agents, intercepts, slopes, bootstrapIntercepts, bootstrapSlopes):
        self.agents = list(agents)
        self.intercepts = intercepts
        self.slopes = slopes
        self.bootstrapIntercepts = bootstrapIntercepts
        self.bootstrapSlopes = bootstrapSlopes

    # Returns (point estimates, bootstrap estimates) of each agent's horizon at
    # the given success rate, with shapes (agents,) and (resamples, agents)
    def horizons(self, successRate):
        return (horizonMinutes(self.intercepts, self.slopes, successRate),
                horizonMinutes(self.bootstrapIntercepts, self.bootstrapSlopes, successRate))

    # Returns the predicted success probability of one agent at each task length
    # in Minutes, as (point estimate, bootstrap estimates)
    def successCurve(self, agent, minutes):
        i = self.agents.index(agent)
        x = np.log2(np.asarray(minutes, dtype=float))
        point = sigmoid(self.intercepts[i] + self.slopes[i] * x)
        bootstrapValues = sigmoid(self.bootstrapIntercepts[:, i, None] + self.bootstrapSlopes[:, i, None] * x[None, :])
        return point, bootstrapValues

    # Returns new fits containing these agents plus the listed agents from Other.
    # Both sets of fits must have the same number of bootstrap samples; since the
    # two are resampled independently, pairing them up row by row is valid.
    def combinedWith(self, other, agents):
        if self.bootstrapSlopes.shape[0] != other.bootstrapSlopes.shape[0]:
            raise ValueError("Cannot combine fits with different numbers of bootstrap samples")
        columns = [other.agents.index(a) for a in agents]
        return HorizonFits(self.agents + list(agents),
                           np.concatenate([self.intercepts, other.intercepts[columns]]),
                           np.concatenate([self.slopes, other.slopes[columns]]),
                           np.hstack([self.bootstrapIntercepts, other.bootstrapIntercepts[:, columns]]),
                           np.hstack([self.bootstrapSlopes, other.bootstrapSlopes[:, columns]]))
