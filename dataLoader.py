# Loads the frozen copy of METR's time-horizon data stored in data/metr/.
#
# METR's Time Horizon 1.1 results are final (METR stopped updating them in
# September 2026), so the dashboard always runs on exactly these files.
# data/metr/MANIFEST.json records where each file came from and its checksum.
#
# All data loaded here was published by METR (https://metr.org) and is used
# under the CC BY 4.0 license; see data/README.md for full attribution.

import functools
import gzip
import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_ROOT / "data" / "metr"

# The two task suites METR has published run data for
# Folder: Name of the suite's folder in METR's repository (and in DATA_FOLDER)
# Label: Human-readable description for the dashboard
SUITES = {
    "TH1.1": {
        "folder": "time-horizon-1-1",
        "label": "Time Horizon 1.1 (task suite of Jan 2026)",
    },
    "TH1.0": {
        "folder": "time-horizon-1-0",
        "label": "Time Horizon 1.0 (original task suite, Mar 2025)",
    },
}

# Files in DATA_FOLDER
MANIFEST_FILE = "MANIFEST.json"
RUNS_FILE = "{folder}/runs.jsonl.gz"
RELEASE_DATES_FILE = "release_dates.yaml"
TASK_COUNTS_FILE = "task_results_1_1.yaml"
PUBLISHED_RESULTS_FILE = "benchmark_results_1_1.yaml"

# Columns of the run data that this project uses. human_source records whether
# a task's human time is derived from timed human attempts ("baseline") or is
# METR's estimate ("estimate").
RUN_COLUMNS = ["task_id", "task_family", "task_source", "human_minutes", "human_source",
               "alias", "model", "score_binarized"]
TASK_COLUMNS = ["task_family", "task_source", "human_minutes", "human_source"]

# METR's run data includes a baseline of human contractors under the name
# "human"; it is not an AI agent, so it is excluded from every fit
HUMAN_ALIAS = "human"

# A few agents' model IDs in the run data do not match METR's published table:
# GPT-5.3-Codex appears under an internal codename, and GPT-2 has no model ID
MODEL_ID_OVERRIDES = {"flamingo_2": "gpt_5_3_codex"}
ALIAS_MODEL_IDS = {"GPT-2": "gpt2"}

# Agents that METR published only as per-task counts (in TASK_COUNTS_FILE), not
# as run data, mapped to the model ID METR's published table uses for each.
# They were added to METR's time-horizons page after the run data on GitHub was
# last updated (2026-03-06).
COUNT_ONLY_MODEL_IDS = {
    "Gemini 3.1 Pro": "gemini_3_1_pro",
    "GPT-5.4": "gpt_5_4",
    "Claude Mythos Preview (early)": "claude_mythos_preview_early_inspect",
}


def readYaml(name):
    with open(DATA_FOLDER / name) as f:
        return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def loadManifest():
    with open(DATA_FOLDER / MANIFEST_FILE) as f:
        return json.load(f)


# Reads one suite's run file exactly as METR published it, minus the human baseline
# Suite: Key of SUITES (ex. "TH1.1")
def readRunFile(suite):
    path = DATA_FOLDER / RUNS_FILE.format(folder=SUITES[suite]["folder"])
    with gzip.open(path, "rt") as f:
        runs = pd.read_json(f, lines=True)
    missing = [c for c in RUN_COLUMNS if c not in runs.columns]
    if missing:
        raise ValueError(str(path) + " is missing expected columns: " + ", ".join(missing))
    return runs[runs["alias"] != HUMAN_ALIAS].reset_index(drop=True)


# Returns METR's per-task counts: a dict mapping each agent name to its release
# date and a list of tasks (task_id, human_minutes, n_successes, n_runs)
@functools.cache
def loadTaskCounts():
    return readYaml(TASK_COUNTS_FILE)["agents"]


# Expands the per-task counts of the COUNT_ONLY_MODEL_IDS agents into one row per
# run, so they go through exactly the same fit and bootstrap as every other agent.
# Only each task's run and success counts matter to the fit, so nothing is lost;
# the order of the reconstructed runs is arbitrary. Each task's family, source and
# kind of human time come from the run data, and its human time is checked
# against the counts file.
# Runs: The TH1.1 run data
def countsToRuns(runs):
    counts = loadTaskCounts()
    unexplained = set(counts) - set(runs["alias"]) - set(COUNT_ONLY_MODEL_IDS)
    if unexplained:
        raise ValueError("Agents with per-task counts but no run data or model ID: " + ", ".join(sorted(unexplained)))
    tasks = runs.groupby("task_id")[TASK_COLUMNS].first()
    rows = []
    for (agent, modelId) in COUNT_ONLY_MODEL_IDS.items():
        for task in counts[agent]["tasks"]:
            info = tasks.loc[task["task_id"]]
            if abs(info["human_minutes"] - task["human_minutes"]) > 1e-3:
                raise ValueError("Human time of " + task["task_id"] + " differs between METR's files")
            for k in range(task["n_runs"]):
                rows.append({"task_id": task["task_id"], **info.to_dict(), "alias": agent,
                             "model": modelId, "score_binarized": int(k < task["n_successes"])})
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


# Loads one task suite's runs (one row per agent attempt at a task). For TH1.1,
# this includes the runs reconstructed from METR's per-task counts.
# Suite: Key of SUITES (ex. "TH1.1")
def loadRuns(suite):
    runs = readRunFile(suite)[RUN_COLUMNS]
    if suite == "TH1.1":
        runs = pd.concat([runs, countsToRuns(runs)], ignore_index=True)
    return runs


# Returns a dict mapping each agent name to its release date (as a Timestamp).
# Release dates of the count-only agents come from METR's counts file.
def loadReleaseDates():
    dates = readYaml(RELEASE_DATES_FILE)["date"]
    counts = loadTaskCounts()
    dates.update({agent: counts[agent]["release_date"] for agent in COUNT_ONLY_MODEL_IDS})
    return {agent: pd.Timestamp(date) for (agent, date) in dates.items()}


# Loads METR's own published horizon estimates for the TH1.1 suite, keyed by
# model ID. These are only used to check this project's re-implementation.
def loadPublishedResults():
    published = readYaml(PUBLISHED_RESULTS_FILE)
    rows = []
    for (modelId, entry) in published["results"].items():
        metrics = entry["metrics"]
        rows.append({
            "modelId": modelId,
            "releaseDate": pd.Timestamp(entry["release_date"]),
            "p50": metrics["p50_horizon_length"]["estimate"],
            "p50Low": metrics["p50_horizon_length"]["ci_low"],
            "p50High": metrics["p50_horizon_length"]["ci_high"],
            "p80": metrics["p80_horizon_length"]["estimate"],
            "isFrontier": metrics.get("is_sota", False),
        })
    table = pd.DataFrame(rows)
    return table, published.get("doubling_time_in_days", {})


# Returns a dict mapping each agent name in a runs table to the model ID
# that METR's published results use for it
def agentModelIds(runs):
    pairs = runs[["alias", "model"]].drop_duplicates("alias")
    ids = {}
    for (alias, model) in zip(pairs["alias"], pairs["model"]):
        ids[alias] = ALIAS_MODEL_IDS.get(alias, MODEL_ID_OVERRIDES.get(model, model))
    return ids


# Strips the scaffold suffix METR appends to some agent names, for display
# (ex. "Claude 3.7 Sonnet (Inspect)" -> "Claude 3.7 Sonnet")
def displayName(agent):
    return agent.removesuffix(" (Inspect)")
