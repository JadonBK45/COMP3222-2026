"""Run the 200 coursework splits and write results.csv, resuming completed splits."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from aeon.distances import pairwise_distance
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from coursework3_greedy import greedy_select
from coursework3_setup import DATASETS, DISTANCES, DTW_WINDOWS, GRIDS, N_RESAMPLES, load_resample
from part_b import build_candidate_pool, score_grid


COLUMNS = ("dataset", "resample", "strategy", "accuracy", "balanced_accuracy",
           "train_time", "predict_time", "n_classifiers", "selected")
TOP_M = 3
N_JOBS = 6
STRATEGIES = ("A_full", "A_tuned", "A_grid", "A_top_m", "A_bagged",
              "B_best", "B_full", "B_weighted", "B_greedy")


def warm_up_distances():
    """Compile both train-train and test-train calls before measuring wall time."""
    rng = np.random.default_rng(0)
    train = rng.normal(size=(3, 1, 16))
    test = rng.normal(size=(2, 1, 16))
    for distance in DISTANCES:
        params = GRIDS[distance][0]
        pairwise_distance(train, method=distance, n_jobs=N_JOBS, **params)
        pairwise_distance(test, train, method=distance, n_jobs=N_JOBS, **params)


def vote(members, classes, weights=None):
    votes = np.stack(members)
    if weights is None:
        counts = np.stack([(votes == label).sum(axis=0) for label in classes])
    else:
        counts = np.stack([((votes == label) * weights[:, None]).sum(axis=0)
                           for label in classes])
    return classes[np.argmax(counts, axis=0)]


def run_split(dataset, resample):
    """Evaluate one split on the archive scale. Charge shared work to each user."""
    X_train, y_train, X_test, y_test = load_resample(dataset, resample)
    classes = np.unique(y_train)
    rows = []

    def record(strategy, selected, predictions, train_time, predict_time):
        rows.append({
            "dataset": dataset, "resample": resample, "strategy": strategy,
            "accuracy": f"{accuracy_score(y_test, predictions):.4f}",
            "balanced_accuracy": f"{balanced_accuracy_score(y_test, predictions):.4f}",
            "train_time": f"{train_time:.9f}", "predict_time": f"{predict_time:.9f}",
            "n_classifiers": len(selected), "selected": "+".join(map(str, selected)),
        })

    def record_vote(strategy, candidates, selected, train_time, weights=None):
        start = perf_counter()
        members = [candidates[key]["test_predictions"] for key in selected]
        predictions = members[0] if len(members) == 1 else vote(members, classes, weights)
        vote_time = perf_counter() - start
        predict_time = sum(candidates[key]["predict_time"] for key in selected) + vote_time
        record(strategy, selected, predictions, train_time, predict_time)

    # Part A. Only tuned and top-m DTW need the training grid.
    start = perf_counter()
    scores, train_predictions = score_grid(X_train, y_train, "dtw", n_jobs=N_JOBS)
    grid_train_time = perf_counter() - start
    start = perf_counter()
    best_index = np.argmax(scores)
    best_window = DTW_WINDOWS[best_index]
    tuned_time = grid_train_time + (perf_counter() - start)
    start = perf_counter()
    ranked = np.argsort(-np.asarray(scores), kind="stable")
    top_windows = [DTW_WINDOWS[index] for index in ranked[:TOP_M]]
    top_time = grid_train_time + (perf_counter() - start)

    windows = {}
    full_window = DTW_WINDOWS[-1]
    for window in DTW_WINDOWS:
        start = perf_counter()
        matrix = pairwise_distance(X_test, X_train, method="dtw", window=window, n_jobs=N_JOBS)
        matrix_time = perf_counter() - start
        predictions = y_train[np.argmin(matrix, axis=1)]
        windows[window] = {"test_predictions": predictions, "predict_time": perf_counter() - start}
        if window == full_window:
            full_matrix, full_matrix_time = matrix, matrix_time

    record_vote("A_full", windows, [full_window], 0.0)
    record_vote("A_tuned", windows, [best_window], tuned_time)
    record_vote("A_grid", windows, DTW_WINDOWS, 0.0)
    record_vote("A_top_m", windows, top_windows, top_time)

    start = perf_counter()
    rng = np.random.default_rng(resample)
    samples = [np.sort(rng.choice(len(y_train), size=len(y_train), replace=True))
               for _ in DTW_WINDOWS]
    bag_train_time = perf_counter() - start
    start = perf_counter()
    bag_votes = []
    for sample in samples:
        nearest = np.argmin(full_matrix[:, sample], axis=1)
        bag_votes.append(y_train[sample[nearest]])
    bag_predictions = vote(bag_votes, classes)
    record("A_bagged", [full_window] * len(samples), bag_predictions,
           bag_train_time, full_matrix_time + (perf_counter() - start))

    # Part B. Every strategy pays for tuning the pool. Only voters incur prediction cost.
    tuned_dtw = dict(windows[best_window], params={"window": best_window},
                     loocv_accuracy=scores[best_index], loocv_predictions=train_predictions[best_index],
                     train_time=tuned_time)
    pool = build_candidate_pool(X_train, y_train, X_test, tuned_dtw=tuned_dtw, n_jobs=N_JOBS)
    pool_time = sum(candidate["train_time"] for candidate in pool.values())
    start = perf_counter()
    best = max(pool, key=lambda name: pool[name]["loocv_accuracy"])
    record_vote("B_best", pool, [best], pool_time + (perf_counter() - start))
    record_vote("B_full", pool, DISTANCES, pool_time)

    start = perf_counter()
    weights = np.array([np.count_nonzero(pool[name]["loocv_predictions"] == y_train)
                        for name in DISTANCES])
    record_vote("B_weighted", pool, DISTANCES, pool_time + (perf_counter() - start), weights)

    start = perf_counter()
    loocv_votes = np.stack([pool[name]["loocv_predictions"] for name in DISTANCES])
    selected, _ = greedy_select(loocv_votes, y_train, classes)
    names = [DISTANCES[index] for index in selected]
    record_vote("B_greedy", pool, names, pool_time + (perf_counter() - start))
    return rows


def write_csv(destination, rows):
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)


def read_checkpoint(path, dataset, resample):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Unexpected header in {path}")
    if [row["strategy"] for row in rows] != list(STRATEGIES):
        raise ValueError(f"Incomplete or duplicate strategies in {path}")
    for row in rows:
        n = int(row["n_classifiers"])
        if (row["dataset"] != dataset or int(row["resample"]) != resample
                or not 1 <= n <= len(DTW_WINDOWS) or len(row["selected"].split("+")) != n
                or not all(0 <= float(row[key]) <= 1 for key in ("accuracy", "balanced_accuracy"))
                or not all(math.isfinite(float(row[key])) and float(row[key]) >= 0
                           for key in ("train_time", "predict_time"))):
            raise ValueError(f"Invalid {row['strategy']} row in {path}")
    return rows


def main():
    destination = Path(__file__).with_name("results.csv")
    checkpoints = destination.parent / f".results_raw_m{TOP_M}_jobs{N_JOBS}"
    checkpoints.mkdir(exist_ok=True)
    splits = [(dataset, resample) for dataset in DATASETS for resample in range(N_RESAMPLES)]
    # Recheck the pilot first under the same timing conditions as the full experiment.
    run_order = sorted(splits, key=lambda split: split != ("GunPoint", 0))
    warm_up_distances()
    for index, (dataset, resample) in enumerate(run_order, start=1):
        path = checkpoints / f"{dataset}_{resample}.csv"
        if path.exists():
            read_checkpoint(path, dataset, resample)
            continue
        start = perf_counter()
        rows = run_split(dataset, resample)
        write_csv(path, rows)
        read_checkpoint(path, dataset, resample)
        print(f"{index}/{len(splits)}  {dataset} {resample}  {perf_counter() - start:.1f}s", flush=True)

    rows = []
    for dataset, resample in splits:
        rows.extend(read_checkpoint(checkpoints / f"{dataset}_{resample}.csv", dataset, resample))
    write_csv(destination, rows)
    print(f"Wrote {len(rows)} rows to {destination}", flush=True)


if __name__ == "__main__":
    main()
