"""Tune one 1-NN candidate per distance for Part B."""

from time import perf_counter

import numpy as np
from aeon.distances import pairwise_distance

from coursework3_greedy import greedy_select
from coursework3_setup import DISTANCES, GRIDS, load_resample


def score_grid(X_train, y_train, distance, *, n_jobs=1):
    """Return each setting's LOOCV score and predictions in supplied grid order."""
    scores = []
    predictions_by_setting = []
    for params in GRIDS[distance]:
        matrix = pairwise_distance(X_train, method=distance, n_jobs=n_jobs, **params)
        np.fill_diagonal(matrix, np.inf)
        predictions = y_train[np.argmin(matrix, axis=1)]
        scores.append(np.mean(predictions == y_train))
        predictions_by_setting.append(predictions)
    return scores, predictions_by_setting


def build_candidate_pool(X_train, y_train, X_test, *, tuned_dtw=None, n_jobs=1):
    """Build the ordered pool, optionally reusing Part A's DTW on this split."""
    pool = {}
    for distance in DISTANCES:
        if distance == "dtw" and tuned_dtw is not None:
            pool[distance] = tuned_dtw
            continue

        start = perf_counter()
        scores, predictions = score_grid(X_train, y_train, distance, n_jobs=n_jobs)
        best_index = np.argmax(scores)  # First maximum wins a grid tie.
        params = GRIDS[distance][best_index]
        train_time = perf_counter() - start
        start = perf_counter()
        test_distances = pairwise_distance(X_test, X_train, method=distance, n_jobs=n_jobs, **params)
        test_predictions = y_train[np.argmin(test_distances, axis=1)]
        predict_time = perf_counter() - start
        pool[distance] = {
            "params": params,
            "loocv_accuracy": scores[best_index],
            "loocv_predictions": predictions[best_index],
            "test_predictions": test_predictions,
            "train_time": train_time,
            "predict_time": predict_time,
        }
    return pool


if __name__ == "__main__":
    X_train, y_train, X_test, _ = load_resample("GunPoint", 0)
    pool = build_candidate_pool(X_train, y_train, X_test)
    
    # Strategy 1: Best Distance
    best_distance = max(pool, key=lambda name: pool[name]["loocv_accuracy"])
    best_predictions = pool[best_distance]["test_predictions"]
    print("B_best:", best_distance, best_predictions.shape)

    # Strategy 2: Full Pool Equal Voting
    votes = np.stack([candidate["test_predictions"] for candidate in pool.values()])
    classes = np.unique(y_train)
    vote_counts = np.stack([(votes == label).sum(axis=0) for label in classes])
    full_predictions = classes[np.argmax(vote_counts, axis=0)]

    print("B_full votes:", votes.shape)
    print("First test series:", votes[:, 0], "->", full_predictions[0])

    # Strategy 3: Weighted Full Pool by LOOCV accuracy
    weights = np.array([
        np.count_nonzero(candidate["loocv_predictions"] == y_train)
        for candidate in pool.values()
    ])

    weighted_totals = np.stack([
        ((votes == label) * weights[:, None]).sum(axis=0)
        for label in classes
    ])
    weighted_predictions = classes[np.argmax(weighted_totals, axis=0)]

    print("Correct LOOCV predictions per candidate:", weights)
    print("B_weighted predictions:", weighted_predictions.shape)

    # Strategy 4: Greedy selection on training LOOCV predictions
    loocv_votes = np.stack([candidate["loocv_predictions"] for candidate in pool.values()])
    selected, selection_scores = greedy_select(loocv_votes, y_train, classes)
    selected_distances = [DISTANCES[index] for index in selected]

    greedy_votes = votes[selected]
    greedy_counts = np.stack([(greedy_votes == label).sum(axis=0) for label in classes])
    greedy_predictions = classes[np.argmax(greedy_counts, axis=0)]
    print("B_greedy:", selected_distances, greedy_predictions.shape)

    for distance, candidate in pool.items():
        print(f"{distance:10s}  LOOCV={candidate['loocv_accuracy']:.2%}  "
              f"params={candidate['params']}")
