import numpy as np
from aeon.distances import pairwise_distance
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from coursework3_setup import load_resample, DTW_WINDOWS
from part_b import score_grid

resample = 0
X_train, y_train, X_test, y_test = load_resample("GunPoint", resample)

# Strategy 1: Full Window DTW
full_distances = pairwise_distance(X_test, X_train, method="dtw", window=1.0)

# Strategy 2: Tuned DTW
loocv_scores, dtw_loocv_predictions = score_grid(X_train, y_train, "dtw")
best_index = np.argmax(loocv_scores)
best_window = DTW_WINDOWS[best_index]
predictions_by_window = {}

# Compute test predictions for each window
for window in DTW_WINDOWS:
    distances = pairwise_distance(X_test, X_train, method="dtw", window=window)
    predictions_by_window[window] = y_train[np.argmin(distances, axis=1)]

tuned_predictions = predictions_by_window[best_window]
tuned_dtw = {
    "params": {"window": best_window},
    "loocv_accuracy": loocv_scores[best_index],
    "loocv_predictions": dtw_loocv_predictions[best_index],
    "test_predictions": tuned_predictions,
}
full_predictions = predictions_by_window[DTW_WINDOWS[-1]]

# Strategy 3: Grid Ensemble
votes = np.stack(list(predictions_by_window.values()))
classes = np.unique(y_train)
vote_counts = np.stack([(votes == label).sum(axis=0) for label in classes])
grid_predictions = classes[np.argmax(vote_counts, axis=0)]

# Strategy 4: Top-m ensemble
m = 3
ranked_indices = np.argsort(-np.array(loocv_scores), kind="stable")
top_windows = [DTW_WINDOWS[i] for i in ranked_indices[:m]]

top_votes = np.stack([predictions_by_window[w] for w in top_windows])
top_vote_counts = np.stack([(top_votes == label).sum(axis=0) for label in classes])
top_m_predictions = classes[np.argmax(top_vote_counts, axis=0)]

# Strategy 5: Bagged DTW
rng = np.random.default_rng(resample)
n_train = len(y_train)
bag_votes = []

for _ in range(len(DTW_WINDOWS)):
    sample = np.sort(rng.choice(n_train, size=n_train, replace=True))
    nearest_in_sample = np.argmin(full_distances[:, sample], axis=1)
    bag_votes.append(y_train[sample[nearest_in_sample]])

bag_votes = np.stack(bag_votes)
bag_counts = np.stack([(bag_votes == label).sum(axis=0) for label in classes])
bagged_predictions = classes[np.argmax(bag_counts, axis=0)]

strategies = {
    "A_full": full_predictions,
    "A_tuned": tuned_predictions,
    "A_grid": grid_predictions,
    "A_top_m": top_m_predictions,
    "A_bagged": bagged_predictions,
}

for strategy, predictions in strategies.items():
    accuracy = accuracy_score(y_test, predictions)
    balanced = balanced_accuracy_score(y_test, predictions)
    print(f"{strategy:10s}  accuracy={accuracy:.4f}  balanced_accuracy={balanced:.4f}")
