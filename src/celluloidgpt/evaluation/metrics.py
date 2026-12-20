# src/celluloidgpt/evaluation/metrics.py
"""Custom evaluation metrics for rating prediction."""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _group_interactions(
    user_ids: ArrayLike,
    predictions: ArrayLike,
    actual_ratings: ArrayLike,
) -> tuple[list[tuple[NDArray, NDArray]], int]:
    """Validate interactions and group predictions and ratings by user."""

    user_ids = np.asarray(user_ids)
    predictions = np.asarray(predictions, dtype=np.float64)
    actual_ratings = np.asarray(actual_ratings, dtype=np.float64)

    if user_ids.ndim != 1 or predictions.ndim != 1 or actual_ratings.ndim != 1:
        raise ValueError("All inputs must be one-dimensional arrays.")

    if not (len(user_ids) == len(predictions) == len(actual_ratings)):
        raise ValueError("All input arrays must have the same length.")

    if len(user_ids) == 0:
        raise ValueError("Cannot evaluate empty interactions.")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain non-finite values.")

    if not np.isfinite(actual_ratings).all():
        raise ValueError("Actual ratings contain non-finite values.")

    # Sort once so that each user's interactions are contiguous.
    order = np.argsort(user_ids, kind="stable")

    sorted_users = user_ids[order]
    sorted_predictions = predictions[order]
    sorted_actual = actual_ratings[order]

    boundaries = np.flatnonzero(np.diff(sorted_users)) + 1

    prediction_groups = np.split(sorted_predictions, boundaries)
    actual_groups = np.split(sorted_actual, boundaries)

    groups = list(zip(prediction_groups, actual_groups))

    return groups, len(groups)


def top_k_cumulative_negative_error(
    user_ids: ArrayLike,
    predictions: ArrayLike,
    actual_ratings: ArrayLike,
    k: int,
) -> dict[str, float | int]:
    """Measure overprediction among each user's top-K predicted films.

    Users with fewer than 2 * K test interactions are excluded.

    Returns macro-averaged cumulative error, average error per selected
    film, pooled average error per selected film, and coverage counts.
    """

    if k <= 0: raise ValueError("k must be positive.")
    groups, total_users = _group_interactions(user_ids, predictions, actual_ratings)
    cumulative_errors = []
    overprediction_counts = []
    overprediction_severities = []

    for predicted, actual in groups:
        if len(predicted) < k * 2: continue
        top_indices = np.argpartition(predicted, -k)[-k:]
        errors = np.maximum(predicted[top_indices] - actual[top_indices], 0.0)
        n_overpredicted = int(np.count_nonzero(errors > 0))
        cumulative_error = float(errors.sum())

        cumulative_errors.append(errors.sum())
        overprediction_counts.append(n_overpredicted)
        if n_overpredicted > 0:
            overprediction_severities.append(cumulative_error / n_overpredicted)

    if not cumulative_errors: raise ValueError(f"No users have at least 2 * {k} test interactions.")
    cumulative_errors = np.asarray(cumulative_errors)
    return {
        "macro_cumulative_error_at_k": float(
            np.mean(cumulative_errors)
        ),
        "macro_overprediction_severity_at_k": (
            float(np.mean(overprediction_severities))
            if overprediction_severities
            else 0.0
        ),
        "median_overpredicted_films_at_k": float(
            np.median(overprediction_counts)
        ),
        "mean_overpredicted_films_at_k": float(
            np.mean(overprediction_counts)
        ),
        "n_evaluated_users": len(cumulative_errors),
        "n_excluded_users": total_users - len(cumulative_errors),
        "n_users_with_overprediction": len(overprediction_severities),
    }


def like_dislike_confusion(
    user_ids: ArrayLike,
    predictions: ArrayLike,
    actual_ratings: ArrayLike,
    dislike_threshold: float = 2.5,
    like_threshold: float = 3.5,
) -> dict[str, float | int]:
    """Measure severe disagreements in predicted user preferences.

    A false dislike occurs when the actual rating is at least the
    like threshold but the predicted rating is below the dislike
    threshold.

    A false like occurs when the actual rating is below the dislike
    threshold but the predicted rating is at least the like threshold.

    The denominator includes all test interactions, including
    ratings in the ambiguous middle range.
    """

    if dislike_threshold >= like_threshold:
        raise ValueError(
            "dislike_threshold must be lower than like_threshold."
        )

    groups, total_users = _group_interactions(
        user_ids, predictions, actual_ratings
    )

    user_conflict_rates = []
    total_false_dislikes = 0
    total_false_likes = 0
    total_interactions = 0

    for predicted, actual in groups:
        false_dislike = ((actual >= like_threshold) & (predicted < dislike_threshold))
        false_like = ((actual < dislike_threshold) & (predicted >= like_threshold))

        false_dislikes = int(false_dislike.sum())
        false_likes = int(false_like.sum())

        interactions = len(actual)
        conflicts = false_dislikes + false_likes

        user_conflict_rates.append(conflicts / interactions)
        total_false_dislikes += false_dislikes
        total_false_likes += false_likes
        total_interactions += interactions

    macro_conflict_rate = float(np.mean(user_conflict_rates))
    micro_false_dislike_rate = total_false_dislikes / total_interactions
    micro_false_like_rate = total_false_likes / total_interactions

    return {
        "macro_conflict_rate": macro_conflict_rate,
        "micro_conflict_rate": (micro_false_dislike_rate + micro_false_like_rate),
        "macro_false_dislike_rate": float(
            np.mean([
                int((
                    (actual >= like_threshold)
                    & (predicted < dislike_threshold)
                ).sum()) / len(actual)
                for predicted, actual in groups
            ])
        ),
        "macro_false_like_rate": float(
            np.mean([
                int((
                    (actual < dislike_threshold)
                    & (predicted >= like_threshold)
                ).sum()) / len(actual)
                for predicted, actual in groups
            ])
        ),
        "micro_false_dislike_rate": float(micro_false_dislike_rate),
        "micro_false_like_rate": float(micro_false_like_rate),
        "n_users": total_users,
        "n_interactions": total_interactions,
    }
