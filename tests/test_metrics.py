
import numpy as np
import pytest

from celluloidgpt.evaluation.metrics import (
    like_dislike_confusion,
    top_k_cumulative_negative_error,
)


def test_top_k_cumulative_negative_error():
    # Users 1 and 2 have at least 2K=6 interactions.
    # User 3 has only 5 and should be excluded.
    users = np.repeat([1, 2, 3], [8, 6, 5])

    predictions = np.array([
        # User 1: top 3 predictions are 4.9, 4.8, 4.7
        4.9, 4.8, 4.7, 4.5, 4.0, 3.5, 3.0, 2.0,

        # User 2: top 3 predictions are 5.0, 4.6, 4.5
        5.0, 4.6, 4.5, 4.2, 3.5, 2.0,

        # User 3: excluded because it has fewer than 6 interactions
        4.9, 4.8, 4.7, 4.6, 4.5,
    ])

    actual = np.array([
        # User 1: overprediction errors = 0.4, 2.3, 0.2
        4.5, 2.5, 4.5, 4.0, 3.8, 3.0, 2.5, 1.5,

        # User 2: overprediction errors = 1.0, 0.6, 0.5
        4.0, 4.0, 4.0, 3.5, 3.0, 1.5,

        # User 3: irrelevant to the metric because excluded
        4.0, 3.5, 3.0, 2.5, 2.0,
    ])

    result = top_k_cumulative_negative_error(
        users, predictions, actual, k=3
    )

    # User 1: 0.4 + 2.3 + 0.2 = 2.9
    # User 2: 1.0 + 0.6 + 0.5 = 2.1
    # Macro cumulative error = (2.9 + 2.1) / 2 = 2.5
    assert result["macro_cumulative_error_at_k"] == pytest.approx(2.5)
    assert result["n_evaluated_users"] == 2
    assert result["n_excluded_users"] == 1
    assert result["macro_overprediction_severity_at_k"] == pytest.approx(
        (2.9 / 3 + 2.1 / 3) / 2
    )
    assert result["median_overpredicted_films_at_k"] == pytest.approx(3.0)
    assert result["mean_overpredicted_films_at_k"] == pytest.approx(3.0)
    assert result["n_users_with_overprediction"] == 2


def test_like_dislike_confusion():
    users = np.repeat([1, 2, 3], [8, 6, 5])

    predictions = np.array([
        4.9, 4.8, 4.7, 4.5, 4.0, 3.5, 3.0, 2.0,
        5.0, 4.6, 4.5, 4.2, 3.5, 2.0,
        4.9, 4.8, 4.7, 4.6, 4.5,
    ])

    actual = np.array([
        4.5, 2.5, 4.5, 4.0, 3.8, 3.0, 2.5, 1.5,
        4.0, 4.0, 4.0, 3.5, 3.0, 1.5,
        4.0, 3.5, 3.0, 2.5, 2.0,
    ])

    result = like_dislike_confusion(users, predictions, actual)

    # False likes:
    # User 1: prediction >= 3.5, actual < 2.5 -> 0
    # User 2: prediction >= 3.5, actual < 2.5 -> 0
    # User 3: prediction >= 3.5, actual < 2.5 -> 1
    #
    # False dislikes:
    # None.
    #
    # Macro rate = (0/8 + 0/6 + 1/5) / 3 = 1/15
    # Micro rate = 1/19
    assert result["macro_conflict_rate"] == pytest.approx(1 / 15)
    assert result["micro_conflict_rate"] == pytest.approx(1 / 19)
    assert result["micro_false_like_rate"] == pytest.approx(1 / 19)
    assert result["micro_false_dislike_rate"] == pytest.approx(0.0)


def test_top_k_excludes_users_with_fewer_than_twice_k_interactions():
    users = np.repeat([1, 2, 3], [6, 5, 8])
    predictions = np.linspace(2.0, 5.0, len(users))
    actual = np.linspace(1.5, 4.5, len(users))

    result = top_k_cumulative_negative_error(
        users, predictions, actual, k=3
    )

    # User 1 has exactly 2K interactions and is eligible.
    # User 2 has fewer than 2K and is excluded.
    # User 3 has more than 2K and is eligible.
    assert result["n_evaluated_users"] == 2
    assert result["n_excluded_users"] == 1


def test_top_k_raises_if_no_eligible_users():
    users = np.repeat([1, 2], [5, 4])
    predictions = np.linspace(2.0, 5.0, len(users))
    actual = np.linspace(1.5, 4.5, len(users))

    with pytest.raises(ValueError):
        top_k_cumulative_negative_error(
            users, predictions, actual, k=3
        )
