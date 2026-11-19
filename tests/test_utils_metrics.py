"""Coverage for src/utils.py — the seeding and metric helpers every run depends on.

The audit found this module at 29% line coverage despite `calculate_metrics`
producing every number that appears in the reports and `set_seed` being the
only reproducibility mechanism in the pipeline.
"""

from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import calculate_metrics, get_device, set_seed


class TestSetSeed:
    def test_python_rng_is_reproducible(self) -> None:
        set_seed(123)
        first = [random.random() for _ in range(5)]
        set_seed(123)
        assert [random.random() for _ in range(5)] == first

    def test_numpy_rng_is_reproducible(self) -> None:
        set_seed(7)
        first = np.random.rand(5)
        set_seed(7)
        np.testing.assert_array_equal(np.random.rand(5), first)

    def test_different_seeds_diverge(self) -> None:
        set_seed(1)
        a = np.random.rand(10)
        set_seed(2)
        assert not np.array_equal(np.random.rand(10), a)

    def test_torch_rng_is_reproducible(self) -> None:
        torch = pytest.importorskip("torch")
        set_seed(99)
        first = torch.rand(5)
        set_seed(99)
        assert torch.equal(torch.rand(5), first)

    def test_sets_pythonhashseed_env_var(self) -> None:
        """Documents behaviour, not a guarantee.

        `PYTHONHASHSEED` only affects hash randomization when it is set before
        the interpreter starts, so assigning it here cannot change the running
        process. It is harmless because the dataset splits key on md5 rather
        than on `hash()`, but it must not be read as a reproducibility
        guarantee.
        """
        set_seed(4242)
        assert os.environ["PYTHONHASHSEED"] == "4242"


class TestGetDevice:
    def test_returns_a_usable_device(self) -> None:
        torch = pytest.importorskip("torch")
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in {"cuda", "mps", "cpu"}

    def test_tensor_can_be_moved_to_it(self) -> None:
        torch = pytest.importorskip("torch")
        assert torch.zeros(2).to(get_device()).shape == (2,)


class TestCalculateMetrics:
    def test_perfect_separation(self) -> None:
        metrics = calculate_metrics([0, 0, 1, 1], [0.01, 0.2, 0.8, 0.99])
        assert metrics["auroc"] == pytest.approx(1.0)
        assert metrics["auprc"] == pytest.approx(1.0)
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert metrics["precision"] == pytest.approx(1.0)
        assert metrics["recall"] == pytest.approx(1.0)

    def test_inverted_scores_give_zero_auroc(self) -> None:
        metrics = calculate_metrics([0, 0, 1, 1], [0.99, 0.8, 0.2, 0.01])
        assert metrics["auroc"] == pytest.approx(0.0)

    def test_all_keys_are_finite_floats(self) -> None:
        metrics = calculate_metrics([0, 1, 0, 1, 1], [0.3, 0.6, 0.55, 0.4, 0.9])
        assert set(metrics) == {
            "auroc",
            "auprc",
            "accuracy",
            "f1",
            "precision",
            "recall",
        }
        for key, value in metrics.items():
            assert isinstance(value, float), key
            assert math.isfinite(value), key

    def test_threshold_shifts_only_the_binary_metrics(self) -> None:
        y_true = [0, 0, 1, 1]
        y_prob = [0.1, 0.45, 0.55, 0.9]
        strict = calculate_metrics(y_true, y_prob, threshold=0.8)
        lenient = calculate_metrics(y_true, y_prob, threshold=0.2)
        assert strict["auroc"] == pytest.approx(lenient["auroc"])
        assert strict["recall"] == pytest.approx(0.5)
        assert lenient["recall"] == pytest.approx(1.0)

    def test_threshold_is_inclusive_at_the_boundary(self) -> None:
        metrics = calculate_metrics([0, 1], [0.5, 0.5], threshold=0.5)
        assert metrics["recall"] == pytest.approx(1.0)

    def test_accepts_lists_and_numpy_alike(self) -> None:
        y_true = [0, 1, 0, 1]
        y_prob = [0.2, 0.8, 0.3, 0.7]
        as_lists = calculate_metrics(y_true, y_prob)
        as_arrays = calculate_metrics(np.array(y_true), np.array(y_prob))
        assert as_lists == as_arrays

    @pytest.mark.parametrize("labels", [[1, 1, 1], [0, 0, 0, 0], [1]])
    def test_single_class_raises_instead_of_scoring_half(self, labels: list[int]) -> None:
        """A degenerate eval set must fail loud, not look like chance level."""
        with pytest.raises(ValueError, match="degenerate evaluation set"):
            calculate_metrics(labels, [0.5] * len(labels))

    def test_zero_division_is_reported_as_zero_not_nan(self) -> None:
        """No sample crosses the threshold, so precision has no denominator."""
        metrics = calculate_metrics([0, 1, 0, 1], [0.1, 0.2, 0.05, 0.3], threshold=0.9)
        assert metrics["precision"] == pytest.approx(0.0)
        assert metrics["f1"] == pytest.approx(0.0)
        assert metrics["recall"] == pytest.approx(0.0)
