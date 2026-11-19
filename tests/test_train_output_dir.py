"""Training must not write into the directory the API serves from.

api/app.py falls back to models/best_model.pt when DDI_CHECKPOINT and the
runs_kaggle checkpoints are missing, so `train.py --output_dir models` used to
swap the deployed model as a side effect of a local experiment.
"""
import subprocess
import sys

import train


def test_served_model_dir_matches_the_api_fallback():
    api_source = open("api/app.py").read()
    assert f"{train.SERVED_MODEL_DIR}/best_model.pt" in api_source


def test_training_into_the_served_dir_is_refused():
    result = subprocess.run(
        [sys.executable, "train.py", "--output_dir", "models", "--epochs", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "silently swaps the deployed model" in result.stderr


def test_trailing_slash_does_not_bypass_the_guard():
    result = subprocess.run(
        [sys.executable, "train.py", "--output_dir", "models/", "--epochs", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "silently swaps the deployed model" in result.stderr
