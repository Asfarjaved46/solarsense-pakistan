"""Model registry tests: versioning, promotion only if better, loading."""

from __future__ import annotations

import pytest

from solarsense import registry


class Dummy:
    def __init__(self, tag):
        self.tag = tag


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARSENSE_MODELS_DIR", str(tmp_path))
    return tmp_path


def test_first_model_is_always_saved(models):
    assert registry.save_if_better(Dummy("a"), "regression", {"val_rmse": 0.6})
    assert (models / "regression_v1.joblib").exists()
    assert registry.load_latest("regression").tag == "a"


def test_worse_model_is_rejected_and_logged(models):
    registry.save_if_better(Dummy("a"), "regression", {"val_rmse": 0.6})
    assert not registry.save_if_better(Dummy("b"), "regression", {"val_rmse": 0.7})
    assert not (models / "regression_v2.joblib").exists()
    meta = registry.read_metadata()
    assert meta["regression"]["current"] == 1
    assert "did not beat v1" in meta["regression"]["rejected"][0]["reason"]
    assert registry.load_latest("regression").tag == "a"


def test_better_model_is_promoted_as_new_version(models):
    registry.save_if_better(Dummy("a"), "regression", {"val_rmse": 0.6})
    assert registry.save_if_better(Dummy("b"), "regression", {"val_rmse": 0.5})
    assert registry.current_version("regression")["version"] == 2
    assert registry.load_latest("regression").tag == "b"


def test_equal_score_does_not_replace(models):
    registry.save_if_better(Dummy("a"), "regression", {"val_rmse": 0.6})
    assert not registry.save_if_better(Dummy("b"), "regression", {"val_rmse": 0.6})


def test_higher_is_better_for_classifier(models):
    registry.save_if_better(Dummy("a"), "classifier", {"val_f1": 0.5})
    assert registry.save_if_better(Dummy("b"), "classifier", {"val_f1": 0.6})
    assert not registry.save_if_better(Dummy("c"), "classifier", {"val_f1": 0.55})
    assert registry.load_latest("classifier").tag == "b"


def test_models_are_tracked_separately(models):
    registry.save_if_better(Dummy("r"), "regression", {"val_rmse": 0.6})
    registry.save_if_better(Dummy("c"), "classifier", {"val_f1": 0.4})
    assert set(registry.model_info()) == {"regression", "classifier"}
    assert registry.model_info()["regression"]["metrics"] == {"val_rmse": 0.6}


def test_missing_primary_metric_raises(models):
    with pytest.raises(KeyError, match="val_rmse"):
        registry.save_if_better(Dummy("a"), "regression", {"val_mae": 0.4})


def test_unknown_model_name_needs_explicit_metric(models):
    with pytest.raises(KeyError, match="no primary metric"):
        registry.save_if_better(Dummy("a"), "mystery", {"score": 1.0})
    assert registry.save_if_better(Dummy("a"), "mystery", {"score": 1.0}, metric="score")


def test_load_latest_without_models_is_clear(models):
    with pytest.raises(FileNotFoundError, match="no saved 'regression' model"):
        registry.load_latest("regression")


def test_save_model_keeps_numbering(models):
    assert registry.save_model(Dummy("a"), "regression", {"val_rmse": 1.0}) == 1
    assert registry.save_model(Dummy("b"), "regression", {"val_rmse": 2.0}, promote=False) == 2
    assert registry.current_version("regression")["version"] == 1


def test_missing_model_file_does_not_block_saving(tmp_path):
    """Fresh clone: metadata.json lists v1 but the .joblib file is not in git."""
    from solarsense.registry import load_latest, save_if_better

    assert save_if_better({"w": 1}, "regression", {"val_rmse": 0.86}, directory=tmp_path)
    (tmp_path / "regression_v1.joblib").unlink()  # what a fresh clone looks like

    # same score as the recorded v1: must still be saved, or the API cannot load anything
    assert save_if_better({"w": 2}, "regression", {"val_rmse": 0.86}, directory=tmp_path)
    assert load_latest("regression", directory=tmp_path) == {"w": 2}
