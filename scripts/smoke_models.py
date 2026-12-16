"""Train tiny models on the test fixtures and save them to the registry (Member D).

Used by CI to build and test the Docker image on pull requests in about a
minute, without the real data. The models are only good enough to check that
the image starts and answers; they only know the fixture cities (Lahore, Quetta).

    python scripts/smoke_models.py
"""

from __future__ import annotations

from solarsense import train_classifier, train_clustering, train_regression
from solarsense.config import FIXTURES_DIR
from solarsense.features import build_features
from solarsense.registry import models_dir, save_model
from solarsense.validate import load_raw, validate_frame


def main() -> None:
    clean, _ = validate_frame(load_raw(FIXTURES_DIR))
    features = build_features(clean)
    for name, trainer in [
        ("regression", train_regression),
        ("classifier", train_classifier),
        ("clustering", train_clustering),
    ]:
        model, metrics = trainer.train(features=features, clean=clean, smoke=True, write=False)
        version = save_model(model, name, metrics)
        print(f"{name}: smoke model saved as v{version} in {models_dir()}")
    from solarsense import train_live

    for name, (model, metrics) in train_live.train(features, smoke=True, write=False).items():
        version = save_model(model, name, metrics)
        print(f"{name}: smoke model saved as v{version} in {models_dir()}")


if __name__ == "__main__":
    main()
