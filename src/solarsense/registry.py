"""Stage 9 (Member B): a small file-based model registry.

    models/<name>_v<N>.joblib     one file per saved version
    models/metadata.json          every version's metrics, plus which one is current

A new model is promoted only if it beats the current one on that model's
primary validation metric (see PRIMARY_METRICS). Rejected attempts are still
logged in metadata.json (without a model file), so the history of every
retrain is visible.

Set SOLARSENSE_MODELS_DIR to keep models somewhere else (Docker, CI, tests).

Interface used by the Prefect flow (A) and the API (D):
    save_if_better(model, name, metrics) -> bool
    load_latest(name) -> model
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from solarsense.config import ROOT

# name -> (metric key in the metrics dict, True if higher is better)
PRIMARY_METRICS: dict[str, tuple[str, bool]] = {
    "regression": ("val_rmse", False),
    "classifier": ("val_f1", True),
    "clustering": ("silhouette", True),
    # live models for the real tomorrow (train_live.py): same rules
    "regression_live": ("val_rmse", False),
    "classifier_live": ("val_f1", True),
}


def models_dir() -> Path:
    """Read at call time so tests and Docker can point it elsewhere."""
    return Path(os.environ.get("SOLARSENSE_MODELS_DIR", ROOT / "models"))


def _metadata_path(directory: Path | None = None) -> Path:
    return (directory or models_dir()) / "metadata.json"


def read_metadata(directory: Path | None = None) -> dict[str, Any]:
    path = _metadata_path(directory)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _write_metadata(meta: dict[str, Any], directory: Path) -> None:
    path = _metadata_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, default=_json_default))
    tmp.replace(path)


def _json_default(value):
    try:  # numpy numbers
        return value.item()
    except AttributeError:
        return str(value)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def primary_metric(name: str, metrics: dict, metric: str | None = None) -> tuple[str, bool]:
    """Which metric decides promotion for `name`, and whether higher is better."""
    if metric is not None:
        return metric, PRIMARY_METRICS.get(name, (metric, True))[1]
    if name in PRIMARY_METRICS:
        return PRIMARY_METRICS[name]
    raise KeyError(
        f"no primary metric known for model '{name}'; pass metric=... "
        f"(known: {sorted(PRIMARY_METRICS)})"
    )


def save_model(
    model, name: str, metrics: dict, *, directory: Path | None = None, promote: bool = True
) -> int:
    """Save `model` as the next version of `name`. Returns the version number."""
    directory = directory or models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    meta = read_metadata(directory)
    entry = meta.setdefault(name, {"current": None, "versions": [], "rejected": []})
    version = 1 + max((v["version"] for v in entry["versions"]), default=0)

    file = directory / f"{name}_v{version}.joblib"
    tmp = file.with_suffix(".tmp")
    joblib.dump(model, tmp)
    tmp.replace(file)

    entry["versions"].append(
        {"version": version, "file": file.name, "saved_at": _now(), "metrics": dict(metrics)}
    )
    if promote:
        entry["current"] = version
    _write_metadata(meta, directory)
    return version


def current_version(name: str, directory: Path | None = None) -> dict | None:
    """Metadata of the promoted version of `name`, or None if there is none."""
    entry = read_metadata(directory).get(name)
    if not entry or entry.get("current") is None:
        return None
    return next(v for v in entry["versions"] if v["version"] == entry["current"])


def save_if_better(
    model,
    name: str,
    metrics: dict,
    *,
    metric: str | None = None,
    directory: Path | None = None,
) -> bool:
    """Save and promote `model` only if it beats the current version.

    The first model of a name is always saved. Returns True if promoted.
    """
    directory = directory or models_dir()
    key, higher_is_better = primary_metric(name, metrics, metric)
    if key not in metrics:
        raise KeyError(f"metrics for '{name}' need '{key}' to decide promotion")
    new_score = float(metrics[key])

    current = current_version(name, directory)
    if current is not None and not (directory / current["file"]).exists():
        # metadata.json is in git but .joblib files are not: on a fresh clone
        # (CI, Docker, a teammate's PC) the "current" model is only a record.
        # Without this, a retrained model with the same score is rejected and
        # load_latest() then fails because the file was never written.
        current = None
    if current is not None:
        old_score = float(current["metrics"][key])
        better = new_score > old_score if higher_is_better else new_score < old_score
        if not better:
            meta = read_metadata(directory)
            meta[name]["rejected"].append(
                {
                    "tried_at": _now(),
                    "metrics": dict(metrics),
                    "reason": f"{key} {new_score:.4f} did not beat v{current['version']} "
                    f"({old_score:.4f})",
                }
            )
            _write_metadata(meta, directory)
            return False

    save_model(model, name, metrics, directory=directory, promote=True)
    return True


def load_latest(name: str, directory: Path | None = None):
    """Load the promoted (current) version of `name`."""
    directory = directory or models_dir()
    current = current_version(name, directory)
    if current is None:
        raise FileNotFoundError(
            f"no saved '{name}' model in {directory}; run the training first "
            f"(python flows/retrain.py or python -m solarsense.train_{name})"
        )
    path = directory / current["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is listed in metadata.json but missing")
    return joblib.load(path)


def model_info(directory: Path | None = None) -> dict[str, dict]:
    """Current version and metrics of every model (for the API's /model-info)."""
    info = {}
    for name in read_metadata(directory):
        current = current_version(name, directory)
        if current:
            info[name] = {
                "version": current["version"],
                "saved_at": current["saved_at"],
                "metrics": current["metrics"],
            }
    return info
