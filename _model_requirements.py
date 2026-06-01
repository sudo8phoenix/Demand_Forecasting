from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_feature_file(path: Path) -> list[str]:
    if not path.exists() or not path.is_file():
        return []
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("feature_cols", "features", "feature_names", "columns"):
                value = data.get(key)
                if isinstance(value, list):
                    return [str(item) for item in value if str(item).strip()]
        if isinstance(data, list):
            return [str(item) for item in data if str(item).strip()]
        return []

    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1 and "," in lines[0]:
        return [part.strip() for part in lines[0].split(",") if part.strip()]
    if lines[0].lower() in {"feature", "features", "feature_name", "feature_names", "column", "columns"}:
        lines = lines[1:]
    return [line.split(",", 1)[0].strip() for line in lines if line.split(",", 1)[0].strip()]


def nearby_feature_files(model_path: Path) -> list[Path]:
    parent = model_path.parent if model_path.is_file() else model_path
    candidates = []
    if model_path.is_file():
        candidates.extend(
            [
                model_path.with_name(f"{model_path.stem}_features.csv"),
                model_path.with_name(f"{model_path.stem}_features.txt"),
                model_path.with_name(f"{model_path.stem}_features.json"),
            ]
        )
    candidates.extend(
        [
            parent / "feature_columns.csv",
            parent / "features.csv",
            parent / "features.txt",
            parent / "features.json",
            parent / "schema.json",
        ]
    )
    candidates.extend(sorted(parent.glob("*features.csv")))
    candidates.extend(sorted(parent.glob("*features.txt")))
    candidates.extend(sorted(parent.glob("*features.json")))
    seen: set[str] = set()
    unique = []
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            unique.append(candidate)
    return unique


def coerce_feature_names(value: Any) -> list[str]:
    if value is None:
        return []
    if callable(value):
        try:
            value = value()
        except Exception:
            return []
    try:
        return [str(item) for item in list(value) if str(item).strip()]
    except Exception:
        return []


def infer_model_features(model: Any) -> tuple[list[str], str]:
    for attr in ("feature_name_", "feature_names_in_", "feature_names"):
        names = coerce_feature_names(getattr(model, attr, None))
        if names:
            return names, attr

    booster = getattr(model, "booster_", None)
    if booster is None and hasattr(model, "get_booster"):
        try:
            booster = model.get_booster()
        except Exception:
            booster = None
    if booster is not None:
        for attr in ("feature_name", "feature_names"):
            names = coerce_feature_names(getattr(booster, attr, None))
            if names:
                return names, f"booster.{attr}"

    if isinstance(model, dict):
        for key in ("feature_cols", "features", "feature_names"):
            names = coerce_feature_names(model.get(key))
            if names:
                return names, f"bundle.{key}"
        config = model.get("config")
        if isinstance(config, dict):
            for key in ("feature_cols", "features", "feature_names"):
                names = coerce_feature_names(config.get(key))
                if names:
                    return names, f"bundle.config.{key}"

    return [], ""


def inspect_pkl(model_path: Path) -> dict[str, Any]:
    import joblib

    model = joblib.load(model_path)
    features, source = infer_model_features(model)
    sidecars = []
    for feature_file in nearby_feature_files(model_path):
        sidecar_features = read_feature_file(feature_file)
        sidecars.append(
            {
                "path": str(feature_file),
                "name": feature_file.name,
                "feature_count": len(sidecar_features),
                "features": sidecar_features,
            }
        )
        if not features and sidecar_features:
            features = sidecar_features
            source = f"sidecar:{feature_file.name}"

    return {
        "ok": True,
        "artifact_type": "pkl",
        "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "feature_source": source or None,
        "feature_count": len(features),
        "features": features,
        "sidecar_feature_files": sidecars,
        "n_features_in": getattr(model, "n_features_in_", None),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    model_path = Path(args.model)
    try:
        print(json.dumps(inspect_pkl(model_path), default=str))
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "artifact_type": "pkl",
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
        )


if __name__ == "__main__":
    main()
