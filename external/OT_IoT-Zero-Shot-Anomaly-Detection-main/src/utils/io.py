from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_path(path: str | Path) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return get_project_root() / path_obj


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        data = yaml.safe_load(file_obj) or {}
    if not isinstance(data, dict):
        raise TypeError(f"YAML config at {path} must be a mapping")
    return data


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        data = json.load(file_obj)
    if not isinstance(data, dict):
        raise TypeError(f"JSON file at {path} must be a mapping")
    return data


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.integer, np.floating)):
        scalar = value.item()
        if isinstance(scalar, float) and not math.isfinite(scalar):
            return None
        return scalar
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file_obj:
        json.dump(_to_jsonable(payload), file_obj, ensure_ascii=False, indent=2)


def save_pickle(path: str | Path, payload: Any) -> None:
    with open(path, "wb") as file_obj:
        pickle.dump(payload, file_obj)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as file_obj:
        return pickle.load(file_obj)


def save_dataframe(path: str | Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)


def save_numpy(path: str | Path, array: np.ndarray) -> None:
    np.save(path, array)
