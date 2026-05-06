from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import pandas as pd

from preprocessing.schema_map import alias_lookup, get_missing_required_columns, normalize_column_name


TEXT_FILE_PATTERNS = ("*.csv", "*.binetflow")


def _extract_scenario_id(path: Path) -> str:
    parent_name = str(path.parent.name).strip()
    if not parent_name:
        return ""
    match = re.search(r"(\d+)", parent_name)
    if match:
        return match.group(1)
    stem_match = re.search(r"(\d+)", path.stem)
    if stem_match:
        return stem_match.group(1)
    return parent_name


def _read_delimited_with_fallback(path: Path) -> pd.DataFrame:
    encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            frame = pd.read_csv(path, low_memory=False, encoding=encoding)
            frame["source_file"] = str(path)
            frame["source_stem"] = str(path.stem)
            frame["scenario_id"] = _extract_scenario_id(path)
            return frame
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        getattr(last_error, "encoding", "unknown"),
        getattr(last_error, "object", b""),
        getattr(last_error, "start", 0),
        getattr(last_error, "end", 0),
        f"Unable to decode tabular file {path}",
    )


def discover_input_paths(data_cfg: dict) -> list[Path]:
    raw_value = data_cfg.get("raw_csv")
    if raw_value:
        if isinstance(raw_value, (list, tuple)):
            valid_items = [item for item in raw_value if item]
            if valid_items:
                return [Path(item) for item in valid_items]
        else:
            return [Path(raw_value)]

    raw_root = data_cfg.get("raw_root")
    if raw_root:
        raw_root = Path(raw_root)
        file_pattern = str(data_cfg.get("file_pattern", "*.csv"))
        if raw_root.is_file():
            return [raw_root]
        if not raw_root.exists():
            raise FileNotFoundError(f"Raw data root does not exist: {raw_root}")
        matches = sorted(raw_root.rglob(file_pattern))
        if not matches:
            raise FileNotFoundError(f"No files matching {file_pattern} found under: {raw_root}")
        return matches

    raise ValueError("data config must include raw_csv or raw_root")


def _load_from_single_path(path_obj: Path, file_pattern: str) -> pd.DataFrame:
    if path_obj.is_file():
        return _read_delimited_with_fallback(path_obj)

    if path_obj.is_dir():
        matches: list[Path] = []
        for pattern in {file_pattern, *TEXT_FILE_PATTERNS}:
            matches.extend(path_obj.rglob(pattern))
        files = sorted({match for match in matches if match.is_file()})
        if not files:
            raise FileNotFoundError(f"No supported tabular files found under directory: {path_obj}")
        frames = [_read_delimited_with_fallback(file_path) for file_path in files]
        return pd.concat(frames, ignore_index=True)

    raise FileNotFoundError(f"Input path does not exist: {path_obj}")


def load_csv(path: str | Path | Sequence[str | Path], file_pattern: str = "*.csv") -> pd.DataFrame:
    """Load one file, a directory of files, or an explicit list of paths."""
    if isinstance(path, (list, tuple)):
        if not path:
            raise ValueError("Input path list is empty")
        frames = [_load_from_single_path(Path(item), file_pattern=file_pattern) for item in path]
        return pd.concat(frames, ignore_index=True)
    return _load_from_single_path(Path(path), file_pattern=file_pattern)


def standardize_schema(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Rename raw dataset columns into the internal canonical schema."""
    lookup = alias_lookup(dataset_name)
    rename_map: dict[str, str] = {}
    for column in df.columns:
        key = normalize_column_name(column)
        if key in lookup:
            rename_map[column] = lookup[key]

    standardized = df.rename(columns=rename_map).copy()
    missing = get_missing_required_columns(standardized.columns, dataset_name=dataset_name)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns after schema standardization: {missing_str}")
    return standardized


def sort_by_time(df: pd.DataFrame, time_col: str, group_columns: list[str] | None = None) -> pd.DataFrame:
    """Sort the dataframe by timestamp, optionally within groups."""
    if group_columns:
        group_columns = [column for column in group_columns if column in df.columns]
    if group_columns:
        return df.sort_values(group_columns + [time_col]).reset_index(drop=True)
    return df.sort_values(time_col).reset_index(drop=True)
