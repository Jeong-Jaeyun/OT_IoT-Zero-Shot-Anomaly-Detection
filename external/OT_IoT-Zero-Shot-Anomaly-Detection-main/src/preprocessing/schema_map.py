from __future__ import annotations

from typing import Dict, Iterable, Set


SCHEMA_PROFILES: Dict[str, dict[str, object]] = {
    "flow": {
        "required_columns": {
            "timestamp",
            "duration",
            "protocol",
            "src_ip",
            "src_port",
            "dst_ip",
            "dst_port",
            "state",
            "packets",
            "bytes",
            "label",
        },
        "aliases": {
            "timestamp": {"starttime", "start time", "time", "timestamp"},
            "duration": {"dur", "duration"},
            "protocol": {"proto", "protocol"},
            "src_ip": {"srcaddr", "src ip", "src_ip", "source ip"},
            "src_port": {"sport", "src port", "src_port", "source port"},
            "direction": {"dir", "direction"},
            "dst_ip": {"dstaddr", "dst ip", "dst_ip", "destination ip"},
            "dst_port": {"dport", "dst port", "dst_port", "destination port"},
            "state": {"state"},
            "packets": {"totpkts", "packets", "total packets"},
            "bytes": {"totbytes", "bytes", "total bytes"},
            "label": {"label", "class"},
        },
    },
}

DATASET_PROFILE_ALIASES = {
    "generic": "flow",
    "generic_flow": "flow",
    "ot_iot": "flow",
    "ot_iot_flow": "flow",
}


def normalize_column_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def get_schema_profile(dataset_name: str) -> dict[str, object]:
    key = DATASET_PROFILE_ALIASES.get(str(dataset_name).strip().lower(), str(dataset_name).strip().lower())
    if key not in SCHEMA_PROFILES:
        raise ValueError(f"Unsupported dataset schema profile: {dataset_name}")
    return SCHEMA_PROFILES[key]


def alias_lookup(dataset_name: str) -> Dict[str, str]:
    profile = get_schema_profile(dataset_name)
    aliases = profile["aliases"]
    lookup: Dict[str, str] = {}
    for canonical, alias_values in aliases.items():
        for alias in set(alias_values) | {canonical}:
            lookup[normalize_column_name(alias)] = canonical
    return lookup


def get_missing_required_columns(columns: Iterable[str], dataset_name: str) -> Set[str]:
    normalized = {normalize_column_name(column) for column in columns}
    lookup = alias_lookup(dataset_name)
    found = {lookup[name] for name in normalized if name in lookup}
    required_columns = set(get_schema_profile(dataset_name)["required_columns"])
    return required_columns - found
