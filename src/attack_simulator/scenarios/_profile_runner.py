#!/usr/bin/env python3
"""Shared entrypoint helper for fixed ransomware-like behavior profiles."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path


ATTACK_SIMULATOR_DIR = Path(__file__).resolve().parents[1]
if str(ATTACK_SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(ATTACK_SIMULATOR_DIR))

from ransomware_like_mqtt_simulator import main  # noqa: E402
from profiles import PROFILES  # noqa: E402


def has_option(args: list[str], option: str) -> bool:
    return option in args or any(arg.startswith(f"{option}=") for arg in args)


def run_profile(profile: str, argv: list[str] | None = None) -> int:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    args = list(sys.argv[1:] if argv is None else argv)
    if has_option(args, "--profile"):
        raise ValueError(
            f"This scenario entrypoint fixes --profile={profile!r}. "
            "Do not pass --profile manually."
        )
    if not has_option(args, "--run-id"):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args = ["--run-id", f"{profile}_{ts}", *args]
    if not has_option(args, "--label"):
        args = ["--label", "attack", *args]
    metadata = PROFILES[profile]
    args = [
        "--profile", profile,
        "--scenario-family", metadata["family"],
        "--scenario-paper-name", metadata["paper_name"],
        "--scenario-role", metadata["role"],
        *args,
    ]
    return main(args)
