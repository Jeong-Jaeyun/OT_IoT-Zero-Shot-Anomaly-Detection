#!/usr/bin/env python3
"""Baseline fixed kill-chain control MQTT traffic profile."""

from _profile_runner import run_profile


if __name__ == "__main__":
    raise SystemExit(run_profile("classic_sequential"))
