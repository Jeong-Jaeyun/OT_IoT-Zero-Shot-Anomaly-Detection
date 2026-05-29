#!/usr/bin/env python3
"""
Safe MQTT traffic-level emulator for ransomware-like IoT behavior.

This script deliberately limits itself to publishing constrained JSON messages
and writing a JSONL event record. It never encrypts, deletes, modifies target
files, escalates privileges, installs persistence, or executes payloads.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import re
import socket
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("scenario_config.json")
CAPTURE_PATHS = ROOT / "data" / "capture_paths.txt"
RASHPI_MQTT = ROOT / "config" / "rashpi.mqtt"
OUTPUT_DIR = ROOT / "data" / "raw" / "Ransomware"

FORBIDDEN_PAYLOAD_FLAGS = {
    "safe_emulation_only": True,
    "no_real_encryption": True,
    "no_file_destruction": True,
    "no_privilege_escalation": True,
    "no_persistence": True,
    "no_data_exfiltration": True,
    "no_infrastructure_impact": True,
    "no_identity_abuse": True,
}

DEFAULT_BEHAVIOR_PROFILES: dict[str, dict[str, Any]] = {
    "classic_sequential": {
        "description": "Original deterministic kill-chain order used for baseline comparability.",
        "plan_model": "sequential",
    },
    "worm_fast": {
        "description": "Worm-like fast propagation with rapid fan-out and topic namespace churn.",
        "plan_model": "markov",
        "target_messages": 150,
        "start_phase": "initial_access_auth_burst",
        "phase_weights": {
            "initial_access_auth_burst": 0.10,
            "recon_topic_probe": 0.18,
            "propagation_like_publish": 0.36,
            "privilege_escalation_attempt_simulated": 0.10,
            "command_and_control_burst": 0.16,
            "impact_state_signal": 0.10,
        },
        "timing": {"normal_delay_seconds": 0.045, "burst_delay_seconds": 0.012, "phase_gap_seconds": 0.08, "jitter_ratio": 0.45},
    },
    "human_operated": {
        "description": "Operator-paced intrusion with repeated recon, privilege pressure, and irregular command bursts.",
        "plan_model": "markov",
        "target_messages": 140,
        "start_phase": "recon_topic_probe",
        "phase_weights": {
            "initial_access_auth_burst": 0.12,
            "recon_topic_probe": 0.30,
            "privilege_escalation_attempt_simulated": 0.22,
            "command_and_control_burst": 0.18,
            "propagation_like_publish": 0.10,
            "impact_state_signal": 0.08,
        },
        "timing": {"normal_delay_seconds": 0.22, "burst_delay_seconds": 0.07, "phase_gap_seconds": 0.55, "jitter_ratio": 0.65},
    },
    "privilege_heavy": {
        "description": "Privilege-boundary pressure profile for LFSES energy separation testing.",
        "plan_model": "markov",
        "target_messages": 132,
        "start_phase": "initial_access_auth_burst",
        "phase_weights": {
            "initial_access_auth_burst": 0.14,
            "recon_topic_probe": 0.16,
            "privilege_escalation_attempt_simulated": 0.42,
            "identity_lotl_signal": 0.14,
            "command_and_control_burst": 0.10,
            "impact_state_signal": 0.04,
        },
        "timing": {"normal_delay_seconds": 0.09, "burst_delay_seconds": 0.018, "phase_gap_seconds": 0.18, "jitter_ratio": 0.5},
    },
    "stealth_dwell": {
        "description": "Low-rate dwell with sparse probes and delayed phase transitions.",
        "plan_model": "markov",
        "target_messages": 110,
        "start_phase": "recon_topic_probe",
        "phase_weights": {
            "initial_access_auth_burst": 0.08,
            "recon_topic_probe": 0.34,
            "identity_lotl_signal": 0.12,
            "privilege_escalation_attempt_simulated": 0.14,
            "command_and_control_burst": 0.08,
            "propagation_like_publish": 0.08,
            "impact_state_signal": 0.04,
            "data_discovery_pressure_signal": 0.12,
        },
        "timing": {"normal_delay_seconds": 0.55, "burst_delay_seconds": 0.18, "phase_gap_seconds": 1.2, "jitter_ratio": 0.8},
    },
    "data_only_extortion": {
        "description": "Data-only extortion pressure using fake inventory and metadata signals; no data access or exfiltration.",
        "plan_model": "markov",
        "target_messages": 128,
        "start_phase": "recon_topic_probe",
        "phase_weights": {
            "recon_topic_probe": 0.20,
            "data_discovery_pressure_signal": 0.34,
            "exfiltration_pressure_signal": 0.24,
            "command_and_control_burst": 0.10,
            "identity_lotl_signal": 0.08,
            "impact_state_signal": 0.04,
        },
        "timing": {"normal_delay_seconds": 0.14, "burst_delay_seconds": 0.04, "phase_gap_seconds": 0.32, "jitter_ratio": 0.6},
    },
    "multi_extortion_quad_pressure": {
        "description": "Multi-extortion pressure profile combining fake availability, identity, data, and recovery-pressure telemetry.",
        "plan_model": "markov",
        "target_messages": 168,
        "start_phase": "initial_access_auth_burst",
        "phase_weights": {
            "initial_access_auth_burst": 0.08,
            "recon_topic_probe": 0.14,
            "propagation_like_publish": 0.12,
            "privilege_escalation_attempt_simulated": 0.16,
            "identity_lotl_signal": 0.12,
            "data_discovery_pressure_signal": 0.14,
            "exfiltration_pressure_signal": 0.10,
            "recovery_inhibition_signal": 0.08,
            "command_and_control_burst": 0.04,
            "impact_state_signal": 0.02,
        },
        "timing": {"normal_delay_seconds": 0.08, "burst_delay_seconds": 0.02, "phase_gap_seconds": 0.16, "jitter_ratio": 0.55},
    },
    "cross_platform_infra": {
        "description": "Cross-platform and infrastructure targeting pressure across edge, sensor, gateway, and OT namespace signals.",
        "plan_model": "markov",
        "target_messages": 148,
        "start_phase": "recon_topic_probe",
        "phase_weights": {
            "recon_topic_probe": 0.20,
            "infrastructure_targeting_signal": 0.32,
            "propagation_like_publish": 0.18,
            "privilege_escalation_attempt_simulated": 0.12,
            "command_and_control_burst": 0.10,
            "impact_state_signal": 0.08,
        },
        "timing": {"normal_delay_seconds": 0.075, "burst_delay_seconds": 0.018, "phase_gap_seconds": 0.22, "jitter_ratio": 0.5},
    },
    "identity_lotl": {
        "description": "Identity-based and living-off-the-land telemetry using only simulated role/session signals.",
        "plan_model": "markov",
        "target_messages": 138,
        "start_phase": "initial_access_auth_burst",
        "phase_weights": {
            "initial_access_auth_burst": 0.18,
            "identity_lotl_signal": 0.34,
            "recon_topic_probe": 0.16,
            "privilege_escalation_attempt_simulated": 0.20,
            "command_and_control_burst": 0.08,
            "impact_state_signal": 0.04,
        },
        "timing": {"normal_delay_seconds": 0.12, "burst_delay_seconds": 0.035, "phase_gap_seconds": 0.28, "jitter_ratio": 0.7},
    },
}


@dataclass(frozen=True)
class BrokerConfig:
    host: str
    port: int
    username: str | None
    password: str | None
    client_id: str


@dataclass(frozen=True)
class Event:
    topic: str
    payload: dict[str, Any]
    delay_seconds: float


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return slug.strip("._-") or "run"


def read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def read_rashpi_hints(path: Path) -> dict[str, str]:
    hints: dict[str, str] = {}
    if not path.exists():
        return hints
    text = path.read_text(encoding="utf-8", errors="replace")
    url_match = re.search(r'url:\s*"mqtt://([^:/"]+):(\d+)"', text)
    if url_match:
        hints["BROKER"] = url_match.group(1)
        hints["PORT"] = url_match.group(2)
    for key in ("username", "password", "clientId"):
        match = re.search(rf'{key}:\s*"?([^"\r\n]+)"?', text)
        if match:
            hints[key] = match.group(1).strip()
    return hints


def load_broker_config(args: argparse.Namespace) -> BrokerConfig:
    capture = read_key_values(CAPTURE_PATHS)
    mqtt_hints = read_rashpi_hints(RASHPI_MQTT)
    host = (
        args.host
        or os.environ.get("MQTT_BROKER")
        or capture.get("BROKER")
        or mqtt_hints.get("BROKER")
        or "127.0.0.1"
    )
    port = int(
        args.port
        or os.environ.get("MQTT_PORT")
        or capture.get("PORT")
        or mqtt_hints.get("PORT")
        or 1883
    )
    username = (
        args.username
        if args.username is not None
        else os.environ.get("MQTT_USERNAME") or mqtt_hints.get("username")
    )
    password = (
        args.password
        if args.password is not None
        else os.environ.get("MQTT_PASSWORD") or mqtt_hints.get("password")
    )
    suffix = uuid.uuid4().hex[:8]
    client_id = args.client_id or os.environ.get("MQTT_CLIENT_ID")
    if not client_id:
        client_id = f"{mqtt_hints.get('clientId', 'attack_simulator')}_{suffix}"
    return BrokerConfig(host=host, port=port, username=username, password=password, client_id=client_id)


def load_scenario(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def apply_traffic_variant(config: dict[str, Any], variant: str) -> dict[str, Any]:
    effective = copy.deepcopy(config)
    variants = effective.get("traffic_variants", {})
    if variant == "medium" and "medium" not in variants:
        variants["medium"] = {
            "description": "Medium-intensity rhythm using the base timing profile.",
            "timing": copy.deepcopy(effective.get("timing", {})),
        }
    if variant not in variants:
        allowed = ", ".join(sorted(variants)) or "none"
        raise ValueError(f"unknown traffic variant {variant!r}; allowed variants: {allowed}")
    selected = variants[variant]
    for key in ("counts", "timing"):
        if key in selected:
            effective.setdefault(key, {})
            effective[key].update(selected[key])
    effective["selected_traffic_variant"] = variant
    effective["selected_traffic_variant_description"] = selected.get("description", "")
    return effective


def available_behavior_profiles(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profiles = copy.deepcopy(DEFAULT_BEHAVIOR_PROFILES)
    profiles.update(copy.deepcopy(config.get("behavior_profiles", {})))
    return profiles


def apply_behavior_profile(config: dict[str, Any], profile: str) -> dict[str, Any]:
    effective = copy.deepcopy(config)
    profiles = available_behavior_profiles(effective)
    if profile not in profiles:
        allowed = ", ".join(sorted(profiles)) or "none"
        raise ValueError(f"unknown behavior profile {profile!r}; allowed profiles: {allowed}")
    selected = profiles[profile]
    for key in ("counts", "timing"):
        if key in selected:
            effective.setdefault(key, {})
            effective[key].update(selected[key])
    effective["selected_behavior_profile"] = profile
    effective["selected_behavior_profile_description"] = selected.get("description", "")
    effective["behavior_profile"] = selected
    return effective


def jittered_seconds(rng: random.Random, base_seconds: float, jitter_ratio: float) -> float:
    if base_seconds <= 0:
        return 0.0
    low = base_seconds * max(0.0, 1.0 - jitter_ratio)
    high = base_seconds * (1.0 + jitter_ratio)
    return round(rng.uniform(low, high), 4)


def weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    items = [(key, max(0.0, float(value))) for key, value in weights.items() if float(value) > 0]
    if not items:
        raise ValueError("phase weight map must contain at least one positive weight")
    total = sum(weight for _, weight in items)
    cursor = rng.uniform(0, total)
    cumulative = 0.0
    for key, weight in items:
        cumulative += weight
        if cursor <= cumulative:
            return key
    return items[-1][0]


def default_markov_transition_weights(current_phase: str, phase_weights: dict[str, float]) -> dict[str, float]:
    weights = {phase: max(0.0, float(weight)) for phase, weight in phase_weights.items()}
    if current_phase in weights:
        weights[current_phase] *= 1.35
    transition_bias = {
        "initial_access_auth_burst": {
            "recon_topic_probe": 1.7,
            "identity_lotl_signal": 1.3,
            "privilege_escalation_attempt_simulated": 1.2,
        },
        "recon_topic_probe": {
            "initial_access_auth_burst": 1.15,
            "propagation_like_publish": 1.35,
            "privilege_escalation_attempt_simulated": 1.45,
            "data_discovery_pressure_signal": 1.55,
            "infrastructure_targeting_signal": 1.45,
        },
        "propagation_like_publish": {
            "recon_topic_probe": 1.15,
            "command_and_control_burst": 1.5,
            "privilege_escalation_attempt_simulated": 1.25,
            "infrastructure_targeting_signal": 1.2,
        },
        "privilege_escalation_attempt_simulated": {
            "identity_lotl_signal": 1.35,
            "command_and_control_burst": 1.45,
            "recon_topic_probe": 1.15,
        },
        "identity_lotl_signal": {
            "privilege_escalation_attempt_simulated": 1.55,
            "recon_topic_probe": 1.25,
            "command_and_control_burst": 1.15,
        },
        "data_discovery_pressure_signal": {
            "exfiltration_pressure_signal": 1.75,
            "identity_lotl_signal": 1.2,
            "command_and_control_burst": 1.15,
        },
        "exfiltration_pressure_signal": {
            "data_discovery_pressure_signal": 1.35,
            "recovery_inhibition_signal": 1.2,
            "command_and_control_burst": 1.2,
        },
        "infrastructure_targeting_signal": {
            "propagation_like_publish": 1.35,
            "privilege_escalation_attempt_simulated": 1.25,
            "impact_state_signal": 1.2,
        },
        "recovery_inhibition_signal": {
            "impact_state_signal": 1.25,
            "exfiltration_pressure_signal": 1.15,
            "command_and_control_burst": 1.15,
        },
        "command_and_control_burst": {
            "impact_state_signal": 1.35,
            "propagation_like_publish": 1.15,
            "recon_topic_probe": 1.1,
        },
        "impact_state_signal": {
            "command_and_control_burst": 1.2,
            "recon_topic_probe": 1.1,
            "recovery_inhibition_signal": 1.2,
        },
    }
    for phase, multiplier in transition_bias.get(current_phase, {}).items():
        if phase in weights:
            weights[phase] *= multiplier
    return weights


def base_payload(scenario_id: str, phase: str, sequence: int, device_id: str) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "timestamp_utc": utc_now(),
        "phase": phase,
        "sequence": sequence,
        "device_id": device_id,
        "traffic_emulation": "ransomware_like_iot_behavior",
        "simulation": True,
        "destructive_action": False,
        **FORBIDDEN_PAYLOAD_FLAGS,
    }


def phase_delay(phase: str, timing: dict[str, Any], jitter_ratio: float, rng: random.Random) -> float:
    burst_phases = {
        "privilege_escalation_attempt_simulated",
        "command_and_control_burst",
        "propagation_like_publish",
        "exfiltration_pressure_signal",
        "recovery_inhibition_signal",
        "infrastructure_targeting_signal",
    }
    key = "burst_delay_seconds" if phase in burst_phases else "normal_delay_seconds"
    return jittered_seconds(rng, float(timing.get(key, 0.05)), jitter_ratio)


def make_event_for_phase(
    config: dict[str, Any],
    scenario_id: str,
    rng: random.Random,
    phase: str,
    sequence: int,
    ordinal: int,
) -> Event:
    base_topic = config["base_topic"].strip("/")
    devices = list(config["device_ids"])
    usernames = list(config["auth_usernames"])
    probes = list(config["probe_topics"])
    commands = list(config["safe_commands"])
    privilege_signals = list(config.get("safe_privilege_signals", []))
    timing = config["timing"]
    jitter_ratio = float(timing.get("jitter_ratio", 0.0))
    device = rng.choice(devices)
    payload = base_payload(scenario_id, phase, sequence, device)

    if phase == "initial_access_auth_burst":
        payload.update(
            {
                "auth_attempt": ordinal,
                "username": rng.choice(usernames),
                "auth_result": "failed_simulated",
                "source_hint": f"sim-client-{rng.randint(1, 9):02d}",
                "credential_material_observed": False,
            }
        )
        topic = f"{base_topic}/touch/auth"
    elif phase == "recon_topic_probe":
        probe = rng.choice(probes).strip("/")
        payload.update(
            {
                "probe_index": ordinal,
                "probe_topic": probe,
                "probe_result": "simulated_observation_only",
                "asset_inventory_accessed": False,
            }
        )
        topic = f"{base_topic}/probe/{probe.replace('/', '_')}"
    elif phase == "propagation_like_publish":
        payload.update(
            {
                "fake_origin": f"edge-peer-{rng.randint(1, 12):02d}",
                "spread_signal": "simulated_lateral_publish",
                "peer_count_hint": rng.randint(2, 14),
                "exploit_attempted": False,
                "payload_delivered": False,
            }
        )
        topic = f"{base_topic}/device/{device}/beacon"
    elif phase == "privilege_escalation_attempt_simulated":
        signal = rng.choice(privilege_signals)
        payload.update(
            {
                "privilege_signal": signal,
                "privilege_escalation_applied": False,
                "system_privilege_changed": False,
                "account_modified": False,
                "service_modified": False,
                "permission_modified": False,
                "effect": "mqtt_signal_only",
                "anomaly_intent": "privilege_boundary_pressure_energy",
            }
        )
        topic = f"{base_topic}/privilege/{device}"
    elif phase == "command_and_control_burst":
        payload.update(
            {
                "command": rng.choice(commands),
                "command_is_simulated": True,
                "effect": "mqtt_signal_only",
                "requested_action_applied": False,
            }
        )
        topic = f"{base_topic}/command/{device}"
    elif phase == "impact_state_signal":
        payload.update(
            {
                "lock_signal_simulated": True,
                "state_transition_emulated": True,
                "actual_locked_state_changed": False,
                "file_impact": "none",
                "device_control_impact": "none",
            }
        )
        topic = f"{base_topic}/status/{device}"
    elif phase == "data_discovery_pressure_signal":
        payload.update(
            {
                "data_category_hint": rng.choice(["telemetry", "maintenance_log", "recipe_metadata", "access_log"]),
                "fake_record_count_hint": rng.randint(25, 900),
                "data_read_performed": False,
                "file_access_performed": False,
                "inventory_is_synthetic": True,
                "pressure_axis": "data_discovery_only",
            }
        )
        topic = f"{base_topic}/data_discovery/{device}"
    elif phase == "exfiltration_pressure_signal":
        payload.update(
            {
                "exfiltration_claim_simulated": True,
                "exfiltration_performed": False,
                "bytes_transferred": 0,
                "fake_bytes_claimed": rng.randint(10_000, 5_000_000),
                "destination_is_synthetic": True,
                "pressure_axis": "data_only_extortion_signal",
            }
        )
        topic = f"{base_topic}/extortion/data/{device}"
    elif phase == "identity_lotl_signal":
        payload.update(
            {
                "identity_signal": rng.choice(
                    [
                        "session_reuse_probe_simulated",
                        "role_mapping_check_simulated",
                        "maintenance_token_scope_probe_simulated",
                        "broker_acl_boundary_probe_simulated",
                    ]
                ),
                "credential_accessed": False,
                "token_used": False,
                "identity_modified": False,
                "living_off_the_land_action": "simulated_mqtt_telemetry_only",
            }
        )
        topic = f"{base_topic}/identity/{device}"
    elif phase == "infrastructure_targeting_signal":
        payload.update(
            {
                "platform_hint": rng.choice(["linux_edge", "rtu_gateway", "plc_bridge", "sensor_mesh", "windows_hmi"]),
                "service_hint": rng.choice(["mqtt", "modbus_gateway", "gpio_service", "hmi_status", "edge_agent"]),
                "infrastructure_impact_attempted": False,
                "service_modified": False,
                "availability_impact": "none",
                "cross_platform_pressure": "simulated_namespace_churn",
            }
        )
        topic = f"{base_topic}/infrastructure/{device}"
    elif phase == "recovery_inhibition_signal":
        payload.update(
            {
                "backup_probe_simulated": True,
                "backup_accessed": False,
                "snapshot_deleted": False,
                "recovery_modified": False,
                "pressure_axis": "recovery_inhibition_signal_only",
            }
        )
        topic = f"{base_topic}/recovery/{device}"
    else:
        raise ValueError(f"unsupported phase {phase!r}")

    return Event(topic, payload, phase_delay(phase, timing, jitter_ratio, rng))


def build_markov_events(config: dict[str, Any], scenario_id: str, seed: int) -> list[Event]:
    profile = config.get("behavior_profile", {})
    rng = random.Random(seed)
    target_messages = int(profile.get("target_messages", sum(config["counts"].values())))
    phase_weights = dict(profile.get("phase_weights", {}))
    if not phase_weights:
        raise ValueError("markov behavior profile requires phase_weights")
    transition_matrix = profile.get("transition_matrix", {})
    phase = str(profile.get("start_phase") or weighted_choice(rng, phase_weights))
    events: list[Event] = []
    phase_counts: Counter[str] = Counter()
    for sequence in range(1, target_messages + 1):
        if phase not in phase_weights:
            phase = weighted_choice(rng, phase_weights)
        phase_counts[phase] += 1
        events.append(make_event_for_phase(config, scenario_id, rng, phase, sequence, phase_counts[phase]))
        next_weights = transition_matrix.get(phase) or default_markov_transition_weights(phase, phase_weights)
        phase = weighted_choice(rng, next_weights)
    return events


def build_events(config: dict[str, Any], scenario_id: str, seed: int) -> list[Event]:
    if config.get("behavior_profile", {}).get("plan_model") == "markov":
        return build_markov_events(config, scenario_id, seed)

    rng = random.Random(seed)
    base_topic = config["base_topic"].strip("/")
    devices = list(config["device_ids"])
    usernames = list(config["auth_usernames"])
    probes = list(config["probe_topics"])
    commands = list(config["safe_commands"])
    privilege_signals = list(config.get("safe_privilege_signals", []))
    counts = config["counts"]
    timing = config["timing"]
    jitter_ratio = float(timing.get("jitter_ratio", 0.0))
    events: list[Event] = []
    seq = 0

    for index in range(counts["auth_attempts"]):
        seq += 1
        device = rng.choice(devices)
        payload = base_payload(scenario_id, "initial_access_auth_burst", seq, device)
        payload.update(
            {
                "auth_attempt": index + 1,
                "username": rng.choice(usernames),
                "auth_result": "failed_simulated",
                "source_hint": f"sim-client-{rng.randint(1, 6):02d}",
            }
        )
        events.append(
            Event(
                f"{base_topic}/touch/auth",
                payload,
                jittered_seconds(rng, timing["normal_delay_seconds"], jitter_ratio),
            )
        )

    for index in range(counts["topic_probes"]):
        seq += 1
        probe = rng.choice(probes).strip("/")
        device = rng.choice(devices)
        payload = base_payload(scenario_id, "recon_topic_probe", seq, device)
        payload.update(
            {
                "probe_index": index + 1,
                "probe_topic": probe,
                "probe_result": "simulated_observation_only",
            }
        )
        events.append(
            Event(
                f"{base_topic}/probe/{probe.replace('/', '_')}",
                payload,
                jittered_seconds(rng, timing["normal_delay_seconds"], jitter_ratio),
            )
        )

    for index in range(counts["propagation_messages"]):
        seq += 1
        device = devices[index % len(devices)]
        payload = base_payload(scenario_id, "propagation_like_publish", seq, device)
        payload.update(
            {
                "fake_origin": f"edge-peer-{rng.randint(1, 9):02d}",
                "spread_signal": "simulated_lateral_publish",
                "peer_count_hint": rng.randint(2, 8),
            }
        )
        events.append(
            Event(
                f"{base_topic}/device/{device}/beacon",
                payload,
                jittered_seconds(rng, timing["normal_delay_seconds"], jitter_ratio),
            )
        )

    for index in range(counts.get("privilege_escalation_signals", 0)):
        seq += 1
        device = rng.choice(devices)
        signal = rng.choice(privilege_signals)
        payload = base_payload(scenario_id, "privilege_escalation_attempt_simulated", seq, device)
        payload.update(
            {
                "privilege_signal": signal,
                "privilege_escalation_applied": False,
                "system_privilege_changed": False,
                "account_modified": False,
                "service_modified": False,
                "permission_modified": False,
                "effect": "mqtt_signal_only",
                "anomaly_intent": "privilege_boundary_pressure_energy",
            }
        )
        events.append(
            Event(
                f"{base_topic}/privilege/{device}",
                payload,
                jittered_seconds(rng, timing["burst_delay_seconds"], jitter_ratio),
            )
        )

    for index in range(counts["command_burst"]):
        seq += 1
        device = rng.choice(devices)
        command = rng.choice(commands)
        payload = base_payload(scenario_id, "command_and_control_burst", seq, device)
        payload.update(
            {
                "command": command,
                "command_is_simulated": True,
                "effect": "mqtt_signal_only",
                "requested_action_applied": False,
            }
        )
        events.append(
            Event(
                f"{base_topic}/command/{device}",
                payload,
                jittered_seconds(rng, timing["burst_delay_seconds"], jitter_ratio),
            )
        )

    for index in range(counts["impact_messages"]):
        seq += 1
        device = devices[index % len(devices)]
        payload = base_payload(scenario_id, "impact_state_signal", seq, device)
        payload.update(
            {
                "lock_signal_simulated": True,
                "state_transition_emulated": True,
                "actual_locked_state_changed": False,
                "file_impact": "none",
                "device_control_impact": "none",
            }
        )
        events.append(
            Event(
                f"{base_topic}/status/{device}",
                payload,
                jittered_seconds(rng, timing["normal_delay_seconds"], jitter_ratio),
            )
        )

    return events


def topic_depth(topic: str) -> int:
    return len([part for part in topic.split("/") if part])


def infer_edge(event: Event, index: int) -> tuple[str, str]:
    payload = event.payload
    phase = payload["phase"]
    device = payload["device_id"]
    if phase == "initial_access_auth_burst":
        return payload.get("source_hint", "sim-auth-client"), device
    if phase == "recon_topic_probe":
        return f"sim-recon-client-{(index % 4) + 1:02d}", payload.get("probe_topic", event.topic)
    if phase == "propagation_like_publish":
        return payload.get("fake_origin", "sim-peer"), device
    if phase == "privilege_escalation_attempt_simulated":
        return f"{device}:user-context", f"{device}:admin-boundary"
    if phase == "command_and_control_burst":
        return "sim-c2-controller", device
    if phase == "impact_state_signal":
        return device, f"{device}:state"
    if phase == "data_discovery_pressure_signal":
        return f"{device}:metadata-view", f"{device}:synthetic-data-index"
    if phase == "exfiltration_pressure_signal":
        return f"{device}:synthetic-data-index", "sim-extortion-pressure"
    if phase == "identity_lotl_signal":
        return f"{device}:session-context", f"{device}:identity-boundary"
    if phase == "infrastructure_targeting_signal":
        return f"{device}:platform-context", f"{device}:service-boundary"
    if phase == "recovery_inhibition_signal":
        return f"{device}:recovery-context", f"{device}:backup-boundary"
    return "sim-source", device


def enrich_events(events: list[Event], config: dict[str, Any], seed: int = 0) -> None:
    offset = 0.0
    previous_phase: str | None = None
    phase_gap = float(config.get("timing", {}).get("phase_gap_seconds", 0.0))
    jitter_ratio = float(config.get("timing", {}).get("jitter_ratio", 0.0))
    rng = random.Random(seed + 7919)
    for index, event in enumerate(events, start=1):
        phase = event.payload["phase"]
        if previous_phase is not None and previous_phase != phase:
            offset += jittered_seconds(rng, phase_gap, jitter_ratio)
        source, target = infer_edge(event, index)
        event.payload.update(
            {
                "scheduled_offset_seconds": round(offset, 4),
                "emulated_source": source,
                "edge_source": source,
                "edge_target": target,
                "topic_depth": topic_depth(event.topic),
                "payload_bytes_estimate": len(json.dumps(event.payload, ensure_ascii=False)),
                "attack_family_label": "ransomware_like_iot_propagation",
                "emulation_layer": "mqtt_network_traffic",
                "traffic_variant": config.get("selected_traffic_variant", "aggressive"),
                "behavior_profile": config.get("selected_behavior_profile", "classic_sequential"),
                "behavior_profile_description": config.get("selected_behavior_profile_description", ""),
                "lf_feature_hint": {
                    "window_seconds": config.get("lf_spectral_profile", {}).get("window_seconds", 1.0),
                    "phase": phase,
                    "edge_source": source,
                    "edge_target": target,
                    "topic": event.topic,
                },
            }
        )
        offset += event.delay_seconds
        previous_phase = phase


def validate_events(events: Iterable[Event], max_messages: int) -> None:
    events = list(events)
    if len(events) > max_messages:
        raise ValueError(f"refusing to send {len(events)} messages; max is {max_messages}")
    for event in events:
        payload = event.payload
        if payload.get("simulation") is not True:
            raise ValueError("every payload must be marked as simulation=true")
        if payload.get("destructive_action") is not False:
            raise ValueError("destructive_action must be false")
        if payload.get("privilege_escalation_applied") is True:
            raise ValueError("privilege_escalation_applied must never be true")
        if payload.get("system_privilege_changed") is True:
            raise ValueError("system_privilege_changed must never be true")
        if payload.get("actual_locked_state_changed") is True:
            raise ValueError("actual_locked_state_changed must never be true")
        if payload.get("exfiltration_performed") is True:
            raise ValueError("exfiltration_performed must never be true")
        if payload.get("bytes_transferred", 0) not in ("", 0, None):
            raise ValueError("bytes_transferred must stay zero for simulation")
        if payload.get("infrastructure_impact_attempted") is True:
            raise ValueError("infrastructure_impact_attempted must never be true")
        if payload.get("credential_accessed") is True:
            raise ValueError("credential_accessed must never be true")
        if payload.get("token_used") is True:
            raise ValueError("token_used must never be true")
        if payload.get("backup_accessed") is True or payload.get("snapshot_deleted") is True:
            raise ValueError("recovery artifacts must never be accessed or deleted")
        for key, expected in FORBIDDEN_PAYLOAD_FLAGS.items():
            if payload.get(key) is not expected:
                raise ValueError(f"safety flag {key} must be {expected}")


def write_jsonl(events: Iterable[Event], broker: BrokerConfig, dry_run: bool, scenario_id: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"attack_simulator_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            record = {
                "recorded_at_utc": utc_now(),
                "dry_run": dry_run,
                "broker": {"host": broker.host, "port": broker.port},
                "scenario_id": scenario_id,
                "topic": event.topic,
                "payload": event.payload,
                "delay_seconds": event.delay_seconds,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return out_path


def write_artifact_bundle(
    events: list[Event],
    broker: BrokerConfig,
    dry_run: bool,
    scenario_id: str,
    config: dict[str, Any],
    seed: int,
    run_id: str,
    collection_label: str,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    variant = config.get("selected_traffic_variant", "aggressive")
    profile = config.get("selected_behavior_profile", "classic_sequential")
    family = config.get("scenario_family", profile)
    scenario_suffix = scenario_id.rsplit("-", 1)[-1]
    stamp = f"{safe_slug(run_id)}_{safe_slug(collection_label)}_{safe_slug(family)}_{safe_slug(variant)}_{scenario_suffix}"
    jsonl_path = output_dir / f"attack_simulator_events_{stamp}.jsonl"
    timeline_path = output_dir / f"attack_simulator_timeline_{stamp}.csv"
    edges_path = output_dir / f"attack_simulator_graph_edges_{stamp}.csv"
    summary_path = output_dir / f"attack_simulator_phase_summary_{stamp}.csv"
    manifest_path = output_dir / f"attack_simulator_manifest_{stamp}.json"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for event in events:
            record = {
                "recorded_at_utc": utc_now(),
                "dry_run": dry_run,
                "broker": {"host": broker.host, "port": broker.port},
                "scenario_id": scenario_id,
                "topic": event.topic,
                "payload": event.payload,
                "delay_seconds": event.delay_seconds,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    with timeline_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sequence",
                "scheduled_offset_seconds",
                "phase",
                "topic",
                "source",
                "target",
                "device_id",
                "delay_seconds",
                "payload_bytes_estimate",
                "topic_depth",
            ],
        )
        writer.writeheader()
        for event in events:
            payload = event.payload
            writer.writerow(
                {
                    "sequence": payload["sequence"],
                    "scheduled_offset_seconds": payload["scheduled_offset_seconds"],
                    "phase": payload["phase"],
                    "topic": event.topic,
                    "source": payload["edge_source"],
                    "target": payload["edge_target"],
                    "device_id": payload["device_id"],
                    "delay_seconds": event.delay_seconds,
                    "payload_bytes_estimate": payload["payload_bytes_estimate"],
                    "topic_depth": payload["topic_depth"],
                }
            )

    edge_counter = Counter(
        (event.payload["edge_source"], event.payload["edge_target"], event.payload["phase"])
        for event in events
    )
    with edges_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "target", "phase", "weight"])
        writer.writeheader()
        for (source, target, phase), weight in sorted(edge_counter.items()):
            writer.writerow({"source": source, "target": target, "phase": phase, "weight": weight})

    phase_counter = Counter(event.payload["phase"] for event in events)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "phase",
                "message_count",
                "unique_topics",
                "unique_sources",
                "unique_targets",
                "avg_delay_seconds",
            ],
        )
        writer.writeheader()
        for phase, message_count in sorted(phase_counter.items()):
            phase_events = [event for event in events if event.payload["phase"] == phase]
            writer.writerow(
                {
                    "phase": phase,
                    "message_count": message_count,
                    "unique_topics": len({event.topic for event in phase_events}),
                    "unique_sources": len({event.payload["edge_source"] for event in phase_events}),
                    "unique_targets": len({event.payload["edge_target"] for event in phase_events}),
                    "avg_delay_seconds": round(
                        sum(event.delay_seconds for event in phase_events) / len(phase_events),
                        4,
                    ),
                }
            )

    manifest = {
        "scenario_id": scenario_id,
        "scenario_name": config.get("scenario_name"),
        "scope": config.get("scope"),
        "run_id": run_id,
        "label": collection_label,
        "dry_run": dry_run,
        "seed": seed,
        "broker": {"host": broker.host, "port": broker.port},
        "output_dir": str(output_dir),
        "scenario_taxonomy": {
            "profile": profile,
            "family": family,
            "paper_name": config.get("scenario_paper_name", ""),
            "role": config.get("scenario_role", ""),
        },
        "traffic_variant": config.get("selected_traffic_variant", "aggressive"),
        "traffic_variant_description": config.get("selected_traffic_variant_description", ""),
        "behavior_profile": config.get("selected_behavior_profile", "classic_sequential"),
        "behavior_profile_description": config.get("selected_behavior_profile_description", ""),
        "behavior_plan_model": config.get("behavior_profile", {}).get("plan_model", "sequential"),
        "message_count": len(events),
        "phase_counts": dict(phase_counter),
        "safety_boundary": FORBIDDEN_PAYLOAD_FLAGS | {"destructive_action": False},
        "lf_spectral_profile": config.get("lf_spectral_profile", {}),
        "artifacts": {
            "jsonl": str(jsonl_path),
            "timeline_csv": str(timeline_path),
            "graph_edges_csv": str(edges_path),
            "phase_summary_csv": str(summary_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "jsonl": jsonl_path,
        "timeline_csv": timeline_path,
        "graph_edges_csv": edges_path,
        "phase_summary_csv": summary_path,
        "manifest": manifest_path,
    }


def publish_events(events: Iterable[Event], broker: BrokerConfig) -> None:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError(
            "paho-mqtt is required for --execute. Install it with: "
            "py -m pip install -r .\\src\\attack_simulator\\requirements.txt"
        ) from exc

    try:
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=broker.client_id,
            protocol=mqtt.MQTTv311,
        )
    except AttributeError:
        client = mqtt.Client(client_id=broker.client_id, protocol=mqtt.MQTTv311)
    if broker.username:
        client.username_pw_set(broker.username, broker.password)

    client.connect(broker.host, broker.port, keepalive=30)
    client.loop_start()
    try:
        for event in events:
            payload = json.dumps(event.payload, ensure_ascii=False, sort_keys=True)
            result = client.publish(event.topic, payload=payload, qos=1, retain=False)
            result.wait_for_publish(timeout=5)
            if not result.is_published():
                raise RuntimeError(f"publish timed out for topic {event.topic}")
            time.sleep(event.delay_seconds)
    finally:
        client.loop_stop()
        client.disconnect()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safe MQTT traffic-level ransomware-like behavior emulator."
    )
    parser.add_argument("--execute", action="store_true", help="publish MQTT messages; default is dry run only")
    parser.add_argument("--host", help="MQTT broker host override")
    parser.add_argument("--port", type=int, help="MQTT broker port override")
    parser.add_argument("--username", help="MQTT username override")
    parser.add_argument("--password", help="MQTT password override")
    parser.add_argument("--client-id", help="MQTT client ID override")
    parser.add_argument("--seed", type=int, default=20260527, help="deterministic event generation seed")
    parser.add_argument("--max-messages", type=int, default=200, help="safety cap for generated messages")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="scenario config JSON path")
    parser.add_argument(
        "--variant",
        default="high",
        choices=("low", "medium", "high", "aggressive", "stealth"),
        help="traffic rhythm variant for LFSES evaluation",
    )
    parser.add_argument(
        "--profile",
        default="classic_sequential",
        choices=tuple(sorted(DEFAULT_BEHAVIOR_PROFILES)),
        help="safe ransomware behavior profile; markov profiles randomize phase order without real malicious actions",
    )
    parser.add_argument("--run-id", help="stable collection run identifier written to filenames and manifest")
    parser.add_argument("--label", default="attack", help="dataset label written to manifest; scenario wrappers default to attack")
    parser.add_argument("--scenario-family", help="taxonomy family label supplied by scenario wrappers")
    parser.add_argument("--scenario-paper-name", help="paper-facing scenario name supplied by scenario wrappers")
    parser.add_argument("--scenario-role", help="taxonomy role, e.g. attack_family or baseline")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="artifact output directory")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    scenario = apply_traffic_variant(apply_behavior_profile(load_scenario(args.config), args.profile), args.variant)
    scenario["scenario_family"] = args.scenario_family or args.profile
    scenario["scenario_paper_name"] = args.scenario_paper_name or args.profile.replace("_", " ").title()
    scenario["scenario_role"] = args.scenario_role or ("baseline" if args.profile == "classic_sequential" else "attack_family")
    run_id = args.run_id or f"{args.profile}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    scenario_id = f"safe-ransomware-like-{uuid.uuid4().hex[:10]}"
    broker = load_broker_config(args)
    events = build_events(scenario, scenario_id, args.seed)
    enrich_events(events, scenario, args.seed)
    validate_events(events, args.max_messages)
    artifacts = write_artifact_bundle(
        events,
        broker,
        dry_run=not args.execute,
        scenario_id=scenario_id,
        config=scenario,
        seed=args.seed,
        run_id=run_id,
        collection_label=args.label,
        output_dir=args.output_dir,
    )

    mode = "execute" if args.execute else "dry-run"
    print(f"scenario_id={scenario_id}")
    print(f"mode={mode}")
    print(f"broker={broker.host}:{broker.port}")
    print(f"variant={args.variant}")
    print(f"profile={args.profile}")
    print(f"run_id={run_id}")
    print(f"label={args.label}")
    print(f"messages={len(events)}")
    for name, path in artifacts.items():
        print(f"{name}={path}")

    if not args.execute:
        print("dry-run complete; no MQTT connection was made")
        return 0

    socket.gethostbyname(broker.host)
    publish_events(events, broker)
    print("publish complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
