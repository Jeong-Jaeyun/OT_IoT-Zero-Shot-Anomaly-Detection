"""Scenario taxonomy registry for paper and capture labels."""

PROFILES = {
    "classic_sequential": {
        "paper_name": "Classic Sequential Kill-Chain Control",
        "family": "baseline_control",
        "role": "baseline",
    },
    "worm_fast": {
        "paper_name": "Rapid Propagation Ransomware",
        "family": "worm_fast",
        "role": "attack_family",
    },
    "human_operated": {
        "paper_name": "Human-Operated Ransomware",
        "family": "human_operated",
        "role": "attack_family",
    },
    "privilege_heavy": {
        "paper_name": "Privilege-Centric Ransomware",
        "family": "privilege_heavy",
        "role": "attack_family",
    },
    "stealth_dwell": {
        "paper_name": "Low-and-Slow Dwell Ransomware",
        "family": "stealth_dwell",
        "role": "attack_family",
    },
    "data_only_extortion": {
        "paper_name": "Data-Only Extortion",
        "family": "data_only_extortion",
        "role": "attack_family",
    },
    "multi_extortion_quad_pressure": {
        "paper_name": "Multi-Stage Extortion",
        "family": "multi_extortion",
        "role": "attack_family",
    },
    "cross_platform_infra": {
        "paper_name": "Cross-Platform Infrastructure Targeting",
        "family": "cross_platform_infra",
        "role": "attack_family",
    },
    "identity_lotl": {
        "paper_name": "Identity-Driven Living-off-the-Land",
        "family": "identity_lotl",
        "role": "attack_family",
    },
}


ATTACK_FAMILIES = [
    profile
    for profile, metadata in PROFILES.items()
    if metadata["role"] == "attack_family"
]
