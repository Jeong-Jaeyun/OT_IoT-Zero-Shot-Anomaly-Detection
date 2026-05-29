# Scenario Entrypoints

Each file fixes one safe ransomware-like behavior profile for easier packet
capture labeling. Pass normal simulator options such as `--execute`, `--seed`,
`--variant`, `--host`, and `--port` after the filename. Do not pass
`--profile`; the wrapper rejects profile overrides to prevent mislabeled pcap
captures.

```powershell
py .\src\attack_simulator\scenarios\worm_fast.py --execute
py .\src\attack_simulator\scenarios\human_operated.py --execute
py .\src\attack_simulator\scenarios\privilege_heavy.py --execute
py .\src\attack_simulator\scenarios\stealth_dwell.py --execute
py .\src\attack_simulator\scenarios\data_only_extortion.py --execute
py .\src\attack_simulator\scenarios\multi_extortion_quad_pressure.py --execute
py .\src\attack_simulator\scenarios\cross_platform_infra.py --execute
py .\src\attack_simulator\scenarios\identity_lotl.py --execute
```

The baseline fixed-order scenario is:

```powershell
py .\src\attack_simulator\scenarios\classic_sequential.py --execute
```

Profile metadata is centralized in `profiles.py`, which provides the paper
name, family label, and role used in the generated manifest.
