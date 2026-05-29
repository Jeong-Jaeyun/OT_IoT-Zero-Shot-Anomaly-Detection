# MQTT Ransomware-like Traffic Emulator

This folder contains a safe research emulator for the scenario in `plz.md`.
It only creates MQTT traffic and local JSONL logs. It does not implement real
encryption, file destruction, privilege escalation, persistence, credential
theft, or exploit behavior.

## Install

```powershell
py -m pip install -r .\src\attack_simulator\requirements.txt
```

## Dry run

Dry run is the default. It writes a reproducible research artifact bundle to
`data\raw\Ransomware` without connecting to MQTT.

```powershell
py .\src\attack_simulator\ransomware_like_mqtt_simulator.py
```

Use the low-rate variant when the LFSES experiment should test persistent
disorder rather than an obvious burst:

```powershell
py .\src\attack_simulator\ransomware_like_mqtt_simulator.py --variant low
```

Use behavior profiles to diversify ransomware-like traffic while staying at the
MQTT telemetry layer. `classic_sequential` preserves the original fixed phase
order; the other profiles use a Markov-style phase planner so recon, identity,
privilege, propagation, command, and pressure signals can interleave.

```powershell
py .\src\attack_simulator\scenarios\worm_fast.py
py .\src\attack_simulator\scenarios\human_operated.py
py .\src\attack_simulator\scenarios\privilege_heavy.py
py .\src\attack_simulator\scenarios\stealth_dwell.py
py .\src\attack_simulator\scenarios\data_only_extortion.py
py .\src\attack_simulator\scenarios\multi_extortion_quad_pressure.py
py .\src\attack_simulator\scenarios\cross_platform_infra.py
py .\src\attack_simulator\scenarios\identity_lotl.py
```

## Publish to the MQTT broker

For a demo network, pass the broker once when capture starts. The capture script
writes the selected broker and port to `data\capture_paths.txt`, and the simulator
reads that file automatically.

```powershell
.\scripts\start_mqtt_capture.ps1 -Broker 192.168.35.2 -Port 1883
py .\src\attack_simulator\ransomware_like_mqtt_simulator.py --execute
.\scripts\stop_mqtt_capture.ps1
```

For scenario-specific packet capture, use one of the files under
`src\attack_simulator\scenarios`:

```powershell
.\scripts\start_mqtt_capture.ps1 -Broker 192.168.35.2 -Port 1883
py .\src\attack_simulator\scenarios\privilege_heavy.py --execute --variant high --seed 1
.\scripts\stop_mqtt_capture.ps1
```

Scenario entrypoints fix their own `--profile`. Do not pass `--profile` to a
scenario file; this prevents packet captures from being mislabeled by accident.
Each wrapper automatically writes a UTC `--run-id` and `--label attack` unless
you explicitly provide those options.

You can also set the broker for the current shell:

```powershell
$env:MQTT_BROKER = "192.168.35.2"
$env:MQTT_PORT = "1883"
.\scripts\start_mqtt_capture.ps1
py .\src\attack_simulator\ransomware_like_mqtt_simulator.py --execute
```

Broker resolution order is:

1. Simulator CLI options such as `--host` and `--port`.
2. Environment variables: `MQTT_BROKER`, `MQTT_PORT`, `MQTT_USERNAME`,
   `MQTT_PASSWORD`, `MQTT_CLIENT_ID`.
3. `data\capture_paths.txt`, which is updated by `scripts\start_mqtt_capture.ps1`.
4. `config\rashpi.mqtt` for broker and credential hints.
5. Local fallback `127.0.0.1:1883`.

## Generated artifacts

Each run creates multiple files, so the experiment is more than a toy publish
loop:

- `attack_simulator_events_*.jsonl`: full MQTT event records and payloads.
- `attack_simulator_timeline_*.csv`: sequence, phase, topic, source, target,
  offsets, payload sizes, and topic depth.
- `attack_simulator_graph_edges_*.csv`: weighted source-target edges for graph
  and Laplacian-style analysis.
- `attack_simulator_phase_summary_*.csv`: per-phase message counts and
  diversity metrics.
- `attack_simulator_manifest_*.json`: scenario ID, seed, safety boundary,
  LF spectral objective, broker, and artifact paths.

## Safety boundary

Allowed behavior:

- Repeated auth-like MQTT messages.
- Topic probe-like MQTT messages.
- Fake device ID publish patterns.
- Privilege-escalation intent telemetry using simulation-only MQTT messages.
- Short command bursts using simulation-only command names.
- Simulated lock-state signal messages with no real device state transition.

Forbidden behavior:

- Real encryption or ransomware payloads.
- File deletion, corruption, or destructive writes.
- Privilege escalation.
- Persistence, startup registration, service installation, or backdoors.
- Exploit code or credential theft.

## Traffic variants

- `low`: slower timing and larger jitter for low-rate disorder.
- `medium`: baseline rhythm.
- `high`: dense phase progression for obvious spectral separation.
- `aggressive`: legacy alias-style high-intensity setting.
- `stealth`: legacy low-rate setting.

## Behavior profiles

Baseline control:

- `classic_sequential`: fixed initial access -> recon -> propagation ->
  privilege signal -> C2 -> impact signal order. This is a baseline kill-chain
  control, not one of the eight behavioral attack families.

Behavioral ransomware families:

- `worm_fast`: rapid propagation and graph-degree churn.
- `human_operated`: slower operator-like recon, privilege pressure, and command
  bursts.
- `privilege_heavy`: repeated simulated privilege-boundary pressure for the
  LFSES privilege hypothesis.
- `stealth_dwell`: low-rate dwell with sparse recurring disorder.
- `data_only_extortion`: fake data inventory and extortion pressure signals;
  no data read or exfiltration.
- `multi_extortion_quad_pressure`: simulated pressure across availability,
  data, identity, and recovery axes.
- `cross_platform_infra`: edge, gateway, sensor, and OT namespace targeting
  signals with no service or infrastructure modification.
- `identity_lotl`: simulated session, role, and broker ACL boundary telemetry;
  no credential or token use.

## Collection matrix

For the main attack-family collection, use:

- variants: `low`, `medium`, `high`
- seeds: `1`, `2`, `3`
- execute: enabled
- packet capture: enabled externally
- label: `attack`
- family: fixed by the scenario filename and `scenarios\profiles.py`

Minimum attack-family collection:

```text
8 attack families x 3 variants x 3 seeds = 72 attack runs
1 baseline control x 3 variants x 3 seeds = 9 baseline attack-like control runs
```

PowerShell collection loop:

```powershell
.\scripts\start_mqtt_capture.ps1 -Broker 192.168.35.2 -Port 1883
.\scripts\run_attack_collection.ps1 -Execute -IdleSeconds 20
.\scripts\stop_mqtt_capture.ps1
```

Baseline control loop:

```powershell
.\scripts\start_mqtt_capture.ps1 -Broker 192.168.35.2 -Port 1883
.\scripts\run_attack_collection.ps1 -Execute -BaselineOnly -IdleSeconds 20
.\scripts\stop_mqtt_capture.ps1
```

The collection runner does not start or stop packet capture by itself. It logs
each run to `data\raw\Ransomware\attack_collection_*.csv` and `.jsonl` with
start/end UTC timestamps for later pcap slicing.
