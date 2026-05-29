# LFSES IoT Ransomware Communication Emulation

This repository contains a safe MQTT traffic-level ransomware-like emulator,
pcap preprocessing code, LFSES window graph builders, and experiment runners.

## Canonical Layout

```text
src/
  attack_simulator/     Safe MQTT behavior emulator
  preprocessing/        pcapng -> packet rows -> window node/edge tables
  experiments/          Smoke, full, and diagnostic experiments

config/                 MQTT connection example; local credentials are ignored
docs/                   Working notes and design memos
data/
  raw/                  Normal/Ransomware pcapng and emulator artifacts
  processed/            Flow tables, window graphs, experiment outputs

external/               Reference upstream LFSES/OT-IoT code
```

Older root-level files and folders may exist if the IDE had files open during
reorganization. Use the paths above as the submission-ready structure; the
remaining root-level `attack_simulator/`, `preprocessing/`, `experiments/`,
`Raw_data/`, `Processed_data/`, capture scripts, and MQTT hint files are legacy
copies unless you intentionally decide to remove them later.

## Safety Boundary

The attack simulator only emits MQTT traffic and local JSON/CSV artifacts. It
does not implement real encryption, file destruction, real privilege escalation,
persistence, credential theft, or exploit behavior.

## Local Configuration

`data/`, `video_record/`, `scripts/`, capture path files, and the real
`config/rashpi.mqtt` are intentionally ignored by Git. Create the local MQTT
configuration from the example before collecting traffic:

```powershell
Copy-Item .\config\rashpi.mqtt.example .\config\rashpi.mqtt
```

## Capture And Emulate

Packet capture and collection helper scripts are local-only and are not included
in this repository. Use your own capture tooling if packet traces are needed,
and run the emulator directly against the target MQTT broker:

```powershell
py .\src\attack_simulator\ransomware_like_mqtt_simulator.py --execute --host 192.168.35.2 --port 1883
py .\src\attack_simulator\scenarios\worm_fast.py --execute --variant low --seed 1 --host 192.168.35.2 --port 1883
```

The full collection matrix used for the curated results is 8 behavior profiles
x 3 variants x 3 seeds.

## Preprocess

Use Python 3.9+ with `scapy`, `pandas`, and `pyarrow`:

```powershell
python .\src\preprocessing\pcap_to_lfses_flows.py
python .\src\preprocessing\build_lfses_windows.py --feature-set network_only --graph-mode endpoint
python .\src\preprocessing\build_lfses_windows.py --feature-set semantic_enhanced --graph-mode device_phase
python .\src\preprocessing\build_lfses_windows.py --feature-set semantic_enhanced --graph-mode device_topic
```

## Experiments

Use the `QEC` conda environment:

```powershell
conda run -n QEC python .\src\experiments\run_lfses_full_experiment.py
conda run -n QEC python .\src\experiments\run_lfses_diagnostics.py
```

Main results are written under:

```text
data\processed\experiments
```

## Tests

```powershell
python -m unittest discover -s .\src\preprocessing -p "test_*.py"
py -m unittest discover -s .\src\attack_simulator -p "test_*.py"
```
