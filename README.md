# LFSES IoT Ransomware Communication Emulation

This repository contains a safe MQTT traffic-level ransomware-like emulator,
pcap preprocessing code, LFSES window graph builders, and experiment runners.

## Canonical Layout

```text
src/
  attack_simulator/     Safe MQTT behavior emulator
  preprocessing/        pcapng -> packet rows -> window node/edge tables
  experiments/          Smoke, full, and diagnostic experiments

scripts/                Packet capture helper scripts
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

`data/`, `video_record/`, capture path files, and the real
`config/rashpi.mqtt` are intentionally ignored by Git. Create the local MQTT
configuration from the example before collecting traffic:

```powershell
Copy-Item .\config\rashpi.mqtt.example .\config\rashpi.mqtt
```

## Capture And Emulate

Run PowerShell as Administrator for packet capture:

```powershell
.\scripts\start_mqtt_capture.ps1 -Broker 192.168.35.2 -Port 1883
.\scripts\run_attack_collection.ps1 -Execute -IdleSeconds 20
.\scripts\stop_mqtt_capture.ps1
```

`run_attack_collection.ps1` runs the 72 attack-family combinations
sequentially: 8 profiles x 3 variants x 3 seeds. It writes a collection CSV and
JSONL with `run_id`, profile, variant, seed, start/end UTC, and manifest paths
so the long pcap can be sliced later.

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
