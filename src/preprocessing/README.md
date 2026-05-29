# LFSES Pcap Preprocessing

This tool converts `data\raw` packet captures into the minimal LFSES input
schema described in `preprocessing.md`.

## Run

Use Python 3.9+ from the project root:

```powershell
python .\src\preprocessing\pcap_to_lfses_flows.py
python .\src\preprocessing\build_lfses_windows.py
```

The default window build is the main no-semantic-leakage setting:

```text
feature_set=network_only
graph_mode=endpoint
group_by_source_file=true
```

For the semantic ablation:

```powershell
python .\src\preprocessing\build_lfses_windows.py --feature-set semantic_enhanced --graph-mode device_phase
```

Outputs are written to:

```text
data\processed\lfses_flows
```

Each pcap produces:

- `<pcap_stem>_flows.csv`
- `<pcap_stem>_flows.parquet` when pandas/pyarrow are available

The tool also writes:

- `all_flows.csv`
- `all_flows.parquet`
- `preprocessing_manifest.json`

## Label Policy

- `data\raw\Normal\*.pcapng`: `label=0`, `split=train`
- `data\raw\Ransomware\*.pcapng`: `label=1`, `split=validation`

For mislabeled capture folders or time-bounded captures, force the label and
apply a local-time cutoff explicitly:

```powershell
python .\src\preprocessing\pcap_to_lfses_flows.py `
  --raw-root .\data\raw\Ransomware `
  --include-pattern "mqtt_capture_20260528_*.pcapng" `
  --output-root .\data\processed\lfses_flows\normal_20260528_29 `
  --combined-name normal_20260528_29_flows `
  --scenario-override normal `
  --label-override 0 `
  --split-override train `
  --cutoff-before-local "2026-05-29T00:06:00"
```

## Minimal Columns

```text
timestamp, src_ip, dst_ip, src_port, dst_port, protocol,
packet_size, topic, payload_size, scenario, label
```

Additional MQTT columns are included when parseable:

```text
mqtt_topic, topic_depth, topic_root, mqtt_phase, device_id, message_type
```

Leakage-resistant payload features are also emitted:

```text
payload_size_normalized = min(payload_size, 512)
payload_size_log = log1p(payload_size)
```

## Window Graph Outputs

`build_lfses_windows.py` constructs 1-second windows by default:

```text
data\processed\lfses_windows\network_only_endpoint\window_nodes.csv
data\processed\lfses_windows\network_only_endpoint\window_edges.csv
data\processed\lfses_windows\network_only_endpoint\window_manifest.json
```

Node features:

```text
publish_count, payload_energy, topic_diversity,
command_ratio, phase_entropy, phase_transition_rate
```

In `network_only`, semantic-only features are retained as columns but set to
zero. In `semantic_enhanced`, they are populated for ablation analysis.

Adjacency edges:

```text
src_node, dst_node, weight, weight_log, payload_energy, topic_diversity
```

Graph modes:

- `endpoint`: `src_ip -> dst_ip`, recommended as the V1 main result.
- `device_topic`: `device_id/src_ip -> topic_root/dst_ip`.
- `device_phase`: `device_id/src_ip -> mqtt_phase/topic_root/dst_ip`, recommended only for semantic ablation.

Windows are built per `source_file` by default so Normal and Ransomware captures
do not share one large global clock.
