#!/usr/bin/env python3
"""
Convert MQTT pcapng captures into the minimal LFSES flow schema.

Input convention:
  data/raw/Normal/*.pcapng      -> label=0, split=train
  data/raw/Ransomware/*.pcapng  -> label=1, split=validation

The extractor is packet-level by design. It emits one row per TCP/UDP packet
and enriches MQTT PUBLISH packets with topic, payload size, phase, device ID,
and message type when available.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python 3.8 fallback for the default local cutoff timezone.
    def ZoneInfo(timezone_name: str) -> timezone:
        if timezone_name in {"UTC", "Etc/UTC", "Z"}:
            return timezone.utc
        if timezone_name == "Asia/Seoul":
            return timezone(timedelta(hours=9), name="Asia/Seoul")
        raise ValueError("Python 3.9+ is required for arbitrary IANA time zones.")


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = ROOT / "data" / "raw"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "processed" / "lfses_flows"
MQTT_DEFAULT_PORT = 1883

REQUIRED_COLUMNS = [
    "timestamp",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "packet_size",
    "topic",
    "payload_size",
    "scenario",
    "label",
]

OUTPUT_COLUMNS = REQUIRED_COLUMNS + [
    "payload_size_normalized",
    "payload_size_log",
    "mqtt_topic",
    "topic_depth",
    "topic_root",
    "mqtt_phase",
    "device_id",
    "message_type",
    "split",
    "packet_index",
    "source_file",
    "source_stem",
    "collection_id",
    "run_id",
    "profile",
    "variant",
    "seed",
    "scenario_family",
]

MQTT_TYPE_NAMES = {
    1: "CONNECT",
    2: "CONNACK",
    3: "PUBLISH",
    4: "PUBACK",
    5: "PUBREC",
    6: "PUBREL",
    7: "PUBCOMP",
    8: "SUBSCRIBE",
    9: "SUBACK",
    10: "UNSUBSCRIBE",
    11: "UNSUBACK",
    12: "PINGREQ",
    13: "PINGRESP",
    14: "DISCONNECT",
    15: "AUTH",
}


@dataclass(frozen=True)
class MqttInfo:
    message_type: str = ""
    topic: str = ""
    payload_size: int = 0
    payload_json: dict[str, Any] | None = None


def import_scapy_layers():
    try:
        from scapy.all import IP, IPv6, TCP, UDP, Raw, PcapNgReader
    except ImportError as exc:
        raise RuntimeError(
            "scapy is required. Install in the active environment with: "
            "python -m pip install scapy"
        ) from exc
    return IP, IPv6, TCP, UDP, Raw, PcapNgReader


def scenario_from_path(path: Path) -> tuple[str, int, str]:
    parent = path.parent.name.strip()
    normalized = parent.lower()
    if normalized == "normal":
        return "normal", 0, "train"
    if normalized in {"ransomware", "ransomeware", "attack"}:
        return "ransomware", 1, "validation"
    return normalized or "unknown", -1, "unknown"


def decode_mqtt_remaining_length(data: bytes, offset: int = 1) -> tuple[int, int] | None:
    multiplier = 1
    value = 0
    cursor = offset
    while cursor < len(data):
        byte = data[cursor]
        value += (byte & 127) * multiplier
        cursor += 1
        if byte & 128 == 0:
            return value, cursor
        multiplier *= 128
        if multiplier > 128 * 128 * 128:
            return None
    return None


def decode_utf8_field(data: bytes, offset: int) -> tuple[str, int] | None:
    if offset + 2 > len(data):
        return None
    length = int.from_bytes(data[offset : offset + 2], byteorder="big")
    start = offset + 2
    end = start + length
    if end > len(data):
        return None
    return data[start:end].decode("utf-8", errors="replace"), end


def parse_payload_json(payload: bytes) -> dict[str, Any] | None:
    if not payload:
        return None
    stripped = payload.strip()
    if not stripped.startswith(b"{"):
        return None
    try:
        parsed = json.loads(stripped.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_mqtt_packet(data: bytes) -> MqttInfo:
    if not data:
        return MqttInfo()
    packet_type = data[0] >> 4
    flags = data[0] & 0x0F
    message_type = MQTT_TYPE_NAMES.get(packet_type, f"MQTT_TYPE_{packet_type}")
    decoded = decode_mqtt_remaining_length(data)
    if decoded is None:
        return MqttInfo(message_type=message_type)
    remaining_length, cursor = decoded
    packet_end = min(len(data), cursor + remaining_length)

    if packet_type == 3:
        topic_result = decode_utf8_field(data, cursor)
        if topic_result is None:
            return MqttInfo(message_type=message_type)
        topic, cursor = topic_result
        qos = (flags & 0x06) >> 1
        if qos > 0:
            cursor += 2
        app_payload = data[cursor:packet_end] if cursor <= packet_end else b""
        return MqttInfo(
            message_type=message_type,
            topic=topic,
            payload_size=len(app_payload),
            payload_json=parse_payload_json(app_payload),
        )

    if packet_type in {8, 10}:
        cursor += 2
        topic_result = decode_utf8_field(data, cursor)
        topic = topic_result[0] if topic_result else ""
        return MqttInfo(message_type=message_type, topic=topic, payload_size=0)

    return MqttInfo(message_type=message_type, payload_size=0)


def infer_topic_metadata(topic: str, payload_json: dict[str, Any] | None) -> tuple[str, str, str]:
    phase = ""
    device_id = ""
    message_type = ""
    if payload_json:
        phase = str(payload_json.get("phase") or "")
        device_id = str(payload_json.get("device_id") or "")

    parts = [part for part in topic.split("/") if part]
    if "touch" in parts and "auth" in parts:
        message_type = "auth_attempt"
        phase = phase or "initial_access_auth_burst"
    elif "probe" in parts:
        message_type = "topic_probe"
        phase = phase or "recon_topic_probe"
    elif "device" in parts and "beacon" in parts:
        message_type = "propagation_beacon"
        phase = phase or "propagation_like_publish"
    elif "privilege" in parts:
        message_type = "privilege_signal"
        phase = phase or "privilege_escalation_attempt_simulated"
    elif "command" in parts:
        message_type = "command"
        phase = phase or "command_and_control_burst"
    elif "status" in parts:
        message_type = "state_signal"
        phase = phase or "impact_state_signal"
    elif "data_discovery" in parts:
        message_type = "data_discovery_signal"
        phase = phase or "data_discovery_pressure_signal"
    elif "extortion" in parts:
        message_type = "extortion_pressure_signal"
        phase = phase or "exfiltration_pressure_signal"
    elif "identity" in parts:
        message_type = "identity_lotl_signal"
        phase = phase or "identity_lotl_signal"
    elif "infrastructure" in parts:
        message_type = "infrastructure_targeting_signal"
        phase = phase or "infrastructure_targeting_signal"
    elif "recovery" in parts:
        message_type = "recovery_inhibition_signal"
        phase = phase or "recovery_inhibition_signal"

    if not device_id:
        for marker in ("device", "privilege", "command", "status", "data_discovery", "identity", "infrastructure", "recovery"):
            if marker in parts:
                index = parts.index(marker)
                if index + 1 < len(parts):
                    device_id = parts[index + 1]
                    break
        if not device_id and "extortion" in parts:
            index = parts.index("extortion")
            if index + 2 < len(parts):
                device_id = parts[index + 2]

    return phase, device_id, message_type


def topic_depth(topic: str) -> int:
    return len([part for part in topic.split("/") if part])


def topic_root(topic: str) -> str:
    parts = [part for part in topic.split("/") if part]
    if len(parts) >= 2:
        return "/".join(parts[:2])
    return parts[0] if parts else ""


def iso_timestamp(packet_time: Any) -> str:
    try:
        value = float(packet_time)
    except (TypeError, ValueError):
        value = 0.0
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(timespec="microseconds")


def parse_cutoff_epoch(value: str | None, timezone_name: str) -> float | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
    return parsed.astimezone(timezone.utc).timestamp()


def parse_utc_epoch(value: str) -> float:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).timestamp()


def packet_row(
    path: Path,
    packet: Any,
    packet_index: int,
    packet_epoch: float,
    src_ip: str,
    dst_ip: str,
    protocol: str,
    src_port: int | str,
    dst_port: int | str,
    mqtt_info: MqttInfo,
    scenario: str,
    label: int,
    split: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mqtt_phase, device_id, inferred_message_type = infer_topic_metadata(
        mqtt_info.topic,
        mqtt_info.payload_json,
    )
    message_type = mqtt_info.message_type
    if inferred_message_type:
        message_type = f"{message_type}:{inferred_message_type}" if message_type else inferred_message_type
    metadata = metadata or {}
    source_stem = str(metadata.get("run_id") or path.stem)
    return {
        "timestamp": iso_timestamp(packet_epoch),
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "src_port": src_port,
        "dst_port": dst_port,
        "protocol": protocol,
        "packet_size": len(bytes(packet)),
        "topic": mqtt_info.topic,
        "payload_size": mqtt_info.payload_size,
        "payload_size_normalized": min(mqtt_info.payload_size, 512),
        "payload_size_log": round(math.log1p(mqtt_info.payload_size), 6),
        "scenario": scenario,
        "label": label,
        "mqtt_topic": mqtt_info.topic,
        "topic_depth": topic_depth(mqtt_info.topic),
        "topic_root": topic_root(mqtt_info.topic),
        "mqtt_phase": mqtt_phase,
        "device_id": device_id,
        "message_type": message_type,
        "split": split,
        "packet_index": packet_index,
        "source_file": str(path),
        "source_stem": source_stem,
        "collection_id": metadata.get("collection_id", ""),
        "run_id": metadata.get("run_id", ""),
        "profile": metadata.get("profile", ""),
        "variant": metadata.get("variant", ""),
        "seed": metadata.get("seed", ""),
        "scenario_family": metadata.get("scenario_family", metadata.get("profile", "")),
    }


def extract_rows_from_pcap(
    path: Path,
    mqtt_port: int,
    cutoff_epoch: float | None = None,
    scenario_override: str | None = None,
    label_override: int | None = None,
    split_override: str | None = None,
) -> list[dict[str, Any]]:
    IP, IPv6, TCP, UDP, Raw, PcapNgReader = import_scapy_layers()
    scenario, label, split = scenario_from_path(path)
    if scenario_override is not None:
        scenario = scenario_override
    if label_override is not None:
        label = label_override
    if split_override is not None:
        split = split_override
    rows: list[dict[str, Any]] = []

    with PcapNgReader(str(path)) as reader:
        for packet_index, packet in enumerate(reader, start=1):
            try:
                packet_epoch = float(getattr(packet, "time", 0.0))
            except (TypeError, ValueError):
                packet_epoch = 0.0
            if cutoff_epoch is not None and packet_epoch >= cutoff_epoch:
                continue

            src_ip = dst_ip = ""
            if packet.haslayer(IP):
                src_ip = packet[IP].src
                dst_ip = packet[IP].dst
            elif packet.haslayer(IPv6):
                src_ip = packet[IPv6].src
                dst_ip = packet[IPv6].dst
            else:
                continue

            protocol = ""
            src_port: int | str = ""
            dst_port: int | str = ""
            raw_payload = b""
            if packet.haslayer(TCP):
                protocol = "TCP"
                src_port = int(packet[TCP].sport)
                dst_port = int(packet[TCP].dport)
                if packet.haslayer(Raw):
                    raw_payload = bytes(packet[Raw].load)
            elif packet.haslayer(UDP):
                protocol = "UDP"
                src_port = int(packet[UDP].sport)
                dst_port = int(packet[UDP].dport)
                if packet.haslayer(Raw):
                    raw_payload = bytes(packet[Raw].load)
            else:
                continue

            mqtt_info = MqttInfo()
            if raw_payload and (src_port == mqtt_port or dst_port == mqtt_port):
                mqtt_info = parse_mqtt_packet(raw_payload)

            rows.append(
                packet_row(
                    path,
                    packet,
                    packet_index,
                    packet_epoch,
                    src_ip,
                    dst_ip,
                    protocol,
                    src_port,
                    dst_port,
                    mqtt_info,
                    scenario,
                    label,
                    split,
                )
            )
    return rows


def load_collection_intervals(
    collection_csv: Path,
    start_buffer_seconds: float,
    end_buffer_seconds: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with collection_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("exit_code", "")).strip() not in {"0", "0.0"}:
                continue
            start_epoch = parse_utc_epoch(row["start_utc"]) - start_buffer_seconds
            end_epoch = parse_utc_epoch(row["end_utc"]) + end_buffer_seconds
            records.append(
                {
                    **row,
                    "start_epoch": start_epoch,
                    "end_epoch": end_epoch,
                    "scenario_family": row.get("profile", ""),
                }
            )
    return sorted(records, key=lambda item: item["start_epoch"])


def find_interval(packet_epoch: float, intervals: list[dict[str, Any]], start_index: int) -> tuple[dict[str, Any] | None, int]:
    index = start_index
    while index < len(intervals) and packet_epoch > intervals[index]["end_epoch"]:
        index += 1
    if index < len(intervals) and intervals[index]["start_epoch"] <= packet_epoch <= intervals[index]["end_epoch"]:
        return intervals[index], index
    return None, index


def extract_rows_from_collection_pcap(
    path: Path,
    collection_csv: Path,
    mqtt_port: int,
    start_buffer_seconds: float,
    end_buffer_seconds: float,
) -> list[dict[str, Any]]:
    IP, IPv6, TCP, UDP, Raw, PcapNgReader = import_scapy_layers()
    intervals = load_collection_intervals(collection_csv, start_buffer_seconds, end_buffer_seconds)
    rows: list[dict[str, Any]] = []
    interval_index = 0
    with PcapNgReader(str(path)) as reader:
        for packet_index, packet in enumerate(reader, start=1):
            try:
                packet_epoch = float(getattr(packet, "time", 0.0))
            except (TypeError, ValueError):
                continue
            interval, interval_index = find_interval(packet_epoch, intervals, interval_index)
            if interval is None:
                continue

            src_ip = dst_ip = ""
            if packet.haslayer(IP):
                src_ip = packet[IP].src
                dst_ip = packet[IP].dst
            elif packet.haslayer(IPv6):
                src_ip = packet[IPv6].src
                dst_ip = packet[IPv6].dst
            else:
                continue

            protocol = ""
            src_port: int | str = ""
            dst_port: int | str = ""
            raw_payload = b""
            if packet.haslayer(TCP):
                protocol = "TCP"
                src_port = int(packet[TCP].sport)
                dst_port = int(packet[TCP].dport)
                if packet.haslayer(Raw):
                    raw_payload = bytes(packet[Raw].load)
            elif packet.haslayer(UDP):
                protocol = "UDP"
                src_port = int(packet[UDP].sport)
                dst_port = int(packet[UDP].dport)
                if packet.haslayer(Raw):
                    raw_payload = bytes(packet[Raw].load)
            else:
                continue

            mqtt_info = MqttInfo()
            if raw_payload and (src_port == mqtt_port or dst_port == mqtt_port):
                mqtt_info = parse_mqtt_packet(raw_payload)

            rows.append(
                packet_row(
                    path,
                    packet,
                    packet_index,
                    packet_epoch,
                    src_ip,
                    dst_ip,
                    protocol,
                    src_port,
                    dst_port,
                    mqtt_info,
                    scenario=str(interval.get("profile", "ransomware")),
                    label=1,
                    split="validation",
                    metadata=interval,
                )
            )
    return rows


def discover_pcaps(raw_root: Path, include_pattern: str = "*.pcap*") -> list[Path]:
    if raw_root.is_file():
        return [raw_root]
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
    pcaps = sorted(
        path
        for path in raw_root.rglob(include_pattern)
        if path.suffix.lower() in {".pcap", ".pcapng"}
    )
    if not pcaps:
        raise FileNotFoundError(f"No pcap or pcapng files found under: {raw_root} pattern={include_pattern}")
    return pcaps


def write_csv(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})


def write_parquet_if_available(rows: list[dict[str, Any]], path: Path) -> bool:
    try:
        import pandas as pd
    except ImportError:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    frame.to_parquet(path, index=False)
    return True


def write_manifest(records: list[dict[str, Any]], output_root: Path, extraction_policy: dict[str, Any]) -> Path:
    manifest_path = output_root / "preprocessing_manifest.json"
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "required_columns": REQUIRED_COLUMNS,
        "output_columns": OUTPUT_COLUMNS,
        "files": records,
        "label_policy": {
            "data/raw/Normal": {"label": 0, "split": "train"},
            "data/raw/Ransomware": {"label": 1, "split": "validation"},
        },
        "extraction_policy": extraction_policy,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract LFSES minimal flow schema from MQTT pcapng files.")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT, help="data/raw root or a single pcap path")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="processed output directory")
    parser.add_argument("--mqtt-port", type=int, default=MQTT_DEFAULT_PORT, help="MQTT broker port to parse")
    parser.add_argument("--no-parquet", action="store_true", help="write CSV only")
    parser.add_argument("--combined-name", default="all_flows", help="combined output basename")
    parser.add_argument("--include-pattern", default="*.pcap*", help="pcap filename glob under raw-root")
    parser.add_argument("--cutoff-before-local", help="keep packets strictly before this local datetime, e.g. 2026-05-29T00:06:00")
    parser.add_argument("--local-timezone", default="Asia/Seoul", help="timezone for --cutoff-before-local")
    parser.add_argument("--scenario-override", help="force scenario name for all selected pcaps")
    parser.add_argument("--label-override", type=int, choices=(-1, 0, 1), help="force label for all selected pcaps")
    parser.add_argument("--split-override", help="force split for all selected pcaps")
    parser.add_argument("--collection-csv", type=Path, help="attack_collection_*.csv used to slice one long pcap")
    parser.add_argument("--slice-start-buffer-seconds", type=float, default=1.0, help="seconds added before each run start")
    parser.add_argument("--slice-end-buffer-seconds", type=float, default=2.0, help="seconds added after each run end")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pcaps = discover_pcaps(args.raw_root, include_pattern=args.include_pattern)
    cutoff_epoch = parse_cutoff_epoch(args.cutoff_before_local, args.local_timezone)
    manifest_records: list[dict[str, Any]] = []
    combined_rows: list[dict[str, Any]] = []

    for pcap_path in pcaps:
        if args.collection_csv:
            rows = extract_rows_from_collection_pcap(
                pcap_path,
                collection_csv=args.collection_csv,
                mqtt_port=args.mqtt_port,
                start_buffer_seconds=args.slice_start_buffer_seconds,
                end_buffer_seconds=args.slice_end_buffer_seconds,
            )
            scenario, label, split = "attack_collection", 1, "validation"
        else:
            rows = extract_rows_from_pcap(
                pcap_path,
                mqtt_port=args.mqtt_port,
                cutoff_epoch=cutoff_epoch,
                scenario_override=args.scenario_override,
                label_override=args.label_override,
                split_override=args.split_override,
            )
            scenario, label, split = scenario_from_path(pcap_path)
            if args.scenario_override is not None:
                scenario = args.scenario_override
            if args.label_override is not None:
                label = args.label_override
            if args.split_override is not None:
                split = args.split_override
        out_dir = args.output_root / scenario
        csv_path = out_dir / f"{pcap_path.stem}_flows.csv"
        parquet_path = out_dir / f"{pcap_path.stem}_flows.parquet"
        write_csv(rows, csv_path)
        parquet_written = False if args.no_parquet else write_parquet_if_available(rows, parquet_path)

        combined_rows.extend(rows)
        manifest_records.append(
            {
                "source": str(pcap_path),
                "scenario": scenario,
                "label": label,
                "split": split,
                "rows": len(rows),
                "mqtt_publish_rows": sum(1 for row in rows if str(row.get("message_type", "")).startswith("PUBLISH")),
                "run_count": len({row.get("run_id") for row in rows if row.get("run_id")}),
                "csv": str(csv_path),
                "parquet": str(parquet_path) if parquet_written else "",
            }
        )
        print(f"{pcap_path} -> rows={len(rows)} csv={csv_path}")

    combined_csv = args.output_root / f"{args.combined_name}.csv"
    combined_parquet = args.output_root / f"{args.combined_name}.parquet"
    write_csv(combined_rows, combined_csv)
    combined_parquet_written = False if args.no_parquet else write_parquet_if_available(combined_rows, combined_parquet)
    manifest_records.append(
        {
            "source": "combined",
            "scenario": "all",
            "label": "mixed",
            "split": "mixed",
            "rows": len(combined_rows),
            "mqtt_publish_rows": sum(1 for row in combined_rows if str(row.get("message_type", "")).startswith("PUBLISH")),
            "csv": str(combined_csv),
            "parquet": str(combined_parquet) if combined_parquet_written else "",
        }
    )
    manifest_path = write_manifest(
        manifest_records,
        args.output_root,
        {
            "raw_root": str(args.raw_root),
            "include_pattern": args.include_pattern,
            "mqtt_port": args.mqtt_port,
            "cutoff_before_local": args.cutoff_before_local or "",
            "local_timezone": args.local_timezone,
            "scenario_override": args.scenario_override or "",
            "label_override": args.label_override if args.label_override is not None else "",
            "split_override": args.split_override or "",
            "combined_name": args.combined_name,
            "collection_csv": str(args.collection_csv) if args.collection_csv else "",
            "slice_start_buffer_seconds": args.slice_start_buffer_seconds,
            "slice_end_buffer_seconds": args.slice_end_buffer_seconds,
        },
    )
    print(f"combined_csv={combined_csv}")
    if combined_parquet_written:
        print(f"combined_parquet={combined_parquet}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
