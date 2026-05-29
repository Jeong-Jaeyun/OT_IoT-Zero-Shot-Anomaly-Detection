import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pcap_to_lfses_flows as extractor


def mqtt_publish_frame(topic: str, payload: dict) -> bytes:
    topic_bytes = topic.encode("utf-8")
    payload_bytes = json.dumps(payload).encode("utf-8")
    variable_header = len(topic_bytes).to_bytes(2, "big") + topic_bytes
    remaining = len(variable_header) + len(payload_bytes)
    encoded_remaining = bytearray()
    value = remaining
    while True:
        encoded_byte = value % 128
        value //= 128
        if value > 0:
            encoded_byte |= 128
        encoded_remaining.append(encoded_byte)
        if value == 0:
            break
    return bytes([0x30]) + bytes(encoded_remaining) + variable_header + payload_bytes


class PcapToLfsesFlowTests(unittest.TestCase):
    def test_parse_mqtt_publish_json_payload(self):
        payload = {
            "phase": "command_and_control_burst",
            "device_id": "pi-edge-01",
        }
        frame = mqtt_publish_frame("gpio/security/command/pi-edge-01", payload)
        info = extractor.parse_mqtt_packet(frame)
        self.assertEqual(info.message_type, "PUBLISH")
        self.assertEqual(info.topic, "gpio/security/command/pi-edge-01")
        self.assertEqual(info.payload_json["phase"], "command_and_control_burst")

    def test_infer_topic_metadata(self):
        phase, device_id, message_type = extractor.infer_topic_metadata(
            "gpio/security/privilege/sensor-01",
            None,
        )
        self.assertEqual(phase, "privilege_escalation_attempt_simulated")
        self.assertEqual(device_id, "sensor-01")
        self.assertEqual(message_type, "privilege_signal")

    def test_scenario_label_policy(self):
        normal = Path("data") / "raw" / "Normal" / "capture.pcapng"
        attack = Path("data") / "raw" / "Ransomware" / "capture.pcapng"
        self.assertEqual(extractor.scenario_from_path(normal), ("normal", 0, "train"))
        self.assertEqual(extractor.scenario_from_path(attack), ("ransomware", 1, "validation"))

    def test_cutoff_local_datetime_is_converted_to_utc_epoch(self):
        cutoff = extractor.parse_cutoff_epoch("2026-05-29T00:06:00", "Asia/Seoul")
        self.assertEqual(extractor.iso_timestamp(cutoff), "2026-05-28T15:06:00.000000+00:00")

    def test_collection_interval_lookup(self):
        intervals = [
            {"start_epoch": 10.0, "end_epoch": 20.0, "run_id": "a"},
            {"start_epoch": 30.0, "end_epoch": 40.0, "run_id": "b"},
        ]
        interval, index = extractor.find_interval(15.0, intervals, 0)
        self.assertEqual(interval["run_id"], "a")
        interval, index = extractor.find_interval(25.0, intervals, index)
        self.assertIsNone(interval)
        interval, index = extractor.find_interval(35.0, intervals, index)
        self.assertEqual(interval["run_id"], "b")

    def test_topic_structure_features(self):
        topic = "gpio/security/command/pi-edge-01"
        self.assertEqual(extractor.topic_depth(topic), 4)
        self.assertEqual(extractor.topic_root(topic), "gpio/security")


if __name__ == "__main__":
    unittest.main()
