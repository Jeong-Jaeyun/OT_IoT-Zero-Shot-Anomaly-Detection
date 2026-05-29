import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_lfses_windows as windows


class BuildLfsesWindowsTests(unittest.TestCase):
    def test_builds_node_and_edge_windows(self):
        frame = pd.DataFrame(
            [
                {
                    "timestamp": "2026-05-27T00:00:00.100000+00:00",
                    "scenario": "ransomware",
                    "label": 1,
                    "split": "validation",
                    "src_ip": "10.0.0.1",
                    "dst_ip": "10.0.0.2",
                    "payload_size": 700,
                    "payload_size_normalized": 512,
                    "topic": "gpio/security/command/pi-edge-01",
                    "topic_root": "gpio/security",
                    "mqtt_phase": "command_and_control_burst",
                    "device_id": "pi-edge-01",
                    "message_type": "PUBLISH:command",
                },
                {
                    "timestamp": "2026-05-27T00:00:00.300000+00:00",
                    "scenario": "ransomware",
                    "label": 1,
                    "split": "validation",
                    "src_ip": "10.0.0.1",
                    "dst_ip": "10.0.0.2",
                    "payload_size": 20,
                    "payload_size_normalized": 20,
                    "topic": "gpio/security/status/pi-edge-01",
                    "topic_root": "gpio/security",
                    "mqtt_phase": "impact_state_signal",
                    "device_id": "pi-edge-01",
                    "message_type": "PUBLISH:state_signal",
                },
            ]
        )
        nodes, edges = windows.build_windows(
            frame,
            window_seconds=1.0,
            graph_mode="device_phase",
            feature_set="semantic_enhanced",
        )
        self.assertEqual(len(nodes), 1)
        self.assertGreaterEqual(len(edges), 2)
        node = nodes.iloc[0]
        self.assertEqual(node["node_id"], "device:pi-edge-01")
        self.assertEqual(node["window_id"], "unknown:0")
        self.assertEqual(node["local_window_id"], 0)
        self.assertEqual(node["publish_count"], 2)
        self.assertEqual(node["topic_diversity"], 2)
        self.assertEqual(node["command_ratio"], 0.5)
        self.assertGreater(node["phase_transition_rate"], 0)
        self.assertGreater(node["payload_energy"], 512 * 512)
        self.assertIn("weight_log", edges.columns)

    def test_network_only_endpoint_zeroes_semantic_features(self):
        frame = pd.DataFrame(
            [
                {
                    "timestamp": "2026-05-27T00:00:00.100000+00:00",
                    "scenario": "normal",
                    "label": 0,
                    "split": "train",
                    "src_ip": "10.0.0.1",
                    "dst_ip": "10.0.0.2",
                    "payload_size": 10,
                    "payload_size_normalized": 10,
                    "topic": "gpio/security/status/pi-edge-01",
                    "topic_root": "gpio/security",
                    "mqtt_phase": "impact_state_signal",
                    "device_id": "pi-edge-01",
                    "message_type": "PUBLISH:state_signal",
                    "source_file": "normal_capture.pcapng",
                    "source_stem": "normal_capture",
                }
            ]
        )
        nodes, edges = windows.build_windows(
            frame,
            window_seconds=1.0,
            graph_mode="endpoint",
            feature_set="network_only",
        )
        self.assertEqual(nodes.iloc[0]["node_id"], "ip:10.0.0.1")
        self.assertEqual(edges.iloc[0]["dst_node"], "ip:10.0.0.2")
        self.assertEqual(nodes.iloc[0]["command_ratio"], 0.0)
        self.assertEqual(nodes.iloc[0]["phase_entropy"], 0.0)


if __name__ == "__main__":
    unittest.main()
