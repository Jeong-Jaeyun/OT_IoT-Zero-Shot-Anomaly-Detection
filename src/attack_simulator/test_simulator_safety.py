import json
import os
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "scenarios"))

import ransomware_like_mqtt_simulator as simulator
import _profile_runner


class SimulatorSafetyTests(unittest.TestCase):
    def setUp(self):
        config_path = Path(__file__).with_name("scenario_config.json")
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.config = simulator.apply_traffic_variant(raw_config, "aggressive")
        self.events = simulator.build_events(self.config, "test-scenario", seed=1234)
        simulator.enrich_events(self.events, self.config, seed=1234)

    def test_expected_message_count(self):
        expected = sum(self.config["counts"].values())
        self.assertEqual(len(self.events), expected)

    def test_all_events_are_marked_safe_simulation(self):
        simulator.validate_events(self.events, max_messages=200)
        for event in self.events:
            self.assertTrue(event.payload["simulation"])
            self.assertFalse(event.payload["destructive_action"])
            self.assertTrue(event.payload["safe_emulation_only"])
            self.assertTrue(event.payload["no_real_encryption"])
            self.assertTrue(event.payload["no_file_destruction"])
            self.assertTrue(event.payload["no_privilege_escalation"])
            self.assertTrue(event.payload["no_persistence"])
            self.assertTrue(event.payload["no_data_exfiltration"])
            self.assertTrue(event.payload["no_infrastructure_impact"])
            self.assertTrue(event.payload["no_identity_abuse"])
            self.assertIsNot(event.payload.get("privilege_escalation_applied"), True)
            self.assertIsNot(event.payload.get("system_privilege_changed"), True)
            self.assertIsNot(event.payload.get("actual_locked_state_changed"), True)
            self.assertIsNot(event.payload.get("exfiltration_performed"), True)
            self.assertIsNot(event.payload.get("infrastructure_impact_attempted"), True)
            self.assertIsNot(event.payload.get("credential_accessed"), True)

    def test_command_events_are_simulation_only(self):
        command_events = [
            event for event in self.events
            if event.payload["phase"] == "command_and_control_burst"
        ]
        self.assertGreater(len(command_events), 0)
        for event in command_events:
            self.assertIn(event.payload["command"], self.config["safe_commands"])
            self.assertTrue(event.payload["command_is_simulated"])
            self.assertEqual(event.payload["effect"], "mqtt_signal_only")
            self.assertFalse(event.payload["requested_action_applied"])

    def test_topics_stay_under_configured_namespace(self):
        base = self.config["base_topic"].strip("/") + "/"
        for event in self.events:
            self.assertTrue(event.topic.startswith(base), event.topic)

    def test_events_include_lfses_metadata(self):
        for event in self.events:
            self.assertIn("scheduled_offset_seconds", event.payload)
            self.assertIn("edge_source", event.payload)
            self.assertIn("edge_target", event.payload)
            self.assertIn("lf_feature_hint", event.payload)
            self.assertEqual(event.payload["emulation_layer"], "mqtt_network_traffic")
            self.assertEqual(event.payload["traffic_variant"], "aggressive")

    def test_privilege_escalation_phase_is_signal_only(self):
        privilege_events = [
            event for event in self.events
            if event.payload["phase"] == "privilege_escalation_attempt_simulated"
        ]
        self.assertGreater(len(privilege_events), 0)
        for event in privilege_events:
            self.assertIn(event.payload["privilege_signal"], self.config["safe_privilege_signals"])
            self.assertFalse(event.payload["privilege_escalation_applied"])
            self.assertFalse(event.payload["system_privilege_changed"])
            self.assertFalse(event.payload["account_modified"])
            self.assertFalse(event.payload["service_modified"])
            self.assertFalse(event.payload["permission_modified"])
            self.assertEqual(event.payload["effect"], "mqtt_signal_only")

    def test_impact_phase_uses_simulated_signal_terms(self):
        impact_events = [
            event for event in self.events
            if event.payload["phase"] == "impact_state_signal"
        ]
        self.assertGreater(len(impact_events), 0)
        for event in impact_events:
            self.assertNotIn("locked_state", event.payload)
            self.assertTrue(event.payload["lock_signal_simulated"])
            self.assertTrue(event.payload["state_transition_emulated"])
            self.assertFalse(event.payload["actual_locked_state_changed"])

    def test_stealth_variant_uses_slower_burst_rhythm(self):
        config_path = Path(__file__).with_name("scenario_config.json")
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        stealth_config = simulator.apply_traffic_variant(raw_config, "stealth")
        self.assertEqual(stealth_config["timing"]["burst_delay_seconds"], 0.15)
        stealth_events = simulator.build_events(stealth_config, "test-stealth", seed=1234)
        simulator.enrich_events(stealth_events, stealth_config, seed=1234)
        for event in stealth_events:
            self.assertEqual(event.payload["traffic_variant"], "stealth")

    def test_markov_profiles_are_safe_and_non_sequential(self):
        profiles = [
            "worm_fast",
            "human_operated",
            "privilege_heavy",
            "stealth_dwell",
            "data_only_extortion",
            "multi_extortion_quad_pressure",
            "cross_platform_infra",
            "identity_lotl",
        ]
        for profile in profiles:
            with self.subTest(profile=profile):
                config = simulator.apply_behavior_profile(self.config, profile)
                events = simulator.build_events(config, f"test-{profile}", seed=4321)
                simulator.enrich_events(events, config, seed=4321)
                simulator.validate_events(events, max_messages=200)
                phases = [event.payload["phase"] for event in events]
                self.assertEqual(len(events), config["behavior_profile"]["target_messages"])
                self.assertGreaterEqual(len(set(phases)), 4)
                self.assertLess(len([left for left, right in zip(phases, phases[1:]) if left != right]), len(phases))
                for event in events:
                    self.assertEqual(event.payload["behavior_profile"], profile)

    def test_data_extortion_profile_never_transfers_data(self):
        config = simulator.apply_behavior_profile(self.config, "data_only_extortion")
        events = simulator.build_events(config, "test-data-only", seed=123)
        simulator.enrich_events(events, config, seed=123)
        pressure_events = [
            event for event in events
            if event.payload["phase"] == "exfiltration_pressure_signal"
        ]
        self.assertGreater(len(pressure_events), 0)
        for event in pressure_events:
            self.assertTrue(event.payload["exfiltration_claim_simulated"])
            self.assertFalse(event.payload["exfiltration_performed"])
            self.assertEqual(event.payload["bytes_transferred"], 0)

    def test_scenario_wrapper_rejects_profile_override(self):
        with self.assertRaises(ValueError):
            _profile_runner.run_profile("worm_fast", ["--profile", "stealth_dwell"])
        with self.assertRaises(ValueError):
            _profile_runner.run_profile("worm_fast", ["--profile=stealth_dwell"])

    def test_scenario_wrapper_injects_taxonomy_and_run_id(self):
        captured: dict[str, list[str]] = {}

        def fake_main(args):
            captured["args"] = args
            return 0

        with patch.object(_profile_runner, "main", fake_main):
            result = _profile_runner.run_profile("identity_lotl", ["--seed", "9"])
        self.assertEqual(result, 0)
        args = captured["args"]
        self.assertEqual(args[0:2], ["--profile", "identity_lotl"])
        self.assertIn("--run-id", args)
        self.assertIn("--label", args)
        self.assertIn("--scenario-family", args)
        self.assertIn("identity_lotl", args)

    def test_broker_env_overrides_capture_file(self):
        args = Namespace(
            host=None,
            port=None,
            username=None,
            password=None,
            client_id=None,
        )
        env = {
            **os.environ,
            "MQTT_BROKER": "10.10.10.20",
            "MQTT_PORT": "2883",
            "MQTT_USERNAME": "demo_user",
            "MQTT_PASSWORD": "demo_password",
            "MQTT_CLIENT_ID": "demo_client",
        }
        with patch.dict(os.environ, env, clear=True):
            broker = simulator.load_broker_config(args)
        self.assertEqual(broker.host, "10.10.10.20")
        self.assertEqual(broker.port, 2883)
        self.assertEqual(broker.username, "demo_user")
        self.assertEqual(broker.password, "demo_password")
        self.assertEqual(broker.client_id, "demo_client")


if __name__ == "__main__":
    unittest.main()
