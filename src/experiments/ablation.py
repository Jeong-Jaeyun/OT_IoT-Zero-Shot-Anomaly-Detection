from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import make_output_paths, run_full_pipeline
from utils.io import save_json
from utils.logger import setup_logger
from utils.seed import set_seed

from experiments.config_utils import load_config_files


CORE_GROUPS = ["spatial_core", "temporal_core", "cross"]
FULL_GROUPS = [
    "spatial_core",
    "spatial_lambda",
    "spatial_energy",
    "temporal_core",
    "temporal_frequency",
    "cross",
]


def descriptor_ablation_experiments() -> list[dict]:
    return [
        {"name": "A0_core", "fusion": {"descriptor_mode": "compact", "descriptor_groups": CORE_GROUPS}},
        {"name": "A1_core_lambda", "fusion": {"descriptor_groups": CORE_GROUPS + ["spatial_lambda"]}},
        {"name": "A2_core_energy", "fusion": {"descriptor_groups": CORE_GROUPS + ["spatial_energy"]}},
        {"name": "A3_core_frequency", "fusion": {"descriptor_groups": CORE_GROUPS + ["temporal_frequency"]}},
        {
            "name": "A4_full",
            "fusion": {
                "descriptor_mode": "full",
                "descriptor_groups": FULL_GROUPS,
            },
        },
    ]


def temporal_fft_ablation_experiments() -> list[dict]:
    return [
        {
            "name": "T0_full_fft_none",
            "fusion": {"descriptor_mode": "full", "descriptor_groups": FULL_GROUPS},
            "temporal": {"fft_window": "none"},
        },
        {
            "name": "T1_full_fft_hann",
            "fusion": {"descriptor_mode": "full", "descriptor_groups": FULL_GROUPS},
            "temporal": {"fft_window": "hann"},
        },
    ]


def ablation_experiments() -> list[dict]:
    return descriptor_ablation_experiments() + temporal_fft_ablation_experiments()


def _set_ablation_roots(config: dict[str, Any], base_config: dict[str, Any], experiment_name: str) -> None:
    output_root = Path(str(base_config["project"].get("output_root", "outputs")))
    artifact_root = Path(str(base_config["project"].get("artifact_root", "artifacts")))
    data_output_dir = Path(str(base_config["data"].get("output_dir", "data/processed")))
    config.setdefault("project", {})["output_root"] = str(output_root / "ablation" / experiment_name)
    config.setdefault("project", {})["artifact_root"] = str(artifact_root / "ablation" / experiment_name)
    config.setdefault("data", {})["output_dir"] = str(data_output_dir / "ablation" / experiment_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simple ablations over spectral settings.")
    parser.add_argument("--config", dest="configs", action="append", required=True)
    parser.add_argument("--force-descriptors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = load_config_files(args.configs)
    paths = make_output_paths(base_config)
    logger = setup_logger(
        "spectral_qbm_ot.ablation",
        log_file=Path(paths["log_dir"]) / "ablation.log",
        verbose=bool(base_config["output"].get("verbose_logging", True)),
    )
    set_seed(int(base_config["project"]["seed"]))

    experiments = ablation_experiments()

    results: dict[str, dict] = {}
    for experiment in experiments:
        config = deepcopy(base_config)
        _set_ablation_roots(config, base_config, experiment["name"])
        for section in ("spectral", "temporal", "fusion", "model", "score"):
            if section in experiment:
                config.setdefault(section, {}).update(experiment[section])
        logger.info(
            "running ablation: %s | output_root=%s | artifact_root=%s",
            experiment["name"],
            config["project"]["output_root"],
            config["project"]["artifact_root"],
        )
        run_result = run_full_pipeline(config, logger, force_descriptors=args.force_descriptors)
        metrics = dict(run_result["metrics"])
        metrics["output_root"] = config["project"]["output_root"]
        metrics["artifact_root"] = config["project"]["artifact_root"]
        metrics["data_output_dir"] = config["data"]["output_dir"]
        results[experiment["name"]] = metrics

    save_json(Path(paths["report_dir"]) / "ablation_metrics.json", results)


if __name__ == "__main__":
    main()
