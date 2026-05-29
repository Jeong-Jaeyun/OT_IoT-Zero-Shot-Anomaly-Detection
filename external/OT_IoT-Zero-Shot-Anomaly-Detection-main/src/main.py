from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import load_config, make_output_paths, run_full_pipeline
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full spectral-QBM OT pipeline.")
    parser.add_argument(
        "--config",
        dest="configs",
        action="append",
        required=True,
        help="Config path. Pass multiple times for layered overrides.",
    )
    parser.add_argument(
        "--force-descriptors",
        action="store_true",
        help="Regenerate descriptors even if saved artifacts already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    paths = make_output_paths(config)
    logger = setup_logger(
        "spectral_qbm_ot.main",
        log_file=Path(paths["log_dir"]) / "main.log",
        verbose=bool(config["output"].get("verbose_logging", True)),
    )
    set_seed(int(config["project"]["seed"]))
    results = run_full_pipeline(config, logger, force_descriptors=args.force_descriptors)
    logger.info("pipeline finished: %s test metrics", results["metrics"]["test"])


if __name__ == "__main__":
    main()
