from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import load_config, make_output_paths, run_full_pipeline
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment runner for spectral-QBM OT.")
    parser.add_argument("--config", dest="configs", action="append", required=True)
    parser.add_argument("--force-descriptors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    paths = make_output_paths(config)
    logger = setup_logger(
        "spectral_qbm_ot.runner",
        log_file=Path(paths["log_dir"]) / "runner.log",
        verbose=bool(config["output"].get("verbose_logging", True)),
    )
    set_seed(int(config["project"]["seed"]))
    run_full_pipeline(config, logger, force_descriptors=args.force_descriptors)


if __name__ == "__main__":
    main()
