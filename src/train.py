from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import load_config, load_or_generate_descriptor_dataset, make_output_paths, train_energy_model
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the energy model on saved or generated descriptors.")
    parser.add_argument("--config", dest="configs", action="append", required=True)
    parser.add_argument("--force-descriptors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    paths = make_output_paths(config)
    logger = setup_logger(
        "spectral_qbm_ot.train",
        log_file=Path(paths["log_dir"]) / "train.log",
        verbose=bool(config["output"].get("verbose_logging", True)),
    )
    set_seed(int(config["project"]["seed"]))
    dataset = load_or_generate_descriptor_dataset(config, logger, force=args.force_descriptors)
    model = train_energy_model(config, dataset, logger)
    logger.info("training complete: %s", type(model).__name__)


if __name__ == "__main__":
    main()
