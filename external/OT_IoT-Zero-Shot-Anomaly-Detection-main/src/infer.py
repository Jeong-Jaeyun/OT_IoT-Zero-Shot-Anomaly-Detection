from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import (
    load_config,
    load_or_generate_descriptor_dataset,
    load_trained_model,
    make_output_paths,
    score_dataset,
)
from utils.logger import setup_logger
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score descriptor windows with a saved energy model.")
    parser.add_argument("--config", dest="configs", action="append", required=True)
    parser.add_argument("--force-descriptors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    paths = make_output_paths(config)
    logger = setup_logger(
        "spectral_qbm_ot.infer",
        log_file=Path(paths["log_dir"]) / "infer.log",
        verbose=bool(config["output"].get("verbose_logging", True)),
    )
    set_seed(int(config["project"]["seed"]))
    dataset = load_or_generate_descriptor_dataset(config, logger, force=args.force_descriptors)
    model = load_trained_model(config)
    _, metrics = score_dataset(config, dataset, model, logger)
    logger.info("inference complete: %s", metrics["test"])


if __name__ == "__main__":
    main()
