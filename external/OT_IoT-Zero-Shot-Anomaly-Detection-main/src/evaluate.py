from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import evaluate_saved_outputs, load_config, make_output_paths
from utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recompute metrics and figures from saved outputs.")
    parser.add_argument("--config", dest="configs", action="append", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    paths = make_output_paths(config)
    logger = setup_logger(
        "spectral_qbm_ot.evaluate",
        log_file=Path(paths["log_dir"]) / "evaluate.log",
        verbose=bool(config["output"].get("verbose_logging", True)),
    )
    metrics = evaluate_saved_outputs(config, logger)
    logger.info("evaluation complete: %s", metrics["test"])


if __name__ == "__main__":
    main()
