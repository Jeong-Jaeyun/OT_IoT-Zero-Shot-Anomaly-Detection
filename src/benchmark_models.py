from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd

from pipeline import (
    descriptor_matrix_for_model,
    instantiate_model,
    load_config,
    load_or_generate_descriptor_dataset,
    make_output_paths,
    score_dataset,
)
from utils.io import ensure_dir, save_dataframe, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


DEFAULT_MODELS = [
    'spectral_mahalanobis',
    'qiskit_qbm',
    'diag_gaussian',
    'shrinkage_mahalanobis',
    'rbm_free_energy',
    'isolation_forest',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark multiple energy models on the same descriptor dataset.')
    parser.add_argument('--config', dest='configs', action='append', required=True)
    parser.add_argument('--model', dest='models', action='append', help='Model type to benchmark. Pass multiple times.')
    parser.add_argument('--force-descriptors', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.configs)
    base_paths = make_output_paths(config)
    logger = setup_logger(
        'spectral_qbm_ot.benchmark_models',
        log_file=Path(base_paths['log_dir']) / 'benchmark_models.log',
        verbose=bool(config['output'].get('verbose_logging', True)),
    )
    set_seed(int(config['project']['seed']))
    dataset = load_or_generate_descriptor_dataset(config, logger, force=args.force_descriptors)

    model_types = args.models if args.models else DEFAULT_MODELS
    benchmark_root = ensure_dir(base_paths['output_root'] / 'benchmarks')
    rows: list[dict] = []
    benchmark_payload: dict[str, dict] = {}

    for model_type in model_types:
        run_config = deepcopy(config)
        run_config['model'] = deepcopy(config['model'])
        run_config['model']['type'] = model_type
        run_config['project'] = deepcopy(config['project'])
        run_config['project']['output_root'] = str(benchmark_root / model_type)
        try:
            model = instantiate_model(run_config)
        except ImportError as exc:
            logger.warning('skipping %s: %s', model_type, exc)
            benchmark_payload[model_type] = {'skipped': True, 'reason': str(exc)}
            continue

        train_mask = (dataset['splits'] == 'train') & (dataset['labels'] == 0)
        descriptors_for_model = descriptor_matrix_for_model(run_config, dataset)
        model.fit(descriptors_for_model[train_mask])
        _, metrics = score_dataset(run_config, dataset, model, logger)
        test = metrics['test']
        rows.append({
            'model_type': model_type,
            'precision': test['precision'],
            'recall': test['recall'],
            'f1': test['f1'],
            'auroc': test['auroc'],
            'auprc': test['auprc'],
            'fpr_at_tpr95': test['fpr_at_tpr95'],
            'detection_delay_windows': test['detection_delay_windows'],
        })
        benchmark_payload[model_type] = metrics

    report_dir = base_paths['report_dir']
    if rows:
        save_dataframe(report_dir / 'model_benchmark.csv', pd.DataFrame(rows).sort_values(['auprc', 'f1'], ascending=False))
    save_json(report_dir / 'model_benchmark.json', benchmark_payload)
    logger.info('benchmark complete: %s models processed', len(benchmark_payload))


if __name__ == '__main__':
    main()
