"""Illustrative testing entry point for an explicitly selected checkpoint."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATASETS = ('norman', 'adamson', 'replogle_k562_essential', 'replogle_k562_essential_wpg')


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path,
                        help='User-supplied JSON: device, split, dataloader, evaluation')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    for path in (checkpoint / 'config.pkl', checkpoint / 'model.pt',
                 args.data_root / args.dataset / 'perturb_processed.h5ad'):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    info = dict(dataset=args.dataset, checkpoint=str(checkpoint),
                data_root=str(args.data_root), output_dir=str(output), config=config)
    print(json.dumps(info, indent=2))
    if args.dry_run:
        return
    sys.path.insert(0, str(ROOT / 'cellnexus'))
    from cellnexusdata import NexData
    from cellnexusmodel.knexus import CellNexus
    data = NexData(str(args.data_root))
    data.load(data_name=args.dataset)
    data.prepare_split(**config['split'])
    data.get_dataloader(**config['dataloader'])
    model = CellNexus(data, device=config['device'])
    model.load_pretrained(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'evaluation_config.json').write_text(json.dumps(info, indent=2))
    result = model.test(save_h5ad_dir=str(output), **config['evaluation'])
    metrics = {k: v for k, v in result.items() if k not in {'test_res', 'export_info'}}
    metrics['export_info'] = {k: v for k, v in (result['export_info'] or {}).items()
                              if k.endswith('_path')}
    (output / 'test_metrics.json').write_text(json.dumps(json_safe(metrics), indent=2))
    print(f'Saved test outputs to: {output}')


if __name__ == '__main__':
    main()
