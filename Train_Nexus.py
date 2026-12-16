"""Illustrative coursework training entry point; supply configuration explicitly."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from cellnexusdata import NexData
from cellnexusmodel.knexus import CellNexus

DATASETS = ('norman', 'adamson', 'replogle_k562_essential', 'replogle_k562_essential_wpg')


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_regulatory_graph(nexus_model, abs_mode=True):
    """Load an existing regulatory graph for this illustrative example."""
    import hashlib
    import io
    import json
    import pandas as pd
    cache = Path(nexus_model.data_path) / 'regulatory_graphs' / nexus_model.dataset_name
    for filename in ('regulatory_graph.csv', 'gene_order.json', 'metadata.json'):
        if not (cache / filename).is_file():
            raise FileNotFoundError(f'Provide the saved regulatory graph file: {cache / filename}')
    genes = nexus_model.adata.var['gene_name'].astype(str).tolist()
    metadata = json.loads((cache / 'metadata.json').read_text())
    if 'build_abs_mode' in metadata and metadata['build_abs_mode'] != abs_mode:
        raise ValueError(f'Regulatory cache abs_mode differs from requested settings: {cache}')
    raw = (cache / 'regulatory_graph.csv').read_bytes()
    if json.loads((cache / 'gene_order.json').read_text()) != genes or metadata['dataset'] != nexus_model.dataset_name or metadata['num_genes'] != len(genes) or (metadata['gene_order_sha256'] != hashlib.sha256(json.dumps(genes).encode()).hexdigest()) or (metadata['graph_sha256'] != hashlib.sha256(raw).hexdigest()):
        raise ValueError(f'Regulatory cache does not match dataset or checksum: {cache}')
    edges = pd.read_csv(io.BytesIO(raw), keep_default_na=False, dtype={'source': str, 'target': str}, float_precision='round_trip')
    node_map = {gene: i for i, gene in enumerate(genes)}
    weights = edges['importance'].to_numpy(dtype=np.float32)
    if list(edges.columns) != ['source', 'target', 'importance'] or edges.empty or len(edges) != metadata['num_edges'] or edges.duplicated(['source', 'target']).any() or (not set(edges.source).union(edges.target).issubset(node_map)) or (not np.isfinite(weights).all()) or (abs_mode and (weights < 0).any()):
        raise ValueError(f'Invalid or incompatible regulatory graph: {cache}')
    edge_idx = torch.tensor([edges.source.map(node_map).tolist(), edges.target.map(node_map).tolist()], dtype=torch.long, device=nexus_model.device)
    edge_wt = torch.tensor(weights, dtype=torch.float32, device=nexus_model.device)
    print(f"Loading regulatory graph: {cache / 'regulatory_graph.csv'}; preserving {len(edges)} saved weights")
    return (edge_idx, edge_wt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path,
                        help='User-supplied JSON: seed, device, split, dataloader, model, training, abs_mode')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    set_global_seed(config['seed'])
    data = NexData(str(args.data_root))
    data.load(data_name=args.dataset)
    data.prepare_split(**config['split'])
    data.get_dataloader(**config['dataloader'])
    model = CellNexus(data, device=config['device'])
    edges, weights = load_regulatory_graph(model, abs_mode=config['abs_mode'])
    model_config = dict(config['model'])
    model_config.update(G_coexpress=edges, G_coexpress_weight=weights)
    model.model_initialize(**model_config)
    model.train(**config['training'])
    model.save_model(str(args.output_dir))


if __name__ == '__main__':
    main()
