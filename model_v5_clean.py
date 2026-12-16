"""Illustrative non-branch architecture with caller-supplied settings.

All architecture settings must be provided explicitly. Attention aggregation
remains an illustrative interface, so this module is not a complete model.
"""
import torch
from torch import nn
from torch_geometric.nn import GCNConv


def activation(spec):
    """Construct a caller-selected activation from name and keyword arguments."""
    return getattr(nn, spec['name'])(**spec['kwargs'])


class MLP(nn.Module):
    def __init__(self, sizes, *, use_norm, norm_kwargs, hidden_activation,
                 output_activation, dropout, bias):
        super().__init__()
        if len(sizes) < 2:
            raise ValueError('Provide input and output sizes.')
        layers = []
        for index, (source, target) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(source, target, bias=bias))
            if index < len(sizes) - 2:
                if use_norm:
                    layers.append(nn.LayerNorm(target, **norm_kwargs))
                layers.append(activation(hidden_activation))
                layers.append(nn.Dropout(dropout))
            else:
                layers.append(activation(output_activation))
        self.network = nn.Sequential(*layers)

    def forward(self, values):
        return self.network(values)


def make_mlp(input_dim, output_dim, spec):
    return MLP([input_dim, *spec['hidden_dims'], output_dim],
               use_norm=spec['use_norm'], norm_kwargs=spec['norm_kwargs'],
               hidden_activation=spec['hidden_activation'],
               output_activation=spec['output_activation'],
               dropout=spec['dropout'], bias=spec['bias'])


class GateFusion(nn.Module):
    """Combine gene and intervention representations through a learned gate."""
    def __init__(self, hidden_dim, config):
        super().__init__()
        self.gate_network = make_mlp(hidden_dim + hidden_dim, hidden_dim,
                                     config['network'])
        self.pert_proj = nn.Linear(hidden_dim, hidden_dim,
                                   bias=config['projection_bias'])

    def forward(self, gene_emb, pert_emb):
        pert_expanded = pert_emb.expand_as(gene_emb)
        gate = self.gate_network(torch.cat((gene_emb, pert_expanded), dim=-1))
        return gate * gene_emb + (1 - gate) * self.pert_proj(pert_expanded)


class AttentionAggregator(nn.Module):
    """Illustrative attention architecture; aggregation logic is not implemented."""
    def __init__(self, gene_emb_dim, output_dim, config):
        super().__init__()
        self.num_heads = config['num_heads']
        self.attn_layer = make_mlp(gene_emb_dim, self.num_heads, config['scores'])
        self.post_proj = make_mlp(self.num_heads * gene_emb_dim, output_dim,
                                  config['projection'])

    def forward(self, gene_embeddings, return_attention=False):
        raise NotImplementedError('Illustrative placeholder: attention aggregation is not implemented.')


class Nexus_update5(nn.Module):
    """Illustrative per-cell graph encoder and direct expression decoder."""
    def __init__(self, args):
        super().__init__()
        self.num_genes = args['num_genes']
        self.num_perts = args['num_perts']
        self.hidden_size = args['hidden_size']
        self.model_hidden_dim = args['cell_embedding_dim']
        self.control_index = args['control_index']
        hidden = self.hidden_size

        self.gene_emb = nn.Embedding(self.num_genes, hidden,
                                     **args['gene_embedding_options'])
        self.pert_emb = nn.Embedding(self.num_perts, hidden,
                                     **args['pert_embedding_options'])
        self.ln_emb = nn.LayerNorm(hidden, **args['gene_norm_options'])
        self.emb_trans = activation(args['gene_activation'])
        self.pert_fuse = make_mlp(hidden, hidden, args['perturbation_mlp'])
        self.gate_fusion = GateFusion(hidden, args['fusion'])

        self.register_buffer('G_coexpress', args['G_coexpress'])
        self.register_buffer('G_coexpress_weight', args['G_coexpress_weight'])
        self.register_buffer('G_sim', args['G_go'])
        self.register_buffer('G_sim_weight', args['G_go_weight'])
        self.layers_emb_pos = nn.ModuleList([
            GCNConv(hidden, hidden, **args['gene_gcn_options'])
            for _ in range(args['num_gene_gnn_layers'])
        ])
        self.sim_layers = nn.ModuleList([
            GCNConv(hidden, hidden, **args['go_gcn_options'])
            for _ in range(args['num_go_gnn_layers'])
        ])
        self.gene_graph_activation = activation(args['gene_graph_activation'])
        self.go_graph_activation = activation(args['go_graph_activation'])
        self.cell_encoder = AttentionAggregator(hidden, self.model_hidden_dim,
                                                args['attention'])
        self.project_out = make_mlp(self.model_hidden_dim, self.num_genes,
                                     args['decoder'])
        self.output_activation = activation(args['output_activation'])

    def _perturbation_features(self, target_lists):
        device = self.pert_emb.weight.device
        features = self.pert_emb(torch.arange(self.num_perts, device=device))
        for index, layer in enumerate(self.sim_layers):
            features = layer(features, self.G_sim, edge_weight=self.G_sim_weight)
            if index < len(self.sim_layers) - 1:
                features = self.go_graph_activation(features)
        selected = []
        for targets in target_lists:
            indices = [int(target) for target in targets
                       if int(target) != self.control_index]
            if any(target < 0 or target >= self.num_perts for target in indices):
                raise ValueError('Perturbation index is outside the vocabulary.')
            selected.append(features[indices].sum(dim=0) if indices
                            else features.new_zeros(self.hidden_size))
        return self.pert_fuse(torch.stack(selected))

    def forward(self, data, return_attention=False):
        basal = data.x.reshape(-1, self.num_genes)
        if len(data.pert_idx) != basal.shape[0]:
            raise ValueError('Provide one perturbation annotation per cell.')
        genes = torch.arange(self.num_genes, device=basal.device)
        gene_features = self.emb_trans(self.ln_emb(self.gene_emb(genes)))
        perturbations = self._perturbation_features(data.pert_idx)

        cell_features = []
        for expression, perturbation in zip(basal, perturbations):
            fused = self.gate_fusion(gene_features, perturbation.unsqueeze(0))
            for layer in self.layers_emb_pos:
                fused = layer(fused, self.G_coexpress,
                              edge_weight=self.G_coexpress_weight.reshape(-1))
                fused = self.gene_graph_activation(fused)
            cell_features.append(expression.unsqueeze(-1) * fused)
        encoded = self.cell_encoder(torch.stack(cell_features),
                                    return_attention=return_attention)
        if return_attention:
            cell_embedding, attention_weights, attention_scores = encoded
        else:
            cell_embedding = encoded
        decoded = self.project_out(cell_embedding)
        prediction = self.output_activation(decoded)
        if return_attention:
            return prediction, attention_weights, attention_scores
        return prediction
