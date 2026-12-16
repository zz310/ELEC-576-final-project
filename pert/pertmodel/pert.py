"""Illustrative coursework wrapper with checkpoint and evaluation utilities.

Model initialization, inference, and training require illustrative interfaces
elsewhere in this package to be implemented before execution.
"""
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import anndata as ad
from .inference import evaluate, compute_metrics, summarize_test_metrics


def response_weighted_loss(predicted, observed, control, loss_fn, *,
                           weight_strength=1.0):
    """Illustrative response-weighted population loss.

    weight_strength=1.0 is an illustrative example setting.
    Supply the distributional loss callable explicitly. Observed and control
    inputs must be training responses for the same condition; populations
    need not contain equal numbers of cells.
    """
    if any(values.ndim != 2 for values in (predicted, observed, control)):
        raise ValueError('Expected cell-by-gene expression matrices.')
    if len({values.shape[1] for values in (predicted, observed, control)}) != 1:
        raise ValueError('Gene dimensions must match.')
    if any(values.shape[0] == 0 for values in (predicted, observed, control)):
        raise ValueError('Expression populations must be nonempty.')
    if weight_strength < 0:
        raise ValueError('Weight strength must be nonnegative.')
    with torch.no_grad():
        response = (observed.mean(dim=0) - control.mean(dim=0)).abs()
        epsilon = torch.finfo(response.dtype).eps
        relative_response = response / (response.max() + epsilon)
        weights = 1 + weight_strength * relative_response.square()
    return loss_fn(predicted * weights, observed * weights).nanmean()


class PertTrainer:
    def __init__(self, pert_data, device=None):
        self.device = device
        self.adata = pert_data.adata
        self.data_path = pert_data.data_path
        self.dataset_name = pert_data.dataset_name
        self.dataloader = getattr(pert_data, 'dataloader', None)
        self.num_genes = self.adata.n_vars
        self.ctrl_adata = self.adata[self.adata.obs['condition'] == 'ctrl']
        self.config = None
        self.model = None
        self.best_model = None

    def model_initialize(self, **config):
        """Illustrative model-initialization interface."""
        raise NotImplementedError("Illustrative placeholder: model initialization is not implemented.")

    def train(self, **kwargs):
        """Illustrative training interface."""
        raise NotImplementedError("Illustrative placeholder: training is not implemented.")

    def load_pretrained(self, path):
        """Load configuration and weights from a trusted checkpoint directory."""
        path = Path(path)
        with (path / 'config.pkl').open('rb') as handle:
            config = pickle.load(handle)
        for key in ('device', 'num_genes', 'num_perts'):
            config.pop(key, None)
        self.model_initialize(**config)
        self.config = config
        state = torch.load(path / 'model.pt', map_location='cpu', weights_only=True)
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device)
        self.best_model = self.model

    def save_model(self, path):
        """
            Save the model

            Parameters
            ----------
            path: str
                path to save the model

            Returns
            -------
            None

            """
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        if self.config is None:
            raise ValueError('No model is initialized...')
        with open(os.path.join(path, 'config.pkl'), 'wb') as f:
            pickle.dump(self.config, f)
        torch.save(self.best_model.state_dict(), os.path.join(path, 'model.pt'))

    def _build_anndatas_from_test_results(self, test_res, pert_col='condition', include_ctrl=True):
        """
            Convert test predictions into AnnData objects so downstream evaluation
            can follow the same saved-file workflow used by scGPT.
            """
        pred = np.asarray(test_res['pred'])
        truth = np.asarray(test_res['truth'])
        pert_cat = np.asarray(test_res['pert_cat']).astype(str)
        if pred.shape != truth.shape:
            raise ValueError(f'Prediction and truth shapes must match, got {pred.shape} vs {truth.shape}')
        obs = pd.DataFrame({pert_col: pert_cat})
        if 'cell_type' in self.adata.obs.columns:
            cond_to_celltype = self.adata.obs[['condition', 'cell_type']].drop_duplicates().groupby('condition')['cell_type'].first().to_dict()
            obs['cell_type'] = obs[pert_col].map(cond_to_celltype).fillna('unknown')
        if 'condition_name' in self.adata.obs.columns:
            cond_to_name = self.adata.obs[['condition', 'condition_name']].drop_duplicates().groupby('condition')['condition_name'].first().to_dict()
            obs['condition_name'] = obs[pert_col].map(cond_to_name).fillna(obs[pert_col])
        if include_ctrl:
            ctrl_X = self.ctrl_adata.X.toarray() if hasattr(self.ctrl_adata.X, 'toarray') else np.asarray(self.ctrl_adata.X)
            pred = np.concatenate([pred, ctrl_X], axis=0)
            truth = np.concatenate([truth, ctrl_X], axis=0)
            ctrl_obs = pd.DataFrame({pert_col: ['ctrl'] * self.ctrl_adata.n_obs})
            if 'cell_type' in self.ctrl_adata.obs.columns:
                ctrl_obs['cell_type'] = self.ctrl_adata.obs['cell_type'].astype(str).values
            if 'condition_name' in self.ctrl_adata.obs.columns:
                ctrl_obs['condition_name'] = self.ctrl_adata.obs['condition_name'].astype(str).values
            obs = pd.concat([obs, ctrl_obs], ignore_index=True)
        obs['sample_id'] = [f'test_{i}' for i in range(len(obs))]
        obs.index = obs['sample_id']
        if 'gene_name' in self.adata.var.columns:
            gene_names = self.adata.var['gene_name'].astype(str).values
        else:
            gene_names = self.adata.var_names.astype(str).values
        var = pd.DataFrame({'gene_name': gene_names}, index=gene_names)
        adata_pred = ad.AnnData(X=pred, obs=obs.copy(), var=var.copy())
        adata_real = ad.AnnData(X=truth, obs=obs.copy(), var=var.copy())
        return (adata_pred, adata_real)

    def export_test_h5ad(self, output_dir, test_res=None, prefix=None, pert_col='condition', include_ctrl=True):
        """
            Save PertTrainer test predictions and targets as AnnData files.
            """
        if test_res is None:
            test_loader = self.dataloader['test_loader']
            test_res = evaluate(test_loader, self.best_model, self.config.get('uncertainty', False), self.device, self.num_genes)
        outdir = output_dir if prefix is None else os.path.join(output_dir, prefix)
        os.makedirs(outdir, exist_ok=True)
        adata_pred, adata_real = self._build_anndatas_from_test_results(test_res=test_res, pert_col=pert_col, include_ctrl=include_ctrl)
        pred_path = os.path.join(outdir, 'adata_pred.h5ad')
        real_path = os.path.join(outdir, 'adata_real.h5ad')
        adata_pred.write_h5ad(pred_path)
        adata_real.write_h5ad(real_path)
        print(f'Saved adata_pred to {pred_path}')
        print(f'Saved adata_real to {real_path}')
        return {'adata_pred': adata_pred, 'adata_real': adata_real, 'adata_pred_path': pred_path, 'adata_real_path': real_path}

    def evaluate_from_saved_h5ad(self, output_dir, test_res=None, prefix=None, pert_col='condition', control_pert='ctrl', profile='full', include_ctrl=True):
        """
            Export test predictions as AnnData and run cell-eval on the saved data.
            """
        from cell_eval import MetricsEvaluator
        export_info = self.export_test_h5ad(output_dir=output_dir, test_res=test_res, prefix=prefix, pert_col=pert_col, include_ctrl=include_ctrl)
        evaluator = MetricsEvaluator(adata_pred=export_info['adata_pred'], adata_real=export_info['adata_real'], control_pert=control_pert, pert_col=pert_col, outdir=os.path.dirname(export_info['adata_pred_path']), prefix=None)
        results_df, agg_df = evaluator.compute(profile=profile)
        export_info['results_df'] = results_df
        export_info['agg_df'] = agg_df
        return export_info

    def test(self, save_h5ad_dir=None, export_prefix=None, run_cell_eval=False, cell_eval_profile='full', cell_eval_control_pert='ctrl', cell_eval_pert_col='condition', include_ctrl=True):
        test_loader = self.dataloader['test_loader']
        print('Start Final Testing (best model)...')
        test_res = evaluate(test_loader, self.best_model, self.config.get('uncertainty', False), self.device, self.num_genes)
        test_metrics, test_pert_res = compute_metrics(test_res)
        print('Best model: Test Top 20 DE MSE: {:.4f}'.format(test_metrics['mse_de']))
        for m in ['mse', 'pearson']:
            print(f"[test] {m}={test_metrics[m]:.6f} | {m}_de={test_metrics[m + '_de']:.6f}")
        out = summarize_test_metrics(self.adata, test_res)
        metric_means = {}
        for m in ['pearson_delta', 'overall_mse', 'overall_mmd', 'pearson_delta_top20_de', 'mse_top20_de']:
            vals = [j[m] for _, j in out.items() if isinstance(j, dict) and m in j]
            metric_mean = float(np.mean(vals)) if len(vals) > 0 else float('nan')
            metric_means[m] = metric_mean
            print(f'[test] {m}_mean={metric_mean:.6f} (n={len(vals)})')
        export_info = None
        if save_h5ad_dir is not None:
            if run_cell_eval:
                export_info = self.evaluate_from_saved_h5ad(output_dir=save_h5ad_dir, test_res=test_res, prefix=export_prefix, pert_col=cell_eval_pert_col, control_pert=cell_eval_control_pert, profile=cell_eval_profile, include_ctrl=include_ctrl)
            else:
                export_info = self.export_test_h5ad(output_dir=save_h5ad_dir, test_res=test_res, prefix=export_prefix, pert_col=cell_eval_pert_col, include_ctrl=include_ctrl)
        print('Done!')
        return {'test_res': test_res, 'test_metrics': test_metrics, 'test_pert_res': test_pert_res, 'deep_metrics': out, 'pearson_delta_mean': metric_means['pearson_delta'], 'overall_mse_mean': metric_means['overall_mse'], 'overall_mmd_mean': metric_means['overall_mmd'], 'pearson_delta_top20_de_mean': metric_means['pearson_delta_top20_de'], 'mse_top20_de_mean': metric_means['mse_top20_de'], 'export_info': export_info}
