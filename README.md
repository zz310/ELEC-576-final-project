# Predicting-perturbation-response-under-genetic-perturbation-ELEC-576-final-projet-
Deep learning for predicting cellular responses to unseen genetic perturbations, with a focus on responsive gene expression through biological graph priors, attention-based aggregation, and response-weighted learning. ELEC 576 course project at Rice University.

# Pert

An illustrative framework for gene perturbation prediction, including data preparation, graph-based model components, evaluation, and visualization.

- pert/Train_Pert.py — Training entry point.
- pert/pertdata/ — Dataset loading, splitting, preprocessing, and supporting utilities.
- pert/pertmodel/pert_model.py — Gene embeddings, graph propagation, fusion, attention interface, and expression decoder.
- pert/pertmodel/pert.py — Model wrapper, response-weighted loss, checkpoint handling, and prediction export.
- pert/pertmodel/inference.py — Inference interfaces and evaluation helpers.
- Test_pert.py — Testing entry point for selected checkpoints.
- metric_calculator_pert.ipynb — Prediction performance evaluation.
- norman_shared_umap_pert_gear_scgpt.ipynb — UMAP visualization and model comparison.
