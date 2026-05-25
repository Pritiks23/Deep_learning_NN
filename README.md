# Deep Learning Fundamentals from Scratch (PyTorch)

Portfolio-quality educational ML project showing **how neural network learning works** mathematically and computationally, with modular engineering structure and visual experiments.

## What this project demonstrates

1. Analytical gradients vs numerical gradients (finite differences)
2. Forward pass + backpropagation flow
3. MSE vs MAE loss behavior and outlier sensitivity
4. Sigmoid / ReLU / Softmax activation analysis
5. Batch GD vs SGD vs Mini-batch SGD
6. SGD vs Momentum vs Adam optimizer trajectories
7. Exploding gradients and gradient clipping
8. Batch Normalization effects on convergence and gradient stability
9. Overfitting with regularization (none, L1, L2, dropout)
10. Bias-variance tradeoff (underfit, balanced, overfit models)
11. Explainability-first visual outputs (curves, trajectories, histograms)

## Project structure

```text
configs/
  default.yaml
src/ml_fundamentals/
  activations.py
  config.py
  data.py
  gradients.py
  losses.py
  models.py
  optimizers.py
  train.py
  visualization.py
experiments/
  gradient_check.py
  forward_backprop_demo.py
  loss_comparison.py
  activation_comparison.py
  gradient_descent_modes.py
  optimizer_comparison.py
  explainability_visuals.py
  gradient_clipping.py
  batch_norm_comparison.py
  regularization_overfitting.py
  bias_variance_tradeoff.py
  run_all.py
docs/
  math_derivations.md
notebooks/
  01_experiment_walkthrough.ipynb
tests/
  test_gradients.py
  test_losses.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run experiments

Fast pass:

```bash
PYTHONPATH=src:. python experiments/run_all.py --quick
```

Full pass:

```bash
PYTHONPATH=src:. python experiments/run_all.py
```

Outputs are saved in `outputs/` as PNG charts and summaries.

## Interview talking points

- "I verified backprop correctness by comparing analytical gradients to finite-difference numerical gradients."
- "I showed why sigmoid can suffer vanishing gradients and why ReLU helps sparse, stable learning."
- "I compared optimizer trajectories to explain Momentum smoothing and Adam’s adaptive step sizes."
- "I intentionally induced overfitting and then mitigated it with L1/L2/dropout, validating via train-vs-val curves and weight distributions."
- "I analyzed bias-variance with model capacity scaling and reported generalization gaps."

## Datasets used

- Synthetic classification/regression datasets (controlled educational behavior)
- Iris dataset for multiclass bias-variance demo

You can extend to MNIST/Fashion-MNIST with the same training and plotting modules.
