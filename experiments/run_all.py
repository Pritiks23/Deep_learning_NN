from __future__ import annotations

import argparse

from experiments.activation_comparison import run as run_activation
from experiments.batch_norm_comparison import run as run_batch_norm
from experiments.bias_variance_tradeoff import run as run_bias_variance
from experiments.explainability_visuals import run as run_explainability
from experiments.forward_backprop_demo import run as run_forward_backprop
from experiments.gradient_check import run as run_grad_check
from experiments.gradient_clipping import run as run_grad_clip
from experiments.gradient_descent_modes import run as run_gd_modes
from experiments.loss_comparison import run as run_loss
from experiments.optimizer_comparison import run as run_optimizers
from experiments.regularization_overfitting import run as run_regularization


def main(quick: bool = False):
    run_grad_check()
    run_forward_backprop()
    run_loss()
    run_activation()
    run_gd_modes()
    run_optimizers()
    run_explainability()
    if not quick:
        run_grad_clip()
        run_batch_norm()
        run_regularization()
        run_bias_variance()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Skip slower experiments")
    args = parser.parse_args()
    main(quick=args.quick)
