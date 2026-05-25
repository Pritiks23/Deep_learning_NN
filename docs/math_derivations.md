# Mathematical Derivations

## 1) Forward pass and backpropagation

For one hidden-layer network:
\[
z_1 = XW_1 + b_1,\quad a_1 = \phi(z_1),\quad z_2 = a_1W_2 + b_2,\quad \hat{y}=z_2
\]

MSE loss:
\[
\mathcal{L}=\frac{1}{N}\sum_i(\hat{y}_i-y_i)^2
\]

Chain rule for first layer weights:
\[
\frac{\partial \mathcal{L}}{\partial W_1}=X^T\left(\frac{\partial \mathcal{L}}{\partial z_2}W_2^T \odot \phi'(z_1)\right)
\]

## 2) Numerical gradient (finite differences)

For parameter \(\theta_j\):
\[
\frac{\partial \mathcal{L}}{\partial \theta_j}\approx\frac{\mathcal{L}(\theta_j+\epsilon)-\mathcal{L}(\theta_j-\epsilon)}{2\epsilon}
\]

Analytical gradients are exact (up to floating-point error) and much faster than finite differences.

## 3) MSE vs MAE

\[
\text{MSE}=\frac{1}{N}\sum_i(\hat{y}_i-y_i)^2,\quad
\text{MAE}=\frac{1}{N}\sum_i|\hat{y}_i-y_i|
\]

MSE penalizes outliers quadratically; MAE penalizes linearly.

## 4) BatchNorm

\[
\hat{x}=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\quad y=\gamma\hat{x}+\beta
\]

BatchNorm stabilizes intermediate activations and often improves optimization speed.
