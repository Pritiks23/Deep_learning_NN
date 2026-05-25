"""Educational PyTorch project for ML fundamentals."""

from .config import load_config
from .data import make_classification_data, make_regression_data, make_iris_data
from .models import MLP
from .train import train_classification_model
