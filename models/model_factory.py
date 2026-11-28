"""
Model Factory module for Weather Forecasting deep learning architectures.
"""

from typing import Dict, Any, Type
import torch.nn as nn

from models.rnn_model import SimpleRNNModel
from models.lstm_model import LSTMModel
from models.gru_model import GRUModel


MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "rnn": SimpleRNNModel,
    "simplernn": SimpleRNNModel,
    "simple_rnn": SimpleRNNModel,
    "lstm": LSTMModel,
    "gru": GRUModel,
}


def create_model(model_name: str, **kwargs: Any) -> nn.Module:
    """
    Factory function to instantiate a deep learning forecasting model.

    Parameters:
    -----------
    model_name : str
        Name of the model architecture: 'rnn', 'lstm', or 'gru' (case-insensitive).
    **kwargs : Any
        Hyperparameters passed to the model constructor:
        - input_size (int): Number of input features (default: 14)
        - hidden_size (int): Number of hidden units (default: 64)
        - num_layers (int): Number of recurrent layers (default: 2)
        - output_size (int): Number of target outputs (default: 1)
        - dropout (float): Dropout probability (default: 0.2)
        - batch_first (bool): Tensor format (default: True)

    Returns:
    --------
    nn.Module
        Instantiated PyTorch neural network model.

    Raises:
    -------
    ValueError:
        If model_name is not supported.
    """
    normalized_name = model_name.strip().lower().replace("-", "_")

    if normalized_name not in MODEL_REGISTRY:
        supported = ["'rnn'", "'lstm'", "'gru'"]
        raise ValueError(
            f"Unsupported model name: '{model_name}'. Supported architectures are: {', '.join(supported)}"
        )

    model_class = MODEL_REGISTRY[normalized_name]
    
    # Filter kwargs to only those accepted by the target model's __init__
    import inspect
    sig = inspect.signature(model_class.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    
    return model_class(**filtered_kwargs)
