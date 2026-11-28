"""
Long Short-Term Memory (LSTM) Forecasting Model for Weather Temperature Prediction.
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Long Short-Term Memory (LSTM) forecasting architecture.

    Features input, forget, and output gating mechanisms with separate cell state
    to effectively capture long-range temporal dependencies and diurnal cycles.

    Parameters:
    -----------
    input_size : int
        Number of input weather features per time step (default: 14).
    hidden_size : int
        Number of features in the LSTM hidden state (default: 64).
    num_layers : int
        Number of stacked LSTM layers (default: 2).
    output_size : int
        Number of output targets (default: 1, predicting temperature).
    dropout : float
        Dropout probability applied between recurrent layers and before FC layer (default: 0.2).
    batch_first : bool
        If True, input and output tensors are provided as (batch, seq, feature) (default: True).
    """

    def __init__(
        self,
        input_size: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
        batch_first: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout_rate = dropout
        self.batch_first = batch_first

        # PyTorch LSTM requires dropout=0 if num_layers == 1
        recurrent_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=recurrent_dropout,
        )

        self.fc_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters:
        -----------
        x : torch.Tensor
            Input tensor of shape (batch_size, sequence_length, num_features).

        Returns:
        --------
        torch.Tensor
            Predicted temperature tensor of shape (batch_size, output_size).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor (batch, seq, features), got shape {tuple(x.shape)}")
        if x.size(-1) != self.input_size:
            raise ValueError(
                f"Feature dimension mismatch: Model expected input_size={self.input_size}, but received feature dimension {x.size(-1)}"
            )

        # out shape: (batch_size, seq_len, hidden_size)
        # (h_n, c_n) contain final hidden state and cell state
        out, (h_n, c_n) = self.lstm(x)

        # Extract final step hidden representation
        last_step = out[:, -1, :]

        # Regularization & projection to scalar temperature
        last_step = self.fc_dropout(last_step)
        prediction = self.fc(last_step)

        return prediction
