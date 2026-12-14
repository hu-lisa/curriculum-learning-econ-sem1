"""SmallMLP: a channel-independent MLP forecaster in BasicTS's model format (design G1).

Follows the installed ``basicts.models.DLinear`` conventions: the model is built as
``SmallMLP(SmallMLPConfig(...))`` and ``forward(inputs)`` maps ``[batch, input_len, num_features]``
to ``[batch, output_len, num_features]``.

Every series goes through the SAME weights (channel independence), which the ``pooled`` role
needs: the extra series are extra training examples for one shared model. For each series, its
``input_len`` values pass through ``num_layers`` hidden layers of ``hidden_size`` units with the
activation (and dropout), then a linear layer to ``output_len``. With the defaults and
input_len 12, output_len 1 this is 12 → 32 (ReLU) → 1, i.e. 449 parameters for any number of
series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from basicts.configs import BasicTSModelConfig
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


@dataclass
class SmallMLPConfig(BasicTSModelConfig):
    """Config for :class:`SmallMLP`. ``input_len``, ``output_len`` and ``num_features`` are set
    by fredpipe; the rest are ``model.params``."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=1, metadata={"help": "Number of series (channels)."})
    hidden_size: int = field(default=32, metadata={"help": "Units per hidden layer."})
    num_layers: int = field(default=1, metadata={"help": "Number of hidden layers (>= 1)."})
    activation: str = field(default="relu", metadata={"help": "relu | gelu | tanh."})
    dropout: float = field(default=0.0, metadata={"help": "Dropout after each hidden layer."})


class SmallMLP(nn.Module):
    """Channel-independent MLP: one set of weights applied to every series separately."""

    def __init__(self, config: SmallMLPConfig):
        super().__init__()
        if config.input_len is None or config.output_len is None:
            raise ValueError("SmallMLP needs input_len and output_len")
        if int(config.num_layers) < 1:
            raise ValueError("SmallMLP.num_layers must be >= 1")
        if config.activation not in ACTIVATIONS:
            raise ValueError(f"SmallMLP.activation must be one of {sorted(ACTIVATIONS)}")
        if not 0.0 <= float(config.dropout) < 1.0:
            raise ValueError("SmallMLP.dropout must be in [0, 1)")
        self.num_features = config.num_features
        layers: list[nn.Module] = []
        width = int(config.input_len)
        for _ in range(int(config.num_layers)):
            layers.append(nn.Linear(width, int(config.hidden_size)))
            layers.append(ACTIVATIONS[config.activation]())
            if float(config.dropout) > 0:
                layers.append(nn.Dropout(float(config.dropout)))
            width = int(config.hidden_size)
        layers.append(nn.Linear(width, int(config.output_len)))
        self.mlp = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor = None) -> torch.Tensor:
        """Feed forward of SmallMLP.

        Args:
            inputs (torch.Tensor): inputs data with shape [batch_size, input_len, num_features]

        Returns:
            torch.Tensor: prediction with shape [batch_size, output_len, num_features]
        """
        x = inputs.transpose(1, 2)  # [batch, num_features, input_len]: each series on its own
        return self.mlp(x).transpose(1, 2)  # [batch, output_len, num_features]
