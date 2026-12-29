import torch
from torch import nn


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def build_activation(name):
    if not isinstance(name, str):
        raise TypeError("activation must be a string")
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported activation: {name}")


class FashionMLP(nn.Module):
    def __init__(
        self,
        input_dim=784,
        hidden_dims=(256, 128),
        num_classes=10,
        activation="relu",
        dropout=0.0,
    ):
        super().__init__()
        _validate_positive_int(input_dim, "input_dim")
        _validate_positive_int(num_classes, "num_classes")
        if not isinstance(hidden_dims, (tuple, list)) or len(hidden_dims) == 0:
            raise ValueError("hidden_dims must be a non-empty sequence")
        for dim in hidden_dims:
            _validate_positive_int(dim, "hidden_dim")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a float")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_classes = num_classes
        self.activation_name = activation.strip().lower()
        self.dropout_rate = float(dropout)

        layers = [nn.Flatten()]
        prev_dim = input_dim
        for dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(build_activation(self.activation_name))
            if self.dropout_rate > 0.0:
                layers.append(nn.Dropout(p=self.dropout_rate))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.ndim not in (2, 4):
            raise ValueError(f"Expected 2D or 4D tensor, got {x.ndim}D")
        return self.net(x)


def init_weights(model, activation="relu"):
    key = activation.strip().lower()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if key == "relu":
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def model_layer_summary(model):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            params = sum(p.numel() for p in module.parameters())
            rows.append(
                {
                    "layer_name": name,
                    "layer_type": "Linear",
                    "in_features": int(module.in_features),
                    "out_features": int(module.out_features),
                    "params": int(params),
                }
            )
    return rows
