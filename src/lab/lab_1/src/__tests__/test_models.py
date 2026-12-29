import pytest
import torch

from lab_1.src import models


@pytest.mark.parametrize("act_name", ["relu", "tanh", "sigmoid"])
def test_build_activation_supported_names(act_name):
    act = models.build_activation(act_name)
    out = act(torch.tensor([-1.0, 0.0, 1.0]))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("act_name", ["relu", "tanh", "sigmoid"])
def test_fashion_mlp_forward_4d_and_2d(act_name):
    model = models.FashionMLP(
        input_dim=784,
        hidden_dims=(256, 128),
        num_classes=10,
        activation=act_name,
        dropout=0.1,
    )
    models.init_weights(model, act_name)
    model.eval()
    out_4d = model(torch.randn(4, 1, 28, 28))
    out_2d = model(torch.randn(4, 784))
    assert out_4d.shape == (4, 10)
    assert out_2d.shape == (4, 10)
    probs = torch.softmax(out_4d, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)


def test_fashion_mlp_rejects_wrong_tensor_rank():
    model = models.FashionMLP(hidden_dims=(32,))
    with pytest.raises(ValueError):
        model(torch.randn(4, 28, 28))


@pytest.mark.parametrize(
    "hidden_dims,expected_params",
    [
        ((256, 128), 235146),
        ((64,), 50890),
        ((512, 256, 128), 567434),
    ],
)
def test_parameter_counts_match_exact_formulas(hidden_dims, expected_params):
    model = models.FashionMLP(hidden_dims=hidden_dims)
    total, trainable = models.count_parameters(model)
    assert total == expected_params
    assert trainable == expected_params
    summary = models.model_layer_summary(model)
    assert len(summary) == len(hidden_dims) + 1
    assert sum(row["params"] for row in summary) == expected_params


def test_init_weights_zeros_all_biases():
    model = models.init_weights(models.FashionMLP(hidden_dims=(32, 16)), "relu")
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert torch.equal(module.bias, torch.zeros_like(module.bias))


@pytest.mark.parametrize(
    "kwargs,exc_type",
    [
        ({"hidden_dims": ()}, ValueError),
        ({"hidden_dims": (0,)}, ValueError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"activation": "gelu_unknown"}, ValueError),
        ({"input_dim": True}, TypeError),
        ({"num_classes": False}, TypeError),
        ({"dropout": True}, TypeError),
    ],
)
def test_invalid_model_parameters_raise(kwargs, exc_type):
    with pytest.raises(exc_type):
        models.FashionMLP(**kwargs)
