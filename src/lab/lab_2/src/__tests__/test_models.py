import pytest
import torch
import torch.nn as nn

from lab_2.src.models import (
    build_pretrained_model,
    count_parameters,
    inspect_classifier_head,
    set_frozen_bn_eval,
    summarize_model_layers,
)


@pytest.mark.parametrize("arch", ["resnet18", "vgg11_bn", "densenet121"])
@pytest.mark.parametrize("mode", ["freeze", "partial_unfreeze"])
def test_all_models_forward_and_param_counts(arch, mode):
    model = build_pretrained_model(arch=arch, num_classes=10, mode=mode, dropout=0.2, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
    probs = torch.softmax(logits, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    total, trainable, frozen = count_parameters(model)
    assert total == trainable + frozen
    assert trainable > 0
    assert frozen > 0
    assert len(inspect_classifier_head(model, arch)) > 0
    layer_rows = summarize_model_layers(model)
    assert len(layer_rows) > 0
    assert sum(r["total_params"] for r in layer_rows) == total
    assert sum(r["trainable_params"] for r in layer_rows) == trainable


def test_freeze_vs_partial_unfreeze_trainable_counts():
    for arch in ("resnet18", "vgg11_bn", "densenet121"):
        m_freeze = build_pretrained_model(arch=arch, num_classes=10, mode="freeze", pretrained=False)
        m_ft = build_pretrained_model(arch=arch, num_classes=10, mode="partial_unfreeze", pretrained=False)
        _, tr_freeze, _ = count_parameters(m_freeze)
        _, tr_ft, _ = count_parameters(m_ft)
        assert tr_ft > tr_freeze


def test_set_frozen_bn_eval_switches_frozen_bn_only():
    model = build_pretrained_model(arch="resnet18", num_classes=10, mode="partial_unfreeze", pretrained=False)
    model.train()
    set_frozen_bn_eval(model)
    assert model.bn1.training is False
    assert model.layer4[0].bn1.training is True
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            params = list(mod.parameters())
            if all(not p.requires_grad for p in params):
                assert mod.training is False


def test_invalid_model_arguments_raise():
    with pytest.raises(ValueError):
        build_pretrained_model(arch="unknown_net", pretrained=False)
    with pytest.raises(ValueError):
        build_pretrained_model(arch="resnet18", mode="full_magic", pretrained=False)
    with pytest.raises(ValueError):
        build_pretrained_model(arch="resnet18", dropout=1.0, pretrained=False)
    with pytest.raises(TypeError):
        build_pretrained_model(arch="resnet18", num_classes=True, pretrained=False)
