import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHS = ("resnet18", "vgg11_bn", "densenet121")
SUPPORTED_MODES = ("freeze", "partial_unfreeze")


def _validate_model_args(arch, num_classes, mode, dropout):
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch: {arch}")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError("num_classes must be an int")
    if num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise TypeError("dropout must be a float")
    if not (0.0 <= float(dropout) < 1.0):
        raise ValueError("dropout must be in [0, 1)")


def _freeze_all(model):
    for param in model.parameters():
        param.requires_grad = False


def _unfreeze_module(module):
    for param in module.parameters():
        param.requires_grad = True


def build_pretrained_model(arch, num_classes=10, mode="freeze", dropout=0.2, pretrained=True):
    _validate_model_args(arch, num_classes, mode, dropout)
    p = float(dropout)

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        _freeze_all(model)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=p), nn.Linear(in_features, num_classes))
        if mode == "partial_unfreeze":
            _unfreeze_module(model.layer4)
        _unfreeze_module(model.fc)
        return model

    if arch == "vgg11_bn":
        weights = models.VGG11_BN_Weights.DEFAULT if pretrained else None
        model = models.vgg11_bn(weights=weights)
        _freeze_all(model)
        for layer in model.classifier:
            if isinstance(layer, nn.Dropout):
                layer.p = p
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        if mode == "partial_unfreeze":
            for layer in list(model.features)[22:]:
                _unfreeze_module(layer)
            _unfreeze_module(model.classifier)
        else:
            _unfreeze_module(model.classifier[-1])
        return model

    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    _freeze_all(model)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(nn.Dropout(p=p), nn.Linear(in_features, num_classes))
    if mode == "partial_unfreeze":
        _unfreeze_module(model.features.denseblock4)
        _unfreeze_module(model.features.norm5)
    _unfreeze_module(model.classifier)
    return model


def set_frozen_bn_eval(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            params = list(module.parameters())
            if not params or all(not p.requires_grad for p in params):
                module.eval()


def count_parameters(model):
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def get_classifier_module(model, arch):
    if arch == "resnet18":
        return model.fc
    if arch == "vgg11_bn":
        return model.classifier[-1]
    if arch == "densenet121":
        return model.classifier
    raise ValueError(f"Unsupported arch: {arch}")


def inspect_classifier_head(model, arch):
    head = get_classifier_module(model, arch)
    return " ".join(str(head).split())


def summarize_model_layers(model):
    rows = []
    for name, module in model.named_children():
        total = sum(int(p.numel()) for p in module.parameters())
        trainable = sum(int(p.numel()) for p in module.parameters() if p.requires_grad)
        rows.append(
            {
                "layer_name": name,
                "layer_type": module.__class__.__name__,
                "total_params": total,
                "trainable_params": trainable,
                "status": "Trainable" if trainable > 0 else "Frozen",
            }
        )
    return rows
