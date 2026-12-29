from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    arch: str
    mode: str
    optimizer: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9
    batch_size: int = 64
    dropout: float = 0.2
    epochs: int = 8


@dataclass(frozen=True)
class HParamDelta:
    exp_id: str
    lr: float | None = None
    batch_size: int | None = None
    dropout: float | None = None
    weight_decay: float | None = None
    label: str = ""


CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

SUPPORTED_ARCHS = ("resnet18", "vgg11_bn", "densenet121")
SUPPORTED_MODES = ("freeze", "partial_unfreeze")
SUPPORTED_OPTIMIZERS = ("adamw", "sgd")

NUM_CLASSES = 10
IMG_SIZE = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VAL_RATIO = 0.2
SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 0
DEFAULT_EPOCHS = 8
PARITY_ATOL = 1e-6

ARCH_SPECS = (
    ExperimentSpec(
        exp_id="EXP-TL-RESNET",
        arch="resnet18",
        mode="freeze",
        optimizer="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=BATCH_SIZE,
        dropout=0.2,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-FT-RESNET",
        arch="resnet18",
        mode="partial_unfreeze",
        optimizer="adamw",
        lr=3e-4,
        weight_decay=1e-4,
        batch_size=BATCH_SIZE,
        dropout=0.2,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-FT-VGG",
        arch="vgg11_bn",
        mode="partial_unfreeze",
        optimizer="adamw",
        lr=3e-4,
        weight_decay=1e-4,
        batch_size=BATCH_SIZE,
        dropout=0.2,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-FT-DENSENET",
        arch="densenet121",
        mode="partial_unfreeze",
        optimizer="adamw",
        lr=3e-4,
        weight_decay=1e-4,
        batch_size=BATCH_SIZE,
        dropout=0.2,
        epochs=DEFAULT_EPOCHS,
    ),
)

HPARAM_DELTAS = (
    HParamDelta(
        exp_id="HP-LR-HIGH",
        lr=1e-3,
        label="Tang learning rate len 1e-3",
    ),
    HParamDelta(
        exp_id="HP-BS-32",
        batch_size=32,
        label="Giam batch size tu 64 xuong 32",
    ),
    HParamDelta(
        exp_id="HP-REG",
        dropout=0.3,
        weight_decay=1e-3,
        label="Tang dropout 0.3 va weight decay 1e-3",
    ),
)
