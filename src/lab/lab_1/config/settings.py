from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    hidden_dims: tuple
    activation: str
    dropout: float
    optimizer: str
    lr: float
    weight_decay: float
    momentum: float
    epochs: int


CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

INPUT_SHAPE = (1, 28, 28)
INPUT_DIM = 784
NUM_CLASSES = 10
NORM_MEAN = (0.5,)
NORM_STD = (0.5,)
VAL_RATIO = 0.2
SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 0
DEFAULT_EPOCHS = 15
CORRECT_GRID_COUNT = 10
ERROR_GRID_COUNT = 12
PARITY_ATOL = 1e-6

BASELINE_SPEC = ExperimentSpec(
    exp_id="EXP-00",
    hidden_dims=(256, 128),
    activation="relu",
    dropout=0.0,
    optimizer="adam",
    lr=1e-3,
    weight_decay=0.0,
    momentum=0.0,
    epochs=DEFAULT_EPOCHS,
)

EXPERIMENT_SPECS = (
    BASELINE_SPEC,
    ExperimentSpec(
        exp_id="EXP-01",
        hidden_dims=(64,),
        activation="relu",
        dropout=0.0,
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.0,
        momentum=0.0,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-02",
        hidden_dims=(512, 256, 128),
        activation="relu",
        dropout=0.2,
        optimizer="adam",
        lr=1e-3,
        weight_decay=1e-4,
        momentum=0.0,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-03",
        hidden_dims=(256, 128),
        activation="tanh",
        dropout=0.0,
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.0,
        momentum=0.0,
        epochs=DEFAULT_EPOCHS,
    ),
    ExperimentSpec(
        exp_id="EXP-04",
        hidden_dims=(256, 128),
        activation="relu",
        dropout=0.0,
        optimizer="sgd",
        lr=1e-2,
        weight_decay=0.0,
        momentum=0.9,
        epochs=DEFAULT_EPOCHS,
    ),
)
