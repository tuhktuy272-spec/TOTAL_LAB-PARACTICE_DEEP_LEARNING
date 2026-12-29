# 03 · Notebook Execution Log (Lab 2)

- **Date**: 2026-12-29
- **Notebook**: `src/lab/lab_2/notebook/notebook_lab2.ipynb` (`kernel: dl-lab2`)
- **Run ID**: `20261229T040639333715Z_a78b7c`
- **Profile**: `CPU_STRATIFIED_PRETRAINED` (`800 train / 300 val / 500 test`, `128×128`, `2 epochs`, `pretrained=True`, `device=cpu`)
- **Duration**: `2m55s` · `12/12` code cells · `0` errors · `12` inline PNGs · `11` HTML tables
- **Key Metrics**:
  - `EXP-TL-RESNET` (`freeze`): Val Acc `61.00%` → Test Acc `66.20%` · Macro F1 `65.70%`
  - `EXP-FT-RESNET` (`partial_unfreeze`): Val Acc `78.33%`
  - `EXP-FT-VGG` (`partial_unfreeze`): Val Acc `76.00%`
  - `EXP-FT-DENSENET` (`partial_unfreeze`): Val Acc `81.00%` (Best P04)
  - `HP-BS-32` (`densenet121`, `batch_size=32`): Val Acc `85.33%` (Best P05) → **Test Acc `81.80%` (+15.60%) · Macro F1 `81.90%`**
  - Checkpoint parity (`weights_only=True`): `PASS` (`max_abs_diff = 0.0`)
  - TensorBoard logs: `7` event files trong `output/20261229T040639333715Z_a78b7c/tensorboard/`
  - Source SHA-256 intact: `True` (9/9 tệp CIFAR-10 không đổi)
