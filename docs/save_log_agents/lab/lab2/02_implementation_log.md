# 02 · Implementation Log (Lab 2)

- **Date**: 2026-12-29
- **Package**: `src/lab/lab_2/`
- **Completed Modules**:
  - `config/paths.py`, `config/settings.py` (`ExperimentSpec`, `HParamDelta`, 4 `ARCH_SPECS`, 3 `HPARAM_DELTAS`).
  - `src/data.py` (`build_transforms`, `split_train_val`, `build_cifar10_loaders`, `build_loaders_from_datasets`, `inventory_data_dir`).
  - `src/models.py` (`build_pretrained_model` cho `resnet18`, `vgg11_bn`, `densenet121`; `set_frozen_bn_eval`; `count_parameters`; `inspect_classifier_head`).
  - `src/metrics.py` (`predict_loader`, `collect_loader_images`, `compute_classification_metrics`, `select_prediction_samples`).
  - `src/trainer.py` (`train_with_tensorboard` ghi đủ `scalar`/`graph`/`image`/`histogram`, `save_checkpoint`, `load_checkpoint` với `weights_only=True`, `verify_checkpoint_parity`).
  - `src/experiments.py` (`run_arch_suite`, `run_hparam_suite`).
  - `src/figures.py`, `src/html_visualize/tables.py`, `src/html_visualize/theme.css` (`.lab2-table`).
  - `src/export.py` (`create_run_dir`, `write_manifest`, `export_csv`, `export_figure`).
  - `notebook/notebook_lab2.ipynb` (20 cells: `M00–M07`, `C01–C12`).
- **Hygiene**: 0 comment, 0 docstring, 0 icon trong toàn bộ mã nguồn, test, CSS và code cell.
