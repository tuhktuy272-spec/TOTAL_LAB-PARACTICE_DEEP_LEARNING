# Lab 2 · `config/__tests__/`

Kiểm thử tầng 1 (`test_config.py`): xác minh đường dẫn mặc định, override biến môi trường sau import (`monkeypatch` + `tmp_path`), từ chối đường dẫn tương đối (`ValueError`) và tính đầy đủ của `CLASS_NAMES`, `ARCH_SPECS`, `HPARAM_DELTAS`.
