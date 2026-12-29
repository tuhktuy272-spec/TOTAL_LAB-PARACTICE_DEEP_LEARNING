# Lab 2 · `config/`

Chứa cấu hình bất biến và hàm giải đường dẫn cho Lab 2 (chỉ dùng thư viện chuẩn Python, không import `torch`):

- `paths.py`: giải đường dẫn `DATA_DIR`, `NOTEBOOK_FILE`, `DEFAULT_OUTPUT`; hỗ trợ override tuyệt đối qua `DL_LAB2_DATA_DIR` và `DL_LAB2_OUTPUT_ROOT`.
- `settings.py`: hằng số `CLASS_NAMES`, `IMG_SIZE`, `IMAGENET_MEAN`, `IMAGENET_STD`, `ARCH_SPECS` (4 cấu hình P04) và `HPARAM_DELTAS` (3 biến thể P05).
