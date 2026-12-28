# Kết quả đã lưu

Bộ bàn giao giữ checkpoint cho ba mô hình chính đã chốt bằng validation:

| Mô hình | Thư mục (tính từ `artifacts/`) |
| --- | --- |
| E1 Linear | `experiments/E1_paper_s1/seed_42_20261219_182738_413914/` |
| E2 Semantic | `experiments/E2_paper_s1/seed_42_20261218_105724_787091/` |
| E3 Gated positive | `experiments/E3_v2_paper_s1/head_20261219_121641_246890/runs/gated_seed_42/` |

Giữ checkpoint, config, mapping, threshold, provenance, lịch sử và kết quả
validation của ba run này. E3 là bản export; dùng
`restore_run()` trong `src/vigoemotions_classifications/paper_s1/sweep.py` để
khôi phục vào thư mục mới trước khi load. Hàm này lấy các file nguồn được khai
báo trong `export_manifest.json` từ repo và kiểm tra hash. File nguồn phải khớp
với metadata training; commit training là
`dcda9623b7d8ff0a099136c9b134005ecb0c23b4`.

## Kết quả phục vụ báo cáo

Giữ đầy đủ kết quả test của cả bảy cấu hình tại:

`kaggle_outputs/notebook5f16529dd0/test_results/seed_42_20261220_092344_958440/`

Các file `main_comparison.csv`, `test_comparison.csv`, `ablation_comparison.csv`,
metrics từng nhãn và predictions là nguồn để viết báo cáo và phân tích lỗi.
Lịch sử, metrics, predictions validation, bảng/biểu đồ ablation, selection,
kiểm tra parity, embedding, correlation và metadata của các run phụ cũng được giữ.

## Phần đã lược bỏ

Đã xóa bảy checkpoint E3 phụ: baseline của cả hai stage, signed/positive/top-k
residual của stage graph, graph residual và gated shuffled của stage head.
Đồng thời xóa ZIP baseline, log chạy và hai ảnh output notebook trong
`__results___files/`. Giữ các biểu đồ tổng hợp có tên rõ nghĩa phục vụ báo cáo.
Danh sách chính xác, dung lượng và hash file đã xóa nằm trong
`handoff_manifest.json`.

Các thư mục run phụ chỉ còn artifacts phục vụ báo cáo, không còn checkpoint để
chạy inference hoặc SHAP. Các `export_manifest.json`, `selection.json` và metadata
lịch sử được giữ nguyên để truy vết kết quả gốc; chúng có thể tham chiếu checkpoint
đã xóa. Không dùng `restore_run()` cho các run phụ này. Notebook đánh giá đủ bảy
cấu hình cần được cung cấp lại checkpoint phụ nếu muốn chạy lại; kết quả test đã
lưu vẫn đầy đủ.

## Dữ liệu và môi trường

Repo không chứa văn bản của bộ dữ liệu. Tạo `train.jsonl`, `validation.jsonl` và
`test.jsonl` theo [README chính](../README.md#2-tạo-dữ-liệu). Predictions chỉ chứa
ID, nhãn và xác suất, nên đọc ví dụ lỗi cần ghép với dữ liệu theo `id`.

Dùng môi trường theo `pyproject.toml` và `uv.lock`, tokenizer ViSoBERT ở revision
ghi trong config.

## Lấy checkpoint

Ba `best_model.pt` không nằm trong repo này. Lệnh tải từ repo gốc và mã SHA-256 ở
[README chính](../README.md#4-tải-checkpoint-tùy-chọn).

Khôi phục run E3 chính vào thư mục tạm mới, không sửa bản export trong repo:

```bash
PYTHONPATH=src uv run --locked python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from vigoemotions_classifications.paper_s1.sweep import restore_run

root = Path.cwd()
source = root / 'artifacts/experiments/E3_v2_paper_s1/head_20261219_121641_246890/runs/gated_seed_42'
destination = Path(mkdtemp(prefix='vigoemotions-shap-')) / 'e3_gated_positive'
restore_run(source, destination, repo_root=root)
print('Run E3 đã khôi phục:', destination)
PY
```

E1/E2 có đủ file để load trực tiếp từ thư mục run. Khi load qua code dự án,
model/tokenizer ViSoBERT ở revision đã pin còn cần được tải từ Hugging Face
hoặc có sẵn trong cache.
