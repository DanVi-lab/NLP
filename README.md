# ViGoEmotions-NLP

**Khai thác ngữ nghĩa và tương quan nhãn trong phân loại cảm xúc đa nhãn tiếng Việt**

Mã nguồn và kết quả đi kèm báo cáo học phần Xử lý ngôn ngữ tự nhiên. Bài toán: gán một hoặc nhiều trong 28 nhãn (27 cảm xúc và `neutral`) cho bình luận mạng xã hội tiếng Việt, trên bộ dữ liệu [UIT ViGoEmotions][dataset] gồm 20.664 bình luận.

Repo này phát triển từ repo thực nghiệm của nhóm, [hnguyen-beo/ViGoEmotions-Classification][goc]. Code huấn luyện và kết quả E1, E2, E3 lấy từ đó. Phần làm riêng cho môn NLP nằm trong [`nlp_analysis/`](nlp_analysis/).

## Câu hỏi nghiên cứu và kết quả chính

| Câu hỏi | Trả lời ngắn |
| --- | --- |
| **RQ1.** Chuẩn hóa, tách từ và mã hóa subword giữ lại và làm mất thông tin gì? | Emoji được giữ và là tín hiệu rất mạnh. Từ điển teencode không xét ngữ cảnh nên đổi `:v` thành `: vậy` ở 105 câu train và `t` thành `tao` ở 628 câu. Dấu `_` của PyVi làm 18 trong 35 âm tiết bị SentencePiece cắt vụn, so với 7 trong 324 ở các âm tiết khác (đếm trên 24 câu có lưu token). |
| **RQ2.** Ngữ nghĩa nhãn và tương quan nhãn có giúp đầu phân loại tốt hơn không? | Chưa. E1 Linear dẫn đầu trên test. Embedding của các nhãn gần trùng nhau (cosine trung bình 0,86), và E3 chỉ khác E2 ở 37 trong 57.848 quyết định trên validation. |
| **RQ3.** Mô hình sai ở đâu? | F1 từng nhãn đi theo độ đồng thuận của người gán nhãn (Spearman 0,71), hầu như không theo số mẫu train (0,16). Lỗi tập trung ở nhóm nhãn tiêu cực gần nghĩa và ở câu không có emoji. |

| Cấu hình | Val Macro-F1 (%) | Test Macro-F1 (%) | Test Micro-F1 (%) |
| --- | ---: | ---: | ---: |
| **E1 Linear** | 61,65 | **61,19** | **62,79** |
| E2 Semantic | 61,73 | 60,25 | 61,96 |
| E3 Signed residual | 61,65 | 60,45 | 62,06 |
| E3 Positive residual | 61,74 | 60,18 | 62,04 |
| E3 Top-k residual | 61,48 | 60,33 | 61,98 |
| E3 Gated positive (E3 chính) | 61,81 | 60,16 | 61,83 |
| E3 Gated, đồ thị xáo (đối chứng) | **61,88** | 60,27 | 61,93 |

Mọi kết quả dùng một seed (42) và ngưỡng 0,5, nên chênh lệch vài phần mười điểm chưa đủ để xếp hạng. [Bảng số liệu gốc][test-csv]

## Quy trình

```text
Bình luận gốc
  → chuẩn hóa kịch bản 1 (chữ thường, chữ lặp, teencode, dấu câu; giữ emoji)
  → tách từ PyVi
  → SentencePiece của ViSoBERT
  → ViSoBERT, lấy pooler output h
  → E1  Linear       z = Wh + b
    E2  Semantic     cosine giữa h và embedding của câu mô tả nhãn
    E3  Correlation  E2 cộng thêm đồ thị tương quan Pearson giữa các nhãn
  → sigmoid, ngưỡng 0,5
```

## Tìm code theo báo cáo

| Nội dung trong báo cáo | File |
| --- | --- |
| Đặc trưng ngôn ngữ, emoji và nhãn (Bảng I, II) | [`nlp_analysis/phan_tich_nlp.py`](nlp_analysis/phan_tich_nlp.py), [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| Chuẩn hóa và tách từ | [`paper_s1/preprocessing.py`](src/vigoemotions_classifications/paper_s1/preprocessing.py), [`notebooks/02`](notebooks/02_preprocessing_paper_s1.ipynb) |
| Mã hóa subword | [`paper_s1/dataset.py`](src/vigoemotions_classifications/paper_s1/dataset.py) |
| E1 Linear | [`paper_s1/model.py`](src/vigoemotions_classifications/paper_s1/model.py), [`notebooks/03a`](notebooks/03a_training_baseline_paper_s1.ipynb) |
| E2 Semantic | [`paper_s1/label_semantic.py`](src/vigoemotions_classifications/paper_s1/label_semantic.py), [`data/label_descriptions.csv`](data/label_descriptions.csv), [`notebooks/03b`](notebooks/03b_training_semantic_paper_s1.ipynb) |
| E3 Correlation | [`paper_s1/correlation_semantic.py`](src/vigoemotions_classifications/paper_s1/correlation_semantic.py), notebook [`03c graph`](notebooks/03c_training_correlation_graph.ipynb) và [`03c head`](notebooks/03c_training_correlation_head.ipynb) |
| Kết quả validation và test (Bảng IV) | [`notebooks/04`](notebooks/04_test_evaluation.ipynb), [`test_comparison.csv`][test-csv] |
| Phân tích lỗi (Bảng V, VI, Hình 2, 3) | [`nlp_analysis/phan_tich_nlp.py`](nlp_analysis/phan_tich_nlp.py), [`nlp_analysis/so_lieu_nlp.json`](nlp_analysis/so_lieu_nlp.json) |
| SHAP | [`notebooks/05`](notebooks/05-shap-explanations.ipynb), [`shap_results/`](artifacts/kaggle_outputs/shap_results/) |

## Cách chạy

Chạy từ thư mục gốc của repo, bằng Bash trên Linux, WSL hoặc Kaggle. Cần Python 3.11 và [uv](https://docs.astral.sh/uv/).

### 1. Cài đặt

```bash
uv sync --locked --python 3.11
```

### 2. Tạo dữ liệu

Repo không chứa văn bản của bộ dữ liệu, vì [tác giả không cho phân phối lại][terms], kể cả bản đã chỉnh sửa. Các lệnh dưới tải CSV và từ điển từ repo của tác giả, kiểm tra SHA-256 rồi tạo lại ba file JSONL đã dùng khi huấn luyện:

```bash
uv run --locked python scripts/download_dictionaries.py
uv run --locked python scripts/prepare_paper_s1.py
cp data/processed_paper_s1/{train,validation,test}.jsonl data/
```

Chỉ chép ba file JSONL. Giữ nguyên `data/manifest.json` có sẵn, vì checkpoint đã lưu được đối chiếu với đúng manifest này.

### 3. Chạy lại phân tích của báo cáo

```bash
uv run --locked python nlp_analysis/phan_tich_nlp.py
```

Không cần GPU. Kết quả ghi vào `nlp_analysis/ket_qua_moi/`, gồm `so_lieu_nlp.json`, `hinh2_kappa_f1.png` và `hinh3_lat_cat.png`. Hai mục `dau_E2` và `dau_E3` (cosine giữa các nhãn, mức hiệu chỉnh của đồ thị) cần checkpoint. Khi chưa có, script bỏ qua hai mục này và vẫn tính phần còn lại.

### 4. Tải checkpoint (tùy chọn)

Ba file `best_model.pt`, mỗi file khoảng 390 MB, vượt giới hạn 100 MB của GitHub nên không nằm trong repo này. Chúng được lưu bằng [Git LFS](https://git-lfs.com/) ở [repo gốc][goc]:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/hnguyen-beo/ViGoEmotions-Classification.git ../ViGoEmotions-goc
git -C ../ViGoEmotions-goc lfs pull --include="*best_model.pt"

for run in \
  E1_paper_s1/seed_42_20261219_182738_413914 \
  E2_paper_s1/seed_42_20261218_105724_787091 \
  E3_v2_paper_s1/head_20261219_121641_246890/runs/gated_seed_42
do
  cp "../ViGoEmotions-goc/artifacts/experiments/$run/best_model.pt" "artifacts/experiments/$run/"
done
sha256sum artifacts/experiments/*/seed_*/best_model.pt artifacts/experiments/*/head_*/runs/*/best_model.pt
```

| Mô hình | SHA-256 |
| --- | --- |
| E1 Linear | `f70478cbb0f4a1c29781bab6b6d47852906fcc3035ad99584c0f9b6a8e97f08a` |
| E2 Semantic | `21c316da31e186e93ca1f1be81bdab174c45919d2dd4f34732dfe3cb09c8cc1e` |
| E3 Gated positive | `e493c21862ed5ef7963f063f6a969d4fb5f7cb1ba8592564eea7efe0b8b36be4` |

### 5. Huấn luyện lại (cần GPU)

```bash
RUN_ROOT=artifacts/experiments/local_run
uv run --locked python scripts/train_paper_s1.py --data-dir data --output-dir "$RUN_ROOT/e1"
uv run --locked python scripts/train_e2_paper_s1.py --data-dir data --output-dir "$RUN_ROOT/e2"
uv run --locked python scripts/train_e3_paper_s1.py --data-dir data \
  --correlation-head gated_logits --correlation-graph positive --alpha 1 \
  --output-dir "$RUN_ROOT/e3"
```

Trên Tesla T4, mỗi lượt mất khoảng hai giờ. Đánh giá một run trên test:

```bash
uv run --locked python scripts/evaluate_e2_paper_s1.py --run-dir "$RUN_ROOT/e2" --data-dir data
```

E1 dùng `evaluate_paper_s1.py`, E3 dùng `evaluate_e3_paper_s1.py`. Các notebook 03a đến 05 được viết để chạy trên Kaggle và tự tải code từ repo gốc.

### 6. Kiểm thử

```bash
PYTHONPATH=src uv run --locked python -m unittest discover -s tests
```

Có 128 trong 131 test đạt. Ba test còn lại không đạt cả ở repo gốc, vì chúng kiểm tra cài đặt GPU và đường dẫn Kaggle lưu trong notebook 03b và 03c, không liên quan tới mô hình hay số liệu.

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| `nlp_analysis/` | Phân tích riêng cho báo cáo NLP: đặc trưng ngôn ngữ, tác dụng phụ của tiền xử lý, lỗi theo nhãn và theo đặc điểm câu |
| `src/` | Tiền xử lý, dataset, ba đầu phân loại, huấn luyện và metrics |
| `scripts/` | Lệnh tạo dữ liệu, huấn luyện, đánh giá, ablation và SHAP |
| `configs/` | Cấu hình E1, E2, E3 |
| `notebooks/` | EDA, tiền xử lý, huấn luyện, đánh giá test và SHAP |
| `data/` | Mô tả 28 nhãn, mapping, manifest và embedding nhãn. Văn bản được tạo ở bước 2. |
| `docs/` | Thiết kế từng mô hình, nguồn của mô tả nhãn, các lượt rà soát kết quả |
| `artifacts/` | Lịch sử huấn luyện, metrics, dự đoán validation và test, SHAP. [Chi tiết](artifacts/README.md) |
| `tests/` | Kiểm thử tiền xử lý, mô hình và quy trình đánh giá |

File trong `src/`, `scripts/` và `configs/` được giữ đúng phiên bản đã huấn luyện, vì script khôi phục E3 đối chiếu SHA-256 của chúng. Nếu sửa code ở đó, `restore_run()` sẽ báo lỗi với run đã lưu.

## Dữ liệu và tài liệu tham khảo

Bộ dữ liệu ViGoEmotions chỉ dùng cho nghiên cứu phi lợi nhuận và giáo dục, theo [điều khoản của tác giả][terms].

- T. Q. Hung, P. T. Nam, S. T. Luu, K. V. Nguyen (2026). [ViGoEmotions: A Benchmark Dataset For Fine-grained Emotion Detection on Vietnamese Texts](https://aclanthology.org/2026.eacl-long.129/). EACL.
- N. Nguyen, T. Phan, D.-V. Nguyen, K. Nguyen (2023). [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/). EMNLP.
- S. M. Lundberg, S.-I. Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). NeurIPS.
- [Notebook kịch bản 1 của tác giả bộ dữ liệu](https://github.com/ricardo-tran/ViGoEmotions/blob/09b082d829920d08ab3c24535fbc730a5f377a14/model/ViSoBERT.ipynb)

[dataset]: https://huggingface.co/datasets/uitnlp/vigoemotions
[terms]: https://github.com/ricardo-tran/ViGoEmotions#license
[goc]: https://github.com/hnguyen-beo/ViGoEmotions-Classification
[test-csv]: artifacts/kaggle_outputs/notebook5f16529dd0/test_results/seed_42_20261220_092344_958440/test_comparison.csv
