# Data Augmentation for Writer-Independent Vietnamese Handwritten Text Recognition

Mã nguồn và kết quả thực nghiệm của khóa luận tốt nghiệp *Data Augmentation for Writer-Independent Vietnamese Handwritten Text Recognition* và của bài báo đi kèm:

> Trần Phước Sang, Lê Thị Vĩnh Thanh. *Tăng cường dữ liệu toàn dòng và mức nét cho nhận dạng chữ viết tay tiếng Việt trên người viết chưa xuất hiện: đánh giá có kiểm soát với TrOCR trên VNOnDB.* Student Scientific Research Communication, 2026.

## Cấu trúc kho mã

| Thư mục | Nội dung |
|---|---|
| `src/` | tiền xử lý, bốn nhóm tăng cường (A–D), huấn luyện, đánh giá, tổng hợp |
| `configs/` | kế hoạch thí nghiệm (tầng 1, tầng 2, thí nghiệm thăm dò) |
| `tests/` | kiểm thử tự động |
| `notebooks/` | notebook chạy trên Kaggle (GPU T4) |
| `docs/PROTOCOL.md` | giao thức thực nghiệm |
| `results/` | kết quả thô từng phiên: `results42/43/44` (100% dữ liệu, seed 42–44), `results_f10…f75` (10–75% dữ liệu), `results_extra1/2` (thí nghiệm thăm dò) |
| `outputs/report*/` | bảng và hình tổng hợp dùng trong bài |

## Dữ liệu
VNOnDB **không** nằm trong kho này. Tải từ nguồn gốc (Nguyen et al., *Pattern Recognition*, 2018) và đặt vào `data/InkData_line/` và `data/VNOnDB_ICFHR2018_dataSplit/`.

## Tái lập các bảng của bài
```
pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.aggregate --inputs results/results42 results/results43 results/results44 --out_dir outputs/report
python -m src.stratum_analysis --inputs results/results42 results/results43 results/results44
python -m src.extra_report --inputs results/results42 results/results43 results/results44 results/results_f10 results/results_extra1 results/results_extra2 --out_dir outputs/report_extra
```

## Trích dẫn
Xem `CITATION.cff` (nút "Cite this repository" ở cột bên phải).

## Giấy phép
Mã nguồn theo giấy phép MIT (`LICENSE`). Dữ liệu VNOnDB theo giấy phép của tác giả bộ dữ liệu.

---
# Hướng dẫn chi tiết (từ README gốc của dự án)

Giao thức thực nghiệm (dùng để viết Chương 3): `docs/PROTOCOL.md`.

## Cài đặt
- Máy cá nhân (xử lý dữ liệu, xem trước augmentation; không cần GPU): `pip install -r requirements.txt`
- Huấn luyện: Kaggle, GPU T4, notebook `notebooks/kaggle_run.ipynb` (tự cài `transformers==5.20.2`).

## Dữ liệu
Giải nén `InkData_line.zip` và `VNOnDB_ICFHR2018_dataSplit.zip` vào `data/`. Không đưa dữ liệu lên GitHub.

## Trên máy cá nhân (cmd, từ thư mục dự án)
```
python -m unittest discover -s tests
python -m src.data_validation --ink_dir data/InkData_line --split train=data/VNOnDB_ICFHR2018_dataSplit/train_set.txt validation=data/VNOnDB_ICFHR2018_dataSplit/validation_set.txt test=data/VNOnDB_ICFHR2018_dataSplit/test_set.txt --out_dir outputs/validation
python -m src.export_splits --manifest outputs/validation/manifest.csv --out_dir outputs/splits
python -m src.aug_preview --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv --aug B
python -m src.aug_preview --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv --aug C
python -m src.aug_preview --ink_dir data/InkData_line --manifest outputs/validation/manifest.csv --aug D
```
Mở `outputs/aug_preview/<nhóm>/preview.html` để kiểm tra chữ và dấu còn đọc được không.

## Trên Kaggle
1. Dataset mã nguồn gồm 3 thư mục: `src/`, `tests/`, `configs/`.
2. Notebook: thêm dataset mã nguồn và dataset dữ liệu, bật GPU T4 x2 và Internet, dán nội dung
   `notebooks/kaggle_run.ipynb` (File > Import Notebook).
3. Sửa ô Cấu hình (`PLAN`, `ONLY`), rồi bấm **Save Version** (Save & Run All). Không chạy nền bằng `&`:
   Save Version kết thúc khi ô cuối xong và tắt mọi tiến trình nền.
4. Thứ tự kế hoạch:
   - `configs/pilot_canvas.json`: chọn khung ảnh (2 lần chạy, 5 epoch).
   - Sửa `CHOOSE_AFTER_PILOT` trong hai file kế hoạch chính thành khung đã chọn.
   - `configs/main_tier1_full_data.json`: A/B/C/D, 100% dữ liệu, 3 seed (12 lần chạy; chia nhiều phiên bằng `ONLY`).
   - `configs/main_tier2_fractions.json`: A/B/C/D, 10/25/50/75%, 1 seed (16 lần chạy).
   - `configs/extra_experiments.json`: thí nghiệm bổ sung E1 (BD, 3 seed), E2 (A/B/D 10%, seed 43, 44),
     E3 (A30, B30: tối đa 30 epoch), E4 (Bgeo: B chỉ hình học) – 12 lần chạy, chia 2 phiên bằng `ONLY`.
5. Tải `results.zip` ở tab Output sau mỗi phiên.

## Tổng hợp kết quả
Thí nghiệm bổ sung: `python -m src.extra_report --inputs <các thư mục kết quả> --out_dir outputs\report_extra`;
phân tích tầng novel và Holm: `python -m src.stratum_analysis --inputs results42 results43 results44`.
```
python -m src.summarize --runs outputs/runs --out outputs/summary/summary.csv
```
Bảng chỉ đọc từ file mà các lần chạy thật sự ghi ra. Ô trống nghĩa là lần chạy chưa có giá trị đó.

Bảng và hình cho Chương 4, gộp nhiều phiên Kaggle (zip hoặc thư mục, thêm dần khi có phiên mới):
```
python -m src.aggregate --inputs results_s42.zip results_s43.zip --out_dir outputs/report
```
Ra `outputs/report/report.md` (bảng + danh sách lần chạy còn thiếu), các file CSV và `fig_*.png`
(hình cần `pip install matplotlib`). So sánh theo người viết: Wilcoxon, kiểm định dấu, bootstrap theo người viết.

## Các module
| File | Việc |
|---|---|
| `src/preprocessing.py` | đọc InkML (nhiều dòng/file), vẽ nét lên khung cố định |
| `src/data_validation.py` | manifest, kiểm tra lỗi dữ liệu và rò rỉ Writer_ID |
| `src/export_splits.py` | lưu danh sách Writer_ID và dòng của từng tập |
| `src/stray_strokes.py` | phát hiện nét lạc |
| `src/text_overlap.py` | đo mức trùng nội dung giữa train và val/test |
| `src/fractions.py` | tập con lồng nhau 10–100% |
| `src/augmentations.py` | nhóm B, C, D |
| `src/aug_preview.py` | xem trước augmentation |
| `src/dataset.py` | Dataset cho TrOCR |
| `src/metrics.py` | CER/WER |
| `src/evaluate.py` | chỉ số theo tầng nội dung |
| `src/error_analysis.py` | lỗi dấu, CER theo người viết, mẫu đúng/sai |
| `src/train.py` | một lần chạy |
| `src/experiment_runner.py` | chạy một kế hoạch trên 1–2 GPU |
| `src/summarize.py` | bảng tổng hợp |
| `src/aggregate.py` | gộp nhiều phiên: trung bình ± độ lệch chuẩn theo seed, mức dữ liệu, lỗi dấu, so sánh theo người viết, hình |
| `src/check_*.py`, `src/benchmark_step.py`, `src/inspect_inkml.py`, `src/show_outliers.py`, `src/preview_canvas.py` | công cụ kiểm tra |
