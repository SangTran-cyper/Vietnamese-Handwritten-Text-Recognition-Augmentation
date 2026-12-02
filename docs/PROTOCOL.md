# Giao thức thực nghiệm (nguồn cho Chương 3)

File này ghi các quyết định đã cố định trong code. Mục nào đánh dấu **[chưa chốt]** phải được quyết định
trước khi chạy thí nghiệm chính, và không được đổi sau khi đã thấy kết quả test.

## 1. Dữ liệu
- Nguồn: VNOnDB / HANDS-VNOnDB2018, mức dòng (`InkData_line`), 255 file InkML, 7.296 dòng.
- Writer_ID đọc từ thẻ `<Writer_ID>` trong từng file, không suy ra từ tên file.
- Split: split chính thức của ICFHR2018 (`train_set.txt`, `validation_set.txt`, `test_set.txt`).
  Kiểm tra trên dữ liệu thật: train 4.433 dòng / 106 người viết, validation 1.229 / 35, test 1.634 / 60,
  0 người viết dùng chung giữa các tập. `src/export_splits.py` dừng với lỗi nếu phát hiện trùng.
  **[chưa chốt]** Xác nhận với GVHD việc dùng split chính thức thay vì tự chia lại.
- Giới hạn đã đo (`src/text_overlap.py`): split tách người viết nhưng **không tách nội dung**. 84,6% dòng
  validation và 73,9% dòng test có ít nhất 90% cụm 4 từ đã xuất hiện trong văn bản train
  (trùng nguyên dòng: 7,2% và 8,9%). Vì vậy kết quả được báo cáo thêm theo tầng nội dung (mục 5).
- Nét lạc: nét nhỏ và cô lập (kích thước <= 1 x chiều cao dải chữ, cách nét gần nhất > 2 x chiều cao dải chữ)
  bị bỏ trước khi vẽ, cho mọi tập và mọi thí nghiệm. Ảnh hưởng 30/7.296 dòng (train 10, val 13, test 7).

## 2. Ảnh đầu vào và nhãn
- Vẽ nét InkML trực tiếp lên khung cố định H x W, giữ tỉ lệ, căn trái, căn giữa theo chiều dọc, lề 4 px,
  nét 2 px, khử răng cưa (vẽ ở 3x rồi thu nhỏ).
- Khung **96x1536** (đã chốt). Chọn bằng `configs/pilot_canvas.json` (nhóm A, 5 epoch, seed 42, 400 dòng
  validation) theo quy tắc đặt trước: chọn 96x2048 chỉ khi CER validation tốt nhất thấp hơn ít nhất 5% tương đối.
  Kết quả 28/10/2026: CER validation tốt nhất 96x1536 = 7,43%, 96x2048 = 8,33%, nên chọn 96x1536.
- Chuẩn hóa pixel: mean = std = 0,5 (đọc từ image processor của checkpoint).
- Tokenizer: RobertaTokenizer của `microsoft/trocr-base-handwritten`, không đổi giữa các thí nghiệm. Đã kiểm tra
  mã hóa rồi giải mã lại đúng 7.296/7.296 nhãn. Nhãn tối đa 160 token (dài nhất quan sát được: 140), không cắt.

## 3. Mô hình và huấn luyện (giống nhau cho mọi thí nghiệm)
- `microsoft/trocr-base-handwritten` (333,9 triệu tham số), ViT encoder với `interpolate_pos_encoding=True`.
- AdamW, lr 5e-5, weight decay 0,01, warmup 5% rồi giảm tuyến tính, clip gradient 1,0, fp16 trên GPU,
  batch 8. Đây là giá trị khởi đầu, chưa tinh chỉnh.
- Tối đa 15 epoch, dừng sớm sau 4 epoch không cải thiện. Chọn checkpoint theo **CER micro trên một tập con
  cố định 400 dòng validation** (seed 0, giống nhau ở mọi lần chạy). Test chỉ đánh giá một lần, ở cuối, với
  checkpoint đó. Giải mã greedy.
- Mức dữ liệu 10/25/50/75/100%: tập con lồng nhau lấy theo dòng chỉ từ train (`src/fractions.py`, seed 42).
  **Đã chốt (29/10/2026):** mọi mức dùng cùng 15 epoch và cùng quy tắc dừng sớm (`min_train_steps = 0`).
  Hệ quả phải ghi trong Chương 4: mức 10% chỉ có khoảng 840 bước cập nhật, và ngay ở 100% dữ liệu mô hình vẫn còn
  cải thiện ở epoch cuối (seed 42: cả A, B, C, D đều tốt nhất ở epoch 14/14), nên các mức nhỏ có thể chưa hội tụ.
  Cùng số bước như mức 100% không khả thi (mức 10% cần khoảng 150 epoch, riêng phần đánh giá khoảng 7 giờ).

## 4. Các nhóm thí nghiệm
| Nhóm | Mức tác động | File cấu hình |
|---|---|---|
| A | không augmentation | — |
| B | toàn dòng: xoay ±1,5°, shear x ±8°, co giãn dọc 0,9–1,1, tỉ lệ lấp khung 0,85–1, vị trí ngẫu nhiên; độ dày nét 1,5–2,6; mức xám mực/nền, nhiễu Gauss σ ≤ 6 | `configs/aug_B_global.json` |
| C | cục bộ trên **ảnh raster**: biến dạng đàn hồi trong 2–4 cửa sổ ngang (5–20% bề rộng), dịch chuyển ≤ 3 px | `configs/aug_C_local.json` |
| D | mức nét trên **dữ liệu online InkML** (lấy cảm hứng từ SlA/FgAA): affine nhỏ từng nét, nhiễu điểm điều khiển theo độ dài cung; nét nhỏ (dấu) chỉ dịch nhẹ | `configs/aug_D_stroke.json` |

- B: phần hình học tác động lên tọa độ của cả dòng trước khi vẽ (tương đương biến đổi affine toàn ảnh nhưng
  không cắt mực ở mép), phần độ sáng và nhiễu tác động lên ảnh.
- D **không** khớp đường cong Bézier, **không** tách thành phần chữ, **không** dùng Bayesian Optimization.
  Phải gọi là "lấy cảm hứng từ SlA/FgAA". Trước khi viết Chương 3 cần đọc bài gốc [8], [9] để mô tả đúng
  chỗ giống và khác.
- Khác với bản Chương 3 hiện tại: trong khóa luận, nhóm D đang được mô tả là "tổ hợp toàn ảnh + cục bộ (tùy
  chọn)". Code làm theo yêu cầu ban đầu (D = mức nét, lấy cảm hứng SlA/FgAA). Cần sửa Chương 3 cho khớp.
- Tham số được kiểm tra bằng mắt bằng `src/aug_preview.py` trên 6 dòng **train** mỗi nhóm (0 ảnh có mực chạm mép
  khung). Nhóm C được tăng nhẹ (1–3 cửa sổ, ≤ 2,5 px thành 2–4 cửa sổ, ≤ 3 px) vì bản đầu gần như không thấy thay
  đổi; quyết định này đưa ra trước mọi lần chạy chính, không dựa trên kết quả validation hay test.
  Validation và test không bao giờ bị augment.

## 5. Chỉ số
- Chuẩn hóa cho cả tham chiếu và dự đoán: Unicode NFC, gộp khoảng trắng, cắt hai đầu. Giữ chữ hoa/thường,
  dấu câu và dấu tiếng Việt. Khoảng cách Levenshtein (thay, xóa, chèn đều 1).
- Chỉ số chính: CER/WER **micro** (tổng lỗi / tổng độ dài tham chiếu). Phụ: macro (trung bình theo dòng,
  bỏ dòng tham chiếu rỗng).
- Tầng nội dung (so với toàn bộ văn bản train): `seen` nếu ≥ 50% cụm 4 từ đã có trong train, `novel` nếu < 50%,
  `short` nếu ít hơn 4 từ. Báo cáo CER/WER cho toàn bộ, `novel` và `seen`.
- Phân tích lỗi (`src/error_analysis.py`): căn chỉnh Levenshtein; chỉ phân loại phép thay thế, theo phân tách
  Unicode NFD: chỉ khác hoa/thường, dấu thanh, dấu mũ/trăng/móc, cả hai, d↔đ, khác. Thêm CER theo Writer_ID.

## 6. Tái lập và giới hạn
- Mỗi lần chạy lưu: `config.json` (toàn bộ tham số, cấu hình augmentation, phiên bản thư viện, GPU),
  `train_subset.csv`, `log.jsonl`, `status.json`, `metrics_test.json`, `predictions_test.csv`, `error_analysis/`.
- Checkpoint đầy đủ (~5 GB/lần chạy) bị xóa sau khi chạy vì giới hạn 20 GB của Kaggle. Lần chạy seed 42 ở 100%
  dữ liệu giữ `best_fp16.pt` (~0,7 GB).
- Mỗi cấu hình chính chạy 3 seed (42, 43, 44); các mức dữ liệu nhỏ chỉ 1 seed. Phải nêu rõ giới hạn này.
