# TODO chi tiết đề tài

**Đề tài:** Ước lượng nhịp tim và mô phỏng quả tim từ video khuôn mặt bằng mô hình học sâu (bám theo `rPPG-Toolbox`).

## 0) Xác định mục tiêu và tiêu chí hoàn thành
- [ ] Chốt đầu ra bắt buộc:
  - [ ] Dự đoán tín hiệu rPPG theo thời gian từ video mặt.
  - [ ] Suy ra nhịp tim (BPM) theo cửa sổ thời gian.
  - [ ] Mô phỏng nhịp đập tim theo rPPG/BPM (video hoặc giao diện realtime/offline).
  - [ ] Báo cáo định lượng: MAE, RMSE, MAPE, Pearson, SNR, Bland-Altman.
- [ ] Chốt tập dữ liệu chính cho đồ án: **UBFC-rPPG** (vì bạn đang có sẵn).
- [ ] Chốt protocol đánh giá: train/valid/test không chồng chéo subject.

## 1) Chuẩn bị môi trường chạy
- [ ] Tạo môi trường Python tương thích (khuyến nghị Python 3.8 theo repo).
- [ ] Cài PyTorch + dependencies trong `requirements.txt`.
- [ ] Kiểm tra import chạy được:
  - [ ] `python main.py --help` chạy thành công.
  - [ ] Không lỗi thiếu package (opencv, yacs, scipy, sklearn, tqdm...).

## 1.1) Setup và chạy trên Google Colab
- [ ] Trong Colab, vào `Runtime -> Change runtime type -> GPU`.
- [ ] Mount Google Drive để lưu data/checkpoint:
  - [ ] `from google.colab import drive; drive.mount('/content/drive')`
- [ ] Clone repo vào Colab:
  - [ ] `!git clone https://github.com/ubicomplab/rPPG-Toolbox.git`
  - [ ] `%cd /content/rPPG-Toolbox`
- [ ] Cài dependencies (ưu tiên theo `requirements.txt`):
  - [ ] `!pip install -r requirements.txt`
  - [ ] Nếu thiếu torch đúng CUDA, cài lại torch phù hợp runtime Colab.
- [ ] Build phần mamba (nếu dùng model cần mamba):
  - [ ] `%cd /content/rPPG-Toolbox/tools/mamba`
  - [ ] `!python setup.py install`
  - [ ] `%cd /content/rPPG-Toolbox`
- [ ] Tổ chức dataset trên Drive đúng format UBFC:
  - [ ] Ví dụ: `/content/drive/MyDrive/UBFC-rPPG Dataset/...`
- [ ] Sửa config YAML cho Colab:
  - [ ] `DATA_PATH: /content/drive/MyDrive/UBFC-rPPG Dataset`
  - [ ] `CACHED_PATH: /content/drive/MyDrive/rPPG-Toolbox/PreprocessedData`
  - [ ] `LOG.PATH: /content/drive/MyDrive/rPPG-Toolbox/runs/exp`
  - [ ] `DEVICE: cuda:0`
- [ ] Chạy preprocess lần đầu với `DO_PREPROCESS: True`, các lần sau chuyển `False`.
- [ ] Chạy train/infer trực tiếp trên Colab, checkpoint và output lưu về Drive để không mất khi session reset.

### Mẫu cell Colab tối thiểu
```bash
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!git clone https://github.com/ubicomplab/rPPG-Toolbox.git
%cd /content/rPPG-Toolbox
!pip install -r requirements.txt
```

```bash
# Train
!python main.py --config_file configs/train_configs/UBFC_Project_EfficientPhys.yaml

# Baseline unsupervised
!python main.py --config_file configs/infer_configs/UBFC-rPPG_UNSUPERVISED.yaml
```

## 2) Chuẩn hóa dữ liệu UBFC-rPPG
- [ ] Xác nhận cấu trúc dữ liệu đang đúng cho loader:
  - [ ] `...\\UBFC-rPPG Dataset\\subjectX-...\\subjectX\\vid.avi`
  - [ ] `...\\UBFC-rPPG Dataset\\subjectX-...\\subjectX\\ground_truth.txt`
- [ ] Kiểm tra mỗi subject có đủ video + ground truth.
- [ ] Chọn đường dẫn dùng thống nhất trong YAML:
  - [ ] `DATA_PATH: D:\\BTL_ThiGiacMayTinh1\\UBFC-rPPG Dataset`
  - [ ] `CACHED_PATH: D:\\BTL_ThiGiacMayTinh1\\rPPG-Toolbox\\PreprocessedData`
  - [ ] (Colab) `DATA_PATH: /content/drive/MyDrive/UBFC-rPPG Dataset`
  - [ ] (Colab) `CACHED_PATH: /content/drive/MyDrive/rPPG-Toolbox/PreprocessedData`

## 3) Thiết kế thí nghiệm (protocol)
- [ ] Tạo 1 config train chính cho đồ án (ví dụ `configs\\train_configs\\UBFC_Project_EfficientPhys.yaml`).
- [ ] Thiết lập split:
  - [ ] Train: `BEGIN=0.0`, `END=0.7`
  - [ ] Valid: `BEGIN=0.7`, `END=0.85`
  - [ ] Test: `BEGIN=0.85`, `END=1.0`
- [ ] Thiết lập preprocessing:
  - [ ] `DO_CROP_FACE: True`, backend `HC` (ổn định, dễ tái lập).
  - [ ] `RESIZE: 72x72`
  - [ ] `DO_CHUNK: True`, `CHUNK_LENGTH: 180`
  - [ ] `DATA_TYPE`/`LABEL_TYPE` theo model (thường `DiffNormalized` + `Standardized`).
- [ ] Thiết lập model + train:
  - [ ] `MODEL.NAME: EfficientPhys` (baseline deep nhẹ, tốt).
  - [ ] `EPOCHS`, `BATCH_SIZE`, `LR` theo GPU thực tế.
  - [ ] `TEST.USE_LAST_EPOCH: False` để chọn best epoch theo validation.

## 4) Tiền xử lý dữ liệu (chỉ chạy 1 lần)
- [ ] Lần đầu đặt `DO_PREPROCESS: True` cho TRAIN/VALID/TEST.
- [ ] Chạy train config để kích hoạt preprocess và sinh cache/file-list.
- [ ] Kiểm tra thư mục `PreprocessedData` và `DataFileLists` đã sinh đầy đủ.
- [ ] Dùng notebook `tools\\preprocessing_viz\\viz_preprocessed_data.ipynb` kiểm tra:
  - [ ] ROI mặt cắt đúng.
  - [ ] Tín hiệu label/rPPG chunk hợp lý.
- [ ] Sau khi preprocess xong, chuyển `DO_PREPROCESS: False` để train nhanh.

## 5) Baseline không học sâu (để có mốc so sánh)
- [ ] Chạy `configs\\infer_configs\\UBFC-rPPG_UNSUPERVISED.yaml` với POS/CHROM/ICA...
- [ ] Lưu toàn bộ metric baseline (MAE/RMSE/MAPE/Pearson/SNR/BA).
- [ ] Ghi lại điểm mạnh/yếu của unsupervised làm phần phân tích.

## 6) Train mô hình học sâu chính
- [ ] Train mô hình 1: **EfficientPhys** (mô hình chính cho đồ án).
- [ ] Lưu checkpoint và log ở `runs\\exp\\...`.
- [ ] Kiểm tra đường loss + LR plot đã được xuất.
- [ ] Chạy test trên split test và ghi metric chính thức.

## 7) Train mô hình đối chứng (ablation thực dụng)
- [ ] Train thêm ít nhất 1 mô hình đối chứng: **TSCAN** hoặc **PhysNet**.
- [ ] Dùng cùng protocol split/preprocess để công bằng.
- [ ] Tổng hợp bảng so sánh:
  - [ ] Accuracy: MAE/RMSE/MAPE/Pearson
  - [ ] Chất lượng tín hiệu: SNR
  - [ ] Tốc độ suy luận (fps hoặc ms/chunk nếu đo được)

## 8) Xuất tín hiệu dự đoán để phục vụ mô phỏng tim
- [ ] Bật lưu output test (`TEST.OUTPUT_SAVE_DIR` tự sinh trong `runs\\exp\\...\\saved_test_outputs`).
- [ ] Đảm bảo có file `*_outputs.pickle` chứa:
  - [ ] `predictions`
  - [ ] `labels`
  - [ ] `fs`
- [ ] Dùng `tools\\output_signal_viz\\data_out_viz.ipynb` kiểm tra tín hiệu dự đoán vs nhãn.

## 9) Xây dựng mô-đun mô phỏng quả tim
- [ ] Tạo script mô phỏng (ví dụ `tools\\heart_sim\\heart_simulator.py`) đọc `*_outputs.pickle`.
- [ ] Thiết kế pipeline mô phỏng:
  - [ ] Làm trơn tín hiệu rPPG dự đoán (moving average/Savgol).
  - [ ] Tính BPM theo cửa sổ trượt (FFT hoặc peak detection).
  - [ ] Chuẩn hóa biên độ rPPG để điều khiển co giãn tim (scale/opacity/deformation).
- [ ] Tạo đầu ra trực quan:
  - [ ] Video hoặc GUI có tim đập theo thời gian.
  - [ ] Overlay BPM realtime.
  - [ ] Đồng bộ timeline giữa waveform và hoạt ảnh tim.
- [ ] Xử lý edge case:
  - [ ] Khi tín hiệu nhiễu mạnh thì giữ BPM ổn định bằng smoothing/median filter.
  - [ ] Chặn BPM ngoài khoảng sinh lý hợp lý (ví dụ 40–180) trước khi hiển thị.

## 10) Đánh giá chất lượng mô phỏng
- [ ] Định lượng:
  - [ ] Sai số BPM trung bình theo cửa sổ thời gian.
  - [ ] Độ trễ hiển thị BPM (nếu demo realtime).
- [ ] Định tính:
  - [ ] Tim đập có bám nhịp tăng/giảm theo tín hiệu.
  - [ ] Demo tốt ở nhiều subject khác nhau.

## 11) Hoàn thiện báo cáo và slide
- [ ] Viết phần Problem statement + motivation.
- [ ] Mô tả dữ liệu, preprocessing, kiến trúc mô hình.
- [ ] Trình bày protocol thực nghiệm + metric.
- [ ] Bảng kết quả baseline vs deep models.
- [ ] Hình minh họa:
  - [ ] Loss/LR curve
  - [ ] Bland-Altman plot
  - [ ] Predicted vs GT signal
  - [ ] Ảnh/video mô phỏng tim
- [ ] Phần thảo luận:
  - [ ] Điểm mạnh, hạn chế, lỗi thường gặp (motion, ánh sáng, blur).
  - [ ] Hướng mở rộng (cross-dataset, lightweight realtime, multi-signal).

## 12) Checklist bàn giao cuối cùng
- [ ] Code chạy lại được từ đầu với hướng dẫn rõ ràng.
- [ ] Có config cuối cùng cho mô hình tốt nhất.
- [ ] Có script chạy demo mô phỏng tim từ output mô hình.
- [ ] Có file kết quả định lượng và hình minh họa đầy đủ.
- [ ] Có README ngắn hướng dẫn:
  - [ ] Train
  - [ ] Test
  - [ ] Chạy mô phỏng tim

---

## Lệnh gợi ý tối thiểu (tham chiếu nhanh)
```bash
# Train + test theo config tự tạo
python main.py --config_file configs/train_configs/UBFC_Project_EfficientPhys.yaml

# Baseline unsupervised
python main.py --config_file configs/infer_configs/UBFC-rPPG_UNSUPERVISED.yaml

# Infer bằng model pretrained (demo nhanh)
python main.py --config_file configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml
```
