# DACNTT — RUL C-MAPSS: FD001 → FD003

Dự án phân tích và dự đoán Remaining Useful Life (RUL) với Random Forest, 1D-CNN, DANN và CORAL.

## Cấu trúc

```text
DACNTT/
├── data/raw/                 # dữ liệu gốc có sẵn; chỉ đọc, không sửa/di chuyển
├── data/processed/           # artifact tiền xử lý
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb
│   ├── 02_Baseline_Models.ipynb
│   ├── 03_Domain_Adaptation.ipynb
│   └── 04_Evaluation_Visualization.ipynb
├── src/config.py
├── src/utils.py
├── app/
├── results/metrics/           # CSV, metadata, dự đoán, embedding, báo cáo
├── results/figures/           # PNG từ EDA, baseline, domain adaptation và đánh giá
├── checkpoints/               # checkpoint .pt và cache huấn luyện .pkl
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
.

## Thứ tự chạy

1. `01_EDA_Preprocessing.ipynb` — khám phá dữ liệu và lưu artifact tiền xử lý vào `data/processed/`.
2. `02_Baseline_Models.ipynb` — huấn luyện baseline, lưu checkpoint, metric và dự đoán baseline.
3. `03_Domain_Adaptation.ipynb` — chạy DANN/CORAL, lưu metric, dự đoán, checkpoint và embedding để trực quan hóa.
4. `04_Evaluation_Visualization.ipynb` — **chỉ đọc kết quả đã lưu** từ notebook 02–03; tạo bảng/biểu đồ tổng hợp, không huấn luyện lại mô hình.


## Nơi lưu output

- `data/processed/`: preprocessing pickle/NPZ và metadata.
- `results/metrics/`: bảng CSV, dự đoán NPZ, embedding và báo cáo.
- `results/figures/`: PNG biểu đồ EDA, baseline, domain adaptation, t-SNE, so sánh metric và dự đoán.
- `checkpoints/`: checkpoint mô hình `.pt` và cache huấn luyện `.pkl`.

## Streamlit demo
Sau khi chạy notebook 03, chạy cell cuối **Tạo dữ liệu demo cho ứng dụng Streamlit** để sinh `app/demo_data.pkl`. Sau đó chạy `streamlit run app/app.py` từ thư mục gốc. Notebook 04 tạo hình t-SNE mà app có thể hiển thị. Xem `app/README.md` để biết chi tiết.
