# DACNTT — Dự đoán Remaining Useful Life (RUL) trên C-MAPSS

Dự án nghiên cứu dự đoán **Remaining Useful Life (RUL)** và Domain Adaptation trên hai tập dữ liệu C-MAPSS **FD001** và **FD003**, thực hiện theo cả hai chiều chuyển miền:

- **FD001 → FD003**
- **FD003 → FD001**

Các mô hình baseline gồm Random Forest, SVR, KNN, MLP và 1D-CNN. Phần Domain Adaptation khảo sát CORAL cổ điển, DANN và Deep CORAL theo phạm vi triển khai trong các notebook.



## 1. Cài đặt môi trường

Khuyến nghị Python 3.10 hoặc 3.11.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Cài thư viện:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Nếu chạy trên Google Colab:** một số cell sử dụng `google.colab.files` để tải lên/tải kết quả xuống. Module `google.colab` được cung cấp sẵn trong môi trường Colab, không cài bằng `requirements.txt`.

## 2. Chuẩn bị dữ liệu

Đặt đủ sáu file C-MAPSS vào `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`
- `train_FD003.txt`
- `test_FD003.txt`
- `RUL_FD003.txt`

Không đưa dữ liệu C-MAPSS gốc lên GitHub nếu chưa có quyền phân phối. Các notebook đọc dữ liệu từ thư mục dữ liệu đã cấu hình; kiểm tra đường dẫn ở cell cấu hình đầu notebook nếu bạn lưu dữ liệu ở vị trí khác.

## 3. Thứ tự chạy notebook

Chạy lần lượt **01 → 02 → 03 → 04 → 05**:

1. **`01_EDA_Preprocessing.ipynb`** — cấu hình, nạp dữ liệu, EDA và tiền xử lý.
2. **`02_Baseline_Coral.ipynb`** — thiết lập hai chiều FD001 ↔ FD003; huấn luyện và đánh giá baseline; thực hiện CORAL cổ điển.
3. **`03_DANN_DeepCORAL.ipynb`** — thực hiện DANN và Deep CORAL; tổng hợp kết quả Domain Adaptation.
4. **`04_Evaluation_Analysis.ipynb`** — phân tích, đánh giá, trực quan hóa, so sánh kết quả và tổng kết thực nghiệm.
5. **`05_Save_Demo.ipynb`** — đóng gói demo Gradio/Hugging Face và xuất ZIP kết quả thực nghiệm.

### Lưu ý khi chạy

- Các notebook được tách từ một notebook gốc theo thứ tự cell. Một số biến, hàm và đối tượng được tạo ở notebook trước rồi sử dụng ở notebook sau.
- Vì vậy, hãy chạy năm notebook theo đúng thứ tự và trong **cùng một runtime/kernel**. Không khởi động lại runtime giữa các notebook. Nếu runtime bị reset, chạy lại từ notebook 01.
- Chạy các cell từ trên xuống dưới. Không bỏ qua cell thiết lập hoặc cell tạo biến trung gian.
- Notebook 05 là phần đóng gói demo và xuất kết quả; không phải bước huấn luyện Domain Adaptation mới.

## 4. Kết quả đầu ra

Các notebook tạo bảng metric, dự đoán, hình trực quan hóa, checkpoint và/hoặc gói kết quả trong quá trình chạy. Tên và vị trí đầu ra được thiết lập trong các cell cấu hình/ghi kết quả của notebook tương ứng.

Kết quả thực nghiệm cần được tạo bằng cách chạy notebook với dữ liệu C-MAPSS và môi trường thư viện phù hợp. README này không chứa sẵn kết quả hay khẳng định mô hình/phương pháp nào tốt nhất.

## 5. Demo Gradio trên Hugging Face

Notebook `05_Save_Demo.ipynb` có các cell tạo ứng dụng **Gradio** và đóng gói các tệp cần thiết cho Hugging Face Spaces.

Thực hiện theo hướng dẫn trong mục **“Cách đưa lên Hugging Face”** của notebook 05. Ứng dụng demo cần các artifact được tạo ở những bước trước; nếu chưa chạy và tạo artifact, demo có thể không hoạt động đầy đủ.
