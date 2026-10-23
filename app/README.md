# Streamlit demo — RUL C-MAPSS

## Cách tạo dữ liệu demo
1. Chạy notebook `notebooks/03_Domain_Adaptation.ipynb` từ đầu đến cuối.
2. Chạy cell cuối **Tạo dữ liệu demo cho ứng dụng Streamlit**. Cell này tạo `app/demo_data.pkl` từ các checkpoint/kết quả vừa chạy.
3. (Tuỳ chọn) Chạy notebook `04_Evaluation_Visualization.ipynb` để tạo hình t-SNE mà app có thể hiển thị.

## Chạy app
Từ thư mục gốc `DACNTT/`:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Nếu chạy từ thư mục `app/`, dùng:

```bash
pip install -r requirements.txt
streamlit run app.py
```

App cần `app/demo_data.pkl`, là artifact được tạo bởi cell cuối của notebook 03. File này không được tạo sẵn trong ZIP vì nó phải được sinh từ kết quả/checkpoint của lần chạy thực nghiệm của bạn.
