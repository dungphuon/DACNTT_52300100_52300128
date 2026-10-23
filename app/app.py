import os, pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Demo dự đoán RUL động cơ", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))


@st.cache_data
def load():
    data_path = os.path.join(HERE, "demo_data.pkl")
    if not os.path.isfile(data_path):
        return None
    with open(data_path, "rb") as f:
        return pickle.load(f)


D = load()
if D is None:
    st.title("Demo dự đoán RUL động cơ")
    st.error("Chưa có app/demo_data.pkl. Hãy chạy toàn bộ notebook 03_Domain_Adaptation.ipynb, "
             "sau đó chạy cell cuối 'Tạo dữ liệu demo cho ứng dụng Streamlit'.")
    st.stop()
seeds, units, eng, models, cap = D["seeds"], D["units"], D["eng"], D["models"], D["cap"]
names = list(models.keys())
pal = ["#7e57c2", "#9aa0a6", "#4c8bf5", "#e8710a", "#188038", "#d93025"]
col = {names[i]: pal[i % len(pal)] for i in range(len(names))}


def nasa(y, p):
    d = np.asarray(p) - np.asarray(y)
    return float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum())


def pred(name, u, mode):
    e = eng[u]
    a = models[name][:, e["start"]:e["start"] + e["n"]]
    if a.shape[0] == 1 or mode == "Ensemble":
        return a.mean(0)
    return a[seeds.index(int(mode.split()[-1]))]


st.title("Dự đoán tuổi thọ còn lại (RUL) của động cơ phản lực")
st.caption("C-MAPSS: các mô hình huấn luyện trên FD001 (1 chế độ lỗi), áp dụng sang FD003 "
           "(2 chế độ lỗi) mà không dùng nhãn RUL của FD003 cho UDA. RUL thực tế giữ giá trị gốc NASA; "
           "nhãn huấn luyện và đầu ra dự đoán giới hạn " + str(cap) + " cycle.")

with st.sidebar:
    st.header("Tuỳ chọn")
    u = st.selectbox("Chọn động cơ trong FD003", units)
    sel = st.multiselect("Mô hình", names, default=names)
    mode = st.selectbox("Seed (mô hình học sâu)", ["Ensemble"] + ["Seed " + str(s) for s in seeds])
    st.markdown("**Cách đọc:** đường dự đoán nằm *trên* đường thực tế là dự đoán **trễ** "
                "(nguy hiểm hơn, NASA Score phạt nặng hơn); nằm *dưới* là dự đoán sớm.")

e = eng[u]
c0, c1 = int(e["cycle"][0]), int(e["cycle"][-1])
k = st.slider("Xem đến cycle", c0, c1, c1)
idx = k - c0

t1, t2, t3 = st.tabs(["Từng động cơ", "Toàn bộ 100 động cơ FD003", "t-SNE"])

with t1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=e["cycle"], y=e["rul"], name="RUL thực tế",
                             line=dict(color="black", dash="dash")))
    for n in sel:
        p = pred(n, u, mode)
        fig.add_trace(go.Scatter(x=e["cycle"][:idx + 1], y=p[:idx + 1], name=n,
                                 line=dict(color=col[n])))
    fig.add_vline(x=k, line_dash="dot", line_color="gray")
    fig.update_layout(xaxis_title="Cycle", yaxis_title="RUL (cycle)", height=460,
                      legend=dict(orientation="h"))
    st.plotly_chart(fig)
    if len(sel) > 0:
        cs = st.columns(len(sel))
        for i in range(len(sel)):
            p = pred(sel[i], u, mode)[idx]
            d = p - float(e["rul"][idx])
            cs[i].metric(sel[i], f"{p:.0f} cycle", f"{d:+.0f} so với thực tế", delta_color="off")
            cs[i].caption("dự đoán trễ" if d > 0 else "dự đoán sớm")
    with st.expander("Tín hiệu cảm biến (đã chuẩn hoá)"):
        ss = st.multiselect("Cảm biến", D["sensors"], default=D["sensors"][:3])
        f2 = go.Figure()
        for s_ in ss:
            f2.add_trace(go.Scatter(x=e["cycle"][:idx + 1], y=e["x"][:idx + 1, D["sensors"].index(s_)],
                                    name=s_))
        f2.update_layout(xaxis_title="Cycle", height=320)
        st.plotly_chart(f2)

with t2:
    st.subheader("Kết quả tại cycle cuối của mỗi động cơ (" + mode + ")")
    y = np.array([eng[x]["rul"][-1] for x in units])
    rows = []
    for n in names:
        p = np.array([pred(n, x, mode)[-1] for x in units])
        rows.append({"Mô hình": n, "RMSE": round(float(np.sqrt(np.mean((p - y) ** 2))), 2),
                     "NASA Score": round(nasa(y, p)), "Bias (dự đoán - thực tế)": round(float(np.mean(p - y)), 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Bảng tổng hợp nhiều seed (mean ± std)")
    st.dataframe(pd.DataFrame(D["table"]), hide_index=True)

with t3:
    candidates = [
        os.path.join(HERE, "fig_tsne.png"),
        os.path.join(HERE, "..", "results", "figures", "tsne_domain_alignment.png"),
        os.path.join(HERE, "..", "results", "figures", "fig_tsne.png"),
    ]
    pth = next((p for p in candidates if os.path.isfile(p)), None)
    if pth:
        st.image(pth, caption="t-SNE đặc trưng của FD001 (source) và FD003 (target)")
    else:
        st.info("Chưa có hình t-SNE. Hãy chạy notebook 04_Evaluation_Visualization.ipynb.")
