"""Ứng dụng dự đoán tổng giá nhà tại Hà Nội.
Đặt app.py cùng thư mục với:
- gia_nha_model.joblib
- thong_tin_du_lieu.json
Chạy: python -m streamlit run app.py
Mô hình phải là toàn bộ Pipeline đã huấn luyện với y = Tổng giá (VNĐ).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

THU_MUC = Path(__file__).resolve().parent
DUONG_DAN_MODEL = THU_MUC / "gia_nha_model.joblib"
DUONG_DAN_INFO = THU_MUC / "thong_tin_du_lieu.json"

st.set_page_config(
    page_title="Dự đoán giá nhà Hà Nội",
    page_icon="🏠",
    layout="centered",
)


def dinh_dang_vnd(gia):
    """Định dạng số tiền theo dạng 4.000.160.000 VNĐ."""
    return f"{float(gia):,.0f}".replace(",", ".")


def dinh_dang_ty(gia_vnd):
    """Đổi VNĐ sang tỷ đồng, dùng dấu phẩy thập phân: 4,00 tỷ."""
    return f"{gia_vnd / 1e9:.2f}".replace(".", ",") + " tỷ"


@st.cache_resource
def nap_mo_hinh():
    if not DUONG_DAN_MODEL.exists():
        raise FileNotFoundError(f"Không tìm thấy file mô hình: {DUONG_DAN_MODEL}")
    if not DUONG_DAN_INFO.exists():
        raise FileNotFoundError(f"Không tìm thấy file thông tin: {DUONG_DAN_INFO}")
    model = joblib.load(DUONG_DAN_MODEL)
    with open(DUONG_DAN_INFO, "r", encoding="utf-8") as f:
        info = json.load(f)
    return model, info


# 1. Nạp mô hình và file thông tin
try:
    model, info = nap_mo_hinh()
except Exception as exc:
    st.error("Không thể nạp mô hình hoặc file thông tin dữ liệu.")
    st.code(str(exc))
    st.info(
        "Kiểm tra hai file gia_nha_model.joblib và thong_tin_du_lieu.json "
        "có nằm cùng thư mục với app.py hay không. Môi trường chạy Streamlit "
        "cũng cần có phiên bản thư viện tương thích với môi trường đã huấn luyện mô hình."
    )
    st.stop()

# 2. Đọc danh mục dùng để tạo các lựa chọn trên giao diện
danh_muc = info.get("danh_muc", {})
huyen_theo_quan = info.get("huyen_theo_quan", {})
if not danh_muc or not huyen_theo_quan:
    st.error(
        "File thong_tin_du_lieu.json thiếu 'danh_muc' hoặc 'huyen_theo_quan'. "
        "Hãy tạo lại file JSON từ notebook huấn luyện."
    )
    st.stop()

cac_quan = sorted(str(q) for q in huyen_theo_quan.keys())
loai_hinh_list = sorted(str(x) for x in danh_muc.get("Loại hình nhà ở", []))
phap_ly_list = sorted(str(x) for x in danh_muc.get("Giấy tờ pháp lý", []))
if not cac_quan or not loai_hinh_list or not phap_ly_list:
    st.error("Danh mục quận, loại hình nhà ở hoặc giấy tờ pháp lý đang trống trong file JSON.")
    st.stop()

# 3. Phạm vi nhập liệu lấy từ dữ liệu đã dùng để huấn luyện
try:
    dt_min, dt_max = map(float, info["khoang_dien_tich"])
    tang_min, tang_max = map(int, map(float, info["khoang_so_tang"]))
    pn_min, pn_max = map(int, map(float, info.get("khoang_so_phong_ngu", [1, 11])))
except (KeyError, TypeError, ValueError):
    st.error("Thiếu hoặc sai định dạng 'khoang_dien_tich' / 'khoang_so_tang' trong JSON.")
    st.stop()

# 4. Sai số trung bình (MAE) - tương thích JSON bản mới (VNĐ) và bản cũ (tỷ đồng)
mae_vnd = None
if "mae_test_vnd" in info:
    mae_vnd = float(info["mae_test_vnd"])
elif "mae_test_ty" in info:
    mae_vnd = float(info["mae_test_ty"]) * 1_000_000_000

# 5. Giao diện nhập liệu
st.title("🏠 Dự đoán giá nhà Hà Nội")
st.caption(
    "Mô hình XGBoost học từ bộ dữ liệu nhà ở Hà Nội (VN_housing_dataset.csv). "
    "Kết quả chỉ mang tính tham khảo."
)

st.subheader("Thông tin căn nhà")
cot_trai, cot_phai = st.columns(2)

# Không đặt trong st.form để danh sách phường đổi ngay khi chọn quận khác
with cot_trai:
    quan = st.selectbox("Quận", cac_quan)
    huyen = st.selectbox("Phường", sorted(huyen_theo_quan[quan]))
    loai_hinh = st.selectbox("Loại hình nhà ở", loai_hinh_list)
    phap_ly = st.selectbox("Giấy tờ pháp lý", phap_ly_list)

with cot_phai:
    dien_tich = st.number_input(
        "Diện tích (m²)",
        min_value=dt_min,
        max_value=dt_max,
        value=min(max(50.0, dt_min), dt_max),
        step=1.0,
    )
    so_tang = st.number_input(
        "Số tầng",
        min_value=tang_min,
        max_value=tang_max,
        value=min(max(4, tang_min), tang_max),
        step=1,
    )
    so_phong_ngu = st.number_input(
        "Số phòng ngủ",
        min_value=pn_min,
        max_value=pn_max,
        value=min(max(3, pn_min), pn_max),
        step=1,
    )

# 6. Dự đoán
if st.button("Dự đoán giá", type="primary"):
    # Đúng 7 cột, đúng tên như lúc huấn luyện
    du_lieu = pd.DataFrame([{
        "Diện tích": float(dien_tich),
        "Số tầng": float(so_tang),
        "Số phòng ngủ": float(so_phong_ngu),
        "Quận": quan,
        "Huyện": huyen,
        "Loại hình nhà ở": loai_hinh,
        "Giấy tờ pháp lý": phap_ly,
    }])

    try:
        gia = float(model.predict(du_lieu)[0])
    except Exception as exc:
        st.error("Không thể dự đoán. Có thể phiên bản thư viện khác môi trường huấn luyện.")
        st.code(str(exc))
        st.stop()

    st.divider()
    st.metric("Giá dự đoán", f"{dinh_dang_vnd(gia)} VNĐ")
    gia_m2 = f"{gia / float(dien_tich) / 1e6:.1f}".replace(".", ",")
    st.write(f"Khoảng **{dinh_dang_ty(gia)}**, tương đương khoảng **{gia_m2} triệu/m²**.")

    if mae_vnd:
        thap = max(gia - mae_vnd, 0)
        cao = gia + mae_vnd
        st.info(
            f"Khoảng tham khảo: {dinh_dang_ty(thap)} đến {dinh_dang_ty(cao)}."
        )
        st.caption(
            f"Sai số trung bình (MAE) của mô hình trên tập kiểm tra là {dinh_dang_ty(mae_vnd)}. "
            "Đây là mức sai lệch trung bình, không phải khoảng tin cậy; "
            "với các căn giá cao, sai lệch thường lớn hơn."
        )