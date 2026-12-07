import random
import numpy as np
import pandas as pd
import streamlit as st
from du_doan import tai_mo_hinh, du_doan

st.set_page_config(
    page_title="Dự đoán mức độ NYHA (Đầy đủ 139 chỉ số)",
    page_icon="🫀",
    layout="wide"
)

@st.cache_resource
def nap_goi():
    return tai_mo_hinh("nyha_model.joblib")

goi = nap_goi()
ui_spec = goi["ui_spec"]
mac_dinh = goi["mac_dinh"]

# --- Các hàm quản lý state cho 139 ô nhập ---
def khoi_tao_mac_dinh():
    st.session_state["nhan_that_demo"] = None
    st.session_state["nguon_du_lieu"] = "Mặc định"
    st.session_state.pop("ket_qua_moi_nhat", None)
    for c, sp in ui_spec.items():
        if sp["ti_le_thieu"] > 0:
            st.session_state[f"co_{c}"] = mac_dinh[c] is not None
        st.session_state[f"val_{c}"] = sp["mac_dinh"]

def random_thong_so_gia_lap():
    st.session_state["nhan_that_demo"] = None
    st.session_state["nguon_du_lieu"] = "Dữ liệu giả lập ngẫu nhiên"
    st.session_state.pop("ket_qua_moi_nhat", None)
    for c, sp in ui_spec.items():
        if sp["ti_le_thieu"] > 0:
            co_ket_qua = random.random() > min(sp["ti_le_thieu"], 0.75)
            st.session_state[f"co_{c}"] = co_ket_qua

        if sp["kieu"] == "chon":
            st.session_state[f"val_{c}"] = random.choice(sp["lua_chon"])
        else:
            val = random.uniform(sp["min"], sp["max"])
            st.session_state[f"val_{c}"] = int(round(val)) if sp["la_so_nguyen"] else round(val, 2)

    w = st.session_state.get("val_weight", 60.0)
    h = st.session_state.get("val_height", 1.65)
    if h > 0:
        st.session_state["val_BMI"] = round(w / (h ** 2), 2)

def nap_du_lieu_tu_dict(du_lieu_benh_nhan, nhan_that=None, nguon="Tập Test"):
    """Điền giá trị từ một dictionary {tên_biến: giá_trị} vào toàn bộ widget trên giao diện."""
    st.session_state["nhan_that_demo"] = nhan_that
    st.session_state["nguon_du_lieu"] = nguon
    st.session_state.pop("ket_qua_moi_nhat", None)

    so_bien_da_nap = 0
    for c, sp in ui_spec.items():
        if c not in du_lieu_benh_nhan:
            continue

        val = du_lieu_benh_nhan.get(c)
        la_na = (
            val is None
            or (isinstance(val, float) and np.isnan(val))
            or str(val).strip() in ("", "None", "nan", "NaN", "NA", "Không có dữ liệu")
        )

        if sp["ti_le_thieu"] > 0:
            st.session_state[f"co_{c}"] = not la_na

        if la_na:
            st.session_state[f"val_{c}"] = sp["mac_dinh"]
        else:
            try:
                if sp["kieu"] == "chon":
                    # Ép kiểu khớp với danh sách lựa chọn trong ui_spec
                    if isinstance(sp["mac_dinh"], int):
                        val_chuan = int(float(val))
                    elif isinstance(sp["mac_dinh"], float):
                        val_chuan = float(val)
                    else:
                        val_chuan = str(val).strip()

                    if val_chuan in sp["lua_chon"]:
                        st.session_state[f"val_{c}"] = val_chuan
                        so_bien_da_nap += 1
                    else:
                        st.session_state[f"val_{c}"] = sp["mac_dinh"]
                else:
                    num_val = float(val)
                    st.session_state[f"val_{c}"] = int(round(num_val)) if sp["la_so_nguyen"] else round(num_val, 2)
                    so_bien_da_nap += 1
            except (ValueError, TypeError):
                st.session_state[f"val_{c}"] = sp["mac_dinh"]

    return so_bien_da_nap

def nap_ca_benh_test():
    ca = random.choice(goi["mau_test"])
    nap_du_lieu_tu_dict(
        ca,
        nhan_that=ca.get("__nhan_that__"),
        nguon="Ca bệnh thực tế (Tập Test)"
    )

def phan_tich_file_csv(uploaded_files, dong_chon=0):
    """
    Hỗ trợ đọc 2 định dạng CSV:
    1. Dạng bảng ngang: Mỗi cột là 1 biến (vd: 139 cột), mỗi dòng là 1 bệnh nhân.
    2. Dạng dọc 2 cột [Tên thông tin, Số liệu]: Giống file xuất ra từ chính app này.
    """
    # Tạo bảng ánh xạ tên biến chuẩn (hỗ trợ cả dấu chấm và dấu cách)
    map_ten_bien = {}
    for c in ui_spec.keys():
        map_ten_bien[c.strip().lower()] = c
        map_ten_bien[c.replace(".", " ").strip().lower()] = c

    du_lieu_gop = {}
    nhan_that = None

    for file in uploaded_files:
        file.seek(0)
        try:
            df = pd.read_csv(file)
        except Exception:
            file.seek(0)
            df = pd.read_csv(file, sep=";")

        cols_lower = [str(col).strip().lower() for col in df.columns]

        # Trường hợp 1: File 2 cột [Tên thông tin, Số liệu] do app xuất ra
        if len(df.columns) == 2 and ("tên thông tin" in cols_lower or "số liệu" in cols_lower):
            col_ten, col_val = df.columns[0], df.columns[1]
            for _, row in df.iterrows():
                ten_raw = str(row[col_ten]).strip().lower()
                if ten_raw in map_ten_bien:
                    du_lieu_gop[map_ten_bien[ten_raw]] = row[col_val]

        # Trường hợp 2: File bảng ngang (các biến nằm ở tên cột)
        else:
            idx = min(dong_chon, len(df) - 1)
            row = df.iloc[idx]
            for col in df.columns:
                col_clean = str(col).strip().lower()
                if col_clean in map_ten_bien:
                    du_lieu_gop[map_ten_bien[col_clean]] = row[col]
                elif col_clean in ("__nhan_that__", "nyha", "nyha_class", "nhan_that", "label"):
                    val_nhan = str(row[col]).replace("NYHA", "").strip()
                    if val_nhan in ("II", "III", "IV"):
                        nhan_that = val_nhan

    return du_lieu_gop, nhan_that

def tao_csv_mau_ngang():
    """Tạo file CSV mẫu 1 dòng đầy đủ 139 biến từ tập test để người dùng tham khảo."""
    ca = goi["mau_test"][0]
    row = {c: ca.get(c, "") for c in ui_spec.keys()}
    if ca.get("__nhan_that__"):
        row["NYHA"] = ca.get("__nhan_that__")
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8-sig")

def tao_csv_chuyen_khoa(ten_nhom, ds_cot, nhap_hien_tai, xs_nhanh):
    """Tạo nội dung CSV 2 cột: [Tên thông tin, Số liệu] cho từng nhóm chuyên khoa."""
    dong_csv = []
    for c in ds_cot:
        ten_hien_thi = c.replace(".", " ")
        gia_tri = nhap_hien_tai.get(c)
        gia_tri_str = "Không có dữ liệu" if (gia_tri is None or (isinstance(gia_tri, float) and np.isnan(gia_tri))) else gia_tri
        dong_csv.append({"Tên thông tin": ten_hien_thi, "Số liệu": gia_tri_str})

    if xs_nhanh:
        nhan_dinh = max(xs_nhanh, key=xs_nhanh.get)
        dong_csv.append({"Tên thông tin": f"--- Kết quả nhánh {ten_nhom} ---", "Số liệu": ""})
        dong_csv.append({"Tên thông tin": "Xác suất NYHA II (%)", "Số liệu": round(xs_nhanh["II"] * 100, 2)})
        dong_csv.append({"Tên thông tin": "Xác suất NYHA III (%)", "Số liệu": round(xs_nhanh["III"] * 100, 2)})
        dong_csv.append({"Tên thông tin": "Xác suất NYHA IV (%)", "Số liệu": round(xs_nhanh["IV"] * 100, 2)})
        dong_csv.append({"Tên thông tin": "Nhận định nhánh chuyên khoa", "Số liệu": f"NYHA {nhan_dinh}"})

    df_export = pd.DataFrame(dong_csv, columns=["Tên thông tin", "Số liệu"])
    return df_export.to_csv(index=False).encode("utf-8-sig")

if "da_khoi_tao" not in st.session_state:
    khoi_tao_mac_dinh()
    st.session_state["da_khoi_tao"] = True

# --- Header Giao diện ---
st.title("🫀 Hệ thống dự đoán mức độ suy tim theo NYHA")
st.caption("Mô hình Stacking Chuyên khoa • Hỗ trợ nhập 139 biến lâm sàng, siêu âm tim, bệnh nền và xét nghiệm (Phục vụ nghiên cứu).")

# --- Khu vực Công cụ Nạp Dữ Liệu (Nhanh + CSV) ---
with st.container(border=True):
    st.markdown("#### ⚡ Bảng điều khiển nạp dữ liệu đầu vào")
    col_btn1, col_btn2, col_btn3, col_dl_mau = st.columns([1.2, 1.3, 1.0, 1.3])
    with col_btn1:
        if st.button("🎲 Random giả lập", use_container_width=True):
            random_thong_so_gia_lap()
            st.rerun()
    with col_btn2:
        if st.button("🏥 Nạp 1 ca Test ngẫu nhiên", use_container_width=True):
            nap_ca_benh_test()
            st.rerun()
    with col_btn3:
        if st.button("🔄 Đặt lại mặc định", use_container_width=True):
            khoi_tao_mac_dinh()
            st.rerun()
    with col_dl_mau:
        st.download_button(
            label="📄 Tải file CSV mẫu",
            data=tao_csv_mau_ngang(),
            file_name="mau_benh_nhan_nyha.csv",
            mime="text/csv",
            use_container_width=True,
            help="Tải file CSV chuẩn gồm 139 cột biến số để làm mẫu nhập liệu"
        )

    st.divider()

    # Khu vực Upload CSV
    col_up, col_opt = st.columns([2.5, 1.5])
    with col_up:
        uploaded_files = st.file_uploader(
            "📂 Nạp dữ liệu bệnh nhân từ file CSV (Hỗ trợ file bảng ngang hoặc ghép nhiều file chuyên khoa 2 cột)",
            type=["csv"],
            accept_multiple_files=True
        )
    with col_opt:
        so_dong_max = 1
        if uploaded_files:
            # Kiểm tra nhanh nếu file đầu tiên là bảng ngang có nhiều dòng
            try:
                uploaded_files[0].seek(0)
                df_check = pd.read_csv(uploaded_files[0])
                if len(df_check.columns) > 2 and len(df_check) > 1:
                    so_dong_max = len(df_check)
            except Exception:
                pass

        dong_chon = 0
        if so_dong_max > 1:
            dong_chon = st.number_input(
                f"Chọn dòng bệnh nhân (1 - {so_dong_max})",
                min_value=1,
                max_value=so_dong_max,
                value=1,
                step=1
            ) - 1
        else:
            st.write("")
            st.write("")

        if st.button("📥 Áp dụng dữ liệu từ CSV", type="secondary", use_container_width=True, disabled=not uploaded_files):
            du_lieu_csv, nhan_csv = phan_tich_file_csv(uploaded_files, dong_chon=dong_chon)
            if not du_lieu_csv:
                st.error("Không tìm thấy tên cột/biến nào khớp với 139 chỉ số của mô hình!")
            else:
                ten_cac_file = ", ".join([f.name for f in uploaded_files])
                so_bien = nap_du_lieu_tu_dict(
                    du_lieu_csv,
                    nhan_that=nhan_csv,
                    nguon=f"File CSV ({ten_cac_file}) - Đã khớp {so_bien if (so_bien := len(du_lieu_csv)) else 0} biến"
                )
                st.toast(f"Đã nạp thành công {so_bien} chỉ số từ file CSV!", icon="✅")
                st.rerun()

# Thanh trạng thái nguồn dữ liệu hiện tại
st.info(
    f"📌 **Nguồn dữ liệu hiện tại:** {st.session_state.get('nguon_du_lieu', 'Mặc định')}"
    + (f"  |  🏷️ **Nhãn gốc bệnh nhân:** `NYHA {st.session_state['nhan_that_demo']}`" if st.session_state.get("nhan_that_demo") else "")
)

# --- Form nhập liệu chia 4 Tab chuyên khoa ---
with st.form("form_nhap_day_du"):
    ten_tabs = list(goi["nhom_cot"].keys())
    tabs = st.tabs([f"{ten} ({len(goi['nhom_cot'][ten])} biến)" for ten in ten_tabs])

    nhap = {}
    for tab, ten_nhom in zip(tabs, ten_tabs):
        with tab:
            cols_ui = st.columns(3)
            for idx, c in enumerate(goi["nhom_cot"][ten_nhom]):
                sp = ui_spec[c]
                nhan = c.replace(".", " ")
                with cols_ui[idx % 3]:
                    with st.container(border=True):
                        co_du_lieu = True
                        if sp["ti_le_thieu"] > 0:
                            co_du_lieu = st.checkbox(
                                f"Có chỉ số (thiếu {sp['ti_le_thieu']:.0%})",
                                key=f"co_{c}"
                            )

                        if sp["kieu"] == "chon":
                            val = st.selectbox(nhan, sp["lua_chon"], key=f"val_{c}", disabled=not co_du_lieu)
                        else:
                            goi_y = f"Khoảng phổ biến (p1 - p99): {sp['min']:.2f} đến {sp['max']:.2f}"
                            step = 1 if sp["la_so_nguyen"] else 0.1
                            val = st.number_input(nhan, step=step, help=goi_y, key=f"val_{c}", disabled=not co_du_lieu)

                        nhap[c] = val if co_du_lieu else None

    st.divider()
    col_sub1, col_sub2 = st.columns([1.5, 2.5])
    with col_sub1:
        cho_phep_xuat_csv = st.checkbox("📥 Hiển thị nút xuất 4 file CSV chuyên khoa", value=True)
    with col_sub2:
        bam_du_doan = st.form_submit_button("🔍 Phân tích & Dự đoán mức độ NYHA", type="primary", use_container_width=True)

# --- Xử lý khi bấm nút dự đoán ---
if bam_du_doan:
    nhap_luu = dict(nhap)
    if nhap_luu.get("weight") is not None and nhap_luu.get("height") not in (None, 0):
        nhap_luu["BMI"] = round(float(nhap_luu["weight"]) / (float(nhap_luu["height"]) ** 2), 2)

    xs_tong, chi_tiet_nhanh = du_doan(goi, nhap_luu)
    st.session_state["ket_qua_moi_nhat"] = {
        "nhap": nhap_luu,
        "xs_tong": xs_tong,
        "chi_tiet_nhanh": chi_tiet_nhanh,
        "xuat_csv": cho_phep_xuat_csv,
    }

# --- Hiển thị kết quả ---
if "ket_qua_moi_nhat" in st.session_state:
    st.divider()
    kq = st.session_state["ket_qua_moi_nhat"]
    xs_tong = kq["xs_tong"]
    chi_tiet_nhanh = kq["chi_tiet_nhanh"]
    nhap_da_luu = kq["nhap"]
    lop_du_doan = max(xs_tong, key=xs_tong.get)

    c_res1, c_res2 = st.columns([1.1, 1.4])
    with c_res1:
        with st.container(border=True):
            st.subheader("🎯 Kết quả tổng hợp (Tầng 2 - Stacking)")
            m1, m2 = st.columns(2)
            m1.metric("Mức độ dự đoán", f"NYHA {lop_du_doan}")
            m2.metric("Độ tin cậy", f"{xs_tong[lop_du_doan]:.1%}")

            if st.session_state.get("nhan_that_demo"):
                nhan_that = st.session_state["nhan_that_demo"]
                if lop_du_doan == nhan_that:
                    st.success(f"✅ Khớp với chẩn đoán gốc của bệnh nhân (**NYHA {nhan_that}**).")
                else:
                    st.warning(f"⚠️ Chẩn đoán gốc của bệnh nhân là **NYHA {nhan_that}**.")

            st.bar_chart(pd.Series(xs_tong, name="Xác suất"), height=220)

    with c_res2:
        with st.container(border=True):
            st.subheader("🩺 Đánh giá chi tiết từng chuyên khoa (Tầng 1)")
            df_nhanh = pd.DataFrame(chi_tiet_nhanh).T
            df_nhanh["Nhận định nhánh"] = df_nhanh.idxmax(axis=1).apply(lambda x: f"NYHA {x}")
            for ten_nhom, ds_cot in goi["nhom_cot"].items():
                if all(nhap_da_luu.get(c) is None for c in ds_cot) and ten_nhom in df_nhanh.index:
                    df_nhanh.loc[ten_nhom, "Nhận định nhánh"] = "⚠️ Thiếu dữ liệu"
            st.dataframe(
                df_nhanh.style.format({"II": "{:.1%}", "III": "{:.1%}", "IV": "{:.1%}"}),
                use_container_width=True
            )

    # Khu vực tải 4 file CSV riêng lẻ
    if kq.get("xuat_csv"):
        with st.container(border=True):
            st.subheader("📥 Xuất dữ liệu & kết quả chi tiết ra 4 file CSV chuyên khoa")
            st.caption("Mỗi file gồm 2 cột: [Tên thông tin] và [Số liệu]. Bạn có thể dùng chính các file này để nạp lại ở phần trên.")

            ten_file_map = {
                "Lâm sàng & Sinh hiệu": "01_lam_sang_sinh_hieu.csv",
                "Siêu âm tim": "02_sieu_am_tim.csv",
                "Bệnh nền & Nhân trắc": "03_benh_nen_nhan_trac.csv",
                "Xét nghiệm máu & Sinh hóa": "04_xet_nghiem_mau_sinh_hoa.csv",
            }
            cols_dl = st.columns(4)
            for col_dl, (ten_nhom, ds_cot) in zip(cols_dl, goi["nhom_cot"].items()):
                csv_bytes = tao_csv_chuyen_khoa(
                    ten_nhom=ten_nhom,
                    ds_cot=ds_cot,
                    nhap_hien_tai=nhap_da_luu,
                    xs_nhanh=chi_tiet_nhanh.get(ten_nhom)
                )
                with col_dl:
                    st.download_button(
                        label=f"⬇️ {ten_nhom}",
                        data=csv_bytes,
                        file_name=ten_file_map.get(ten_nhom, f"{ten_nhom}.csv"),
                        mime="text/csv",
                        use_container_width=True,
                    )
