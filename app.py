import streamlit as st
import numpy as np
import pandas as pd
import onnxruntime as ort
from pathlib import Path

# ---------------------------------------------------------
# 1. Konfigurasi Halaman
# ---------------------------------------------------------
st.set_page_config(
    page_title="Rekomendasi Paket Telko",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Rekomendasi Paket Telko")
st.write(
    "Masukkan profil penggunaan pelanggan di bawah ini untuk mendapatkan "
    "rekomendasi paket telekomunikasi terbaik menggunakan model **Random Forest (ONNX)**."
)

# ---------------------------------------------------------
# 2. Load Model ONNX (Otomatis cari path relatif & fallback)
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Daftar kemungkinan nama file model ONNX di folder yang sama
CANDIDATE_MODELS = [
    "Telco RF Model.onnx",
    "telco_rf_model.onnx",
    "rf_telco_recommendation.onnx",
    "model.onnx",
]

def find_model_path() -> Path | None:
    for name in CANDIDATE_MODELS:
        candidate = BASE_DIR / name
        if candidate.exists():
            return candidate
    # Fallback: ambil file .onnx pertama yang ketemu di folder app.py
    onnx_files = list(BASE_DIR.glob("*.onnx"))
    return onnx_files[0] if onnx_files else None

MODEL_PATH = find_model_path()

@st.cache_resource
def load_session(model_path_str: str):
    return ort.InferenceSession(model_path_str)

if MODEL_PATH is None:
    st.error(
        "File model `.onnx` tidak ditemukan di folder yang sama dengan `app.py`.\n\n"
        f"Folder saat ini: `{BASE_DIR}`\n\n"
        "Pastikan file `Telco RF Model.onnx` sudah ditaruh di folder ini."
    )
    st.stop()

try:
    onnx_session = load_session(str(MODEL_PATH))
except Exception as e:
    st.error(f"Gagal memuat model ONNX `{MODEL_PATH.name}`:\n\n`{e}`")
    st.stop()

# Sidebar untuk informasi & debugging model (bisa ditutup)
with st.sidebar:
    st.header("ℹ️ Info Model ONNX")
    st.caption(f"File aktif: `{MODEL_PATH.name}`")
    with st.expander("Lihat Input & Output Model"):
        st.write("**Inputs:**")
        for inp in onnx_session.get_inputs():
            st.code(f"{inp.name} | {inp.type} | {inp.shape}")
        st.write("**Outputs:**")
        for out in onnx_session.get_outputs():
            st.code(f"{out.name} | {out.type} | {out.shape}")

# ---------------------------------------------------------
# 3. Fungsi Prediksi & Tampilan Hasil
# ---------------------------------------------------------
def predict_and_display(
    customer_id,
    plan_type,
    brand_device,
    avg_data_usage_gb,
    pct_video_usage,
    avg_call_duration,
    sms_freq,
    monthly_spend,
    topup_freq,
    travel_score,
    complaint_count,
):
    # Susun dictionary input per fitur sesuai pipeline skl2onnx
    inputs = {
        "avg_data_usage_gb": np.array([[avg_data_usage_gb]], dtype=np.float32),
        "pct_video_usage": np.array([[pct_video_usage]], dtype=np.float32),
        "avg_call_duration": np.array([[avg_call_duration]], dtype=np.float32),
        "sms_freq": np.array([[sms_freq]], dtype=np.float32),
        "monthly_spend": np.array([[monthly_spend]], dtype=np.float32),
        "topup_freq": np.array([[topup_freq]], dtype=np.float32),
        "travel_score": np.array([[travel_score]], dtype=np.float32),
        "complaint_count": np.array([[complaint_count]], dtype=np.float32),
        "plan_type": np.array([[plan_type]], dtype=object),
        "device_brand": np.array([[brand_device]], dtype=object),
    }

    # Filter agar tetap aman jika ternyata nama kolom di model berbeda
    required_names = [inp.name for inp in onnx_session.get_inputs()]
    feed_inputs = {k: v for k, v in inputs.items() if k in required_names}

    # Cek jika ada nama input yang kurang/beda ejaan
    missing = [name for name in required_names if name not in feed_inputs]
    if missing:
        st.error(
            f"Ada nama input model yang belum cocok: `{missing}`.\n\n"
            "Buka **Info Model ONNX** di sidebar kiri untuk melihat nama input yang persis."
        )
        return

    try:
        outputs = onnx_session.run(None, feed_inputs)

        predicted_label = outputs[0][0]
        raw_probs = outputs[1][0] if len(outputs) > 1 else None

        st.divider()
        st.subheader("Hasil Rekomendasi")
        if customer_id.strip():
            st.caption(f"ID Pelanggan: **{customer_id.strip()}**")

        st.success(f"Paket yang Direkomendasikan: **{predicted_label}**")

        # Tampilkan distribusi probabilitas jika tersedia
        if isinstance(raw_probs, dict):
            prob_df = pd.DataFrame(
                list(raw_probs.items()), columns=["Paket", "Probabilitas"]
            )
            prob_df["Persentase (%)"] = (prob_df["Probabilitas"] * 100).round(2)
            prob_df = prob_df.sort_values(by="Probabilitas", ascending=False).reset_index(drop=True)

            st.write("**Distribusi Probabilitas:**")
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            st.bar_chart(prob_df.set_index("Paket")["Persentase (%)"])
        elif raw_probs is not None:
            st.write("**Detail Probabilitas:**", raw_probs)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi:\n\n`{e}`")

# ---------------------------------------------------------
# 4. Form Input Fitur Pelanggan
# ---------------------------------------------------------
with st.form("prediction_form"):
    st.subheader("Data Penggunaan Pelanggan")

    customer_id = st.text_input(
        "ID Pelanggan (Opsional - hanya untuk tampilan)",
        placeholder="Contoh: CUST-001",
    )

    col1, col2 = st.columns(2)

    with col1:
        avg_data_usage_gb = st.number_input(
            "Rata-rata Penggunaan Data (GB)",
            min_value=0.0,
            value=10.0,
            step=0.5,
        )
        pct_video_usage = st.number_input(
            "Persentase Penggunaan Video (%)",
            min_value=0.0,
            max_value=100.0,
            value=30.0,
            step=1.0,
        )
        avg_call_duration = st.number_input(
            "Rata-rata Durasi Telepon (menit)",
            min_value=0.0,
            value=15.0,
            step=1.0,
        )
        sms_freq = st.number_input(
            "Frekuensi SMS",
            min_value=0.0,
            value=5.0,
            step=1.0,
        )
        monthly_spend = st.number_input(
            "Pengeluaran Bulanan (Rp)",
            min_value=0.0,
            value=100000.0,
            step=5000.0,
        )

    with col2:
        topup_freq = st.number_input(
            "Frekuensi Top-up",
            min_value=0.0,
            value=2.0,
            step=1.0,
        )
        travel_score = st.number_input(
            "Travel Score",
            min_value=0.0,
            value=1.0,
            step=0.1,
        )
        complaint_count = st.number_input(
            "Jumlah Komplain",
            min_value=0.0,
            value=0.0,
            step=1.0,
        )
        plan_type = st.selectbox(
            "Tipe Paket (Plan Type)",
            options=["Prepaid", "Postpaid"],
        )
        brand_device = st.selectbox(
            "Merek Perangkat (Device Brand)",
            options=["Apple", "Huawei", "Oppo", "Realme", "Samsung", "Vivo", "Xiaomi"],
        )

    submitted = st.form_submit_button("🔍 Prediksi Paket", use_container_width=True)

# ---------------------------------------------------------
# 5. Eksekusi Saat Tombol Ditekan
# ---------------------------------------------------------
if submitted:
    predict_and_display(
        customer_id=customer_id,
        plan_type=plan_type,
        brand_device=brand_device,
        avg_data_usage_gb=avg_data_usage_gb,
        pct_video_usage=pct_video_usage,
        avg_call_duration=avg_call_duration,
        sms_freq=sms_freq,
        monthly_spend=monthly_spend,
        topup_freq=topup_freq,
        travel_score=travel_score,
        complaint_count=complaint_count,
    )
