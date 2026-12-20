import streamlit as st
import pandas as pd
import numpy as np
import onnxruntime as rt
import sqlite3
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None


def get_wib_timestamp():
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    return datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S")


# --- 1. KONFIGURASI HALAMAN STREAMLIT ---
st.set_page_config(
    page_title="Matchify - Rekomendasi Paket Telco AI",
    page_icon="📱",
    layout="wide"
)

# --- STYLING CSS KUSTOM (LATAR BELAKANG PUTIH BERSIH) ---
st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
    }
    .block-container {
        padding-top: 1rem;
        background-color: #FFFFFF;
    }
    .matchify-header {
        background-color: #606376;
        padding: 22px;
        text-align: center;
        color: white;
        font-size: 28px;
        font-weight: bold;
        letter-spacing: 1px;
        border-radius: 0px 0px 10px 10px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
    .section-title {
        text-align: center;
        color: #606376;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 18px;
        letter-spacing: 0.5px;
    }
    .matchify-card {
        background-color: #F8FAFC;
        padding: 20px;
        border-radius: 14px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
        border-left: 7px solid #606376;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
    }
    .catalog-card {
        background-color: #F8FAFC;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 14px;
        border: 1px solid #E2E8F0;
        height: 100%;
    }
    .badge-rank {
        background-color: #E2E8F0;
        color: #334155;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
    }
    .badge-score {
        background-color: #EEF2FF;
        color: #4F46E5;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
        float: right;
    }
    </style>
""", unsafe_allow_html=True)

# --- RENDER HEADER ---
st.markdown('<div class="matchify-header">Matchify</div>', unsafe_allow_html=True)

# --- INISIALISASI DATABASE SQLITE ---
DB_PATH = "matchify.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            customer_id TEXT,
            plan_type TEXT,
            device_brand TEXT,
            avg_data_usage_gb REAL,
            pct_video_usage REAL,
            avg_call_duration REAL,
            sms_freq INTEGER,
            monthly_spend REAL,
            topup_freq INTEGER,
            travel_score REAL,
            complaint_count INTEGER,
            top_recommendation TEXT,
            confidence REAL
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(
    customer_id, plan_type, device_brand, avg_data_usage_gb, pct_video_usage,
    avg_call_duration, sms_freq, monthly_spend, topup_freq, travel_score,
    complaint_count, top_recommendation, confidence
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_history (
            created_at, customer_id, plan_type, device_brand,
            avg_data_usage_gb, pct_video_usage, avg_call_duration, sms_freq,
            monthly_spend, topup_freq, travel_score, complaint_count,
            top_recommendation, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        get_wib_timestamp(),
        customer_id if customer_id else "BARU",
        plan_type,
        device_brand,
        float(avg_data_usage_gb),
        float(pct_video_usage),
        float(avg_call_duration),
        int(sms_freq),
        float(monthly_spend),
        int(topup_freq),
        float(travel_score),
        int(complaint_count),
        top_recommendation,
        float(confidence)
    ))
    conn.commit()
    conn.close()


init_db()

# --- 2. LOAD MODEL ONNX, DATA PELANGGAN, & KATALOG TELKOMSEL CSV ---
@st.cache_resource
def load_onnx_model():
    return rt.InferenceSession("rf_telco_recommendation.onnx")


@st.cache_data
def load_customer_db():
    try:
        df = pd.read_csv("ac-01_telco_customer_behavior_mock_data.csv")
        if "customer_id" in df.columns:
            df["customer_id"] = df["customer_id"].astype(str).str.strip().str.upper()
            return df
    except Exception:
        pass
    return pd.DataFrame()


@st.cache_data
def load_catalog_df():
    try:
        df = pd.read_csv("katalog_telkomsel_indonesia_2026.csv")
        return df
    except Exception:
        return pd.DataFrame()


try:
    onnx_session = load_onnx_model()
except Exception as e:
    onnx_session = None
    st.error(f"Gagal memuat model ONNX. Pastikan file 'rf_telco_recommendation.onnx' ada di folder yang sama! Error: {e}")

customer_df = load_customer_db()
catalog_df = load_catalog_df()

# --- 3. PEMETAAN LABEL MODEL -> KATEGORI DI CSV KATALOG ---
labels_mapping = {
    0: "Data Booster",
    1: "Device Upgrade Offer",
    2: "Family Plan Offer",
    3: "General Offer",
    4: "Retention Offer",
    5: "Roaming Pass",
    6: "Streaming Partner Pack",
    7: "Top-up Promo",
    8: "Voice Bundle"
}

model_to_csv_offer = {
    "General Offer": "General Offer",
    "Device Upgrade Offer": "Device Upgrade",
    "Data Booster": "Data Booster",
    "Retention Offer": "Retention Offer",
    "Top-up Promo": "Upgrade Offer",
    "Streaming Partner Pack": "Video Bundle",
    "Roaming Pass": "Roaming Pass",
    "Family Plan Offer": "Family Plan",
    "Voice Bundle": "Voice Bundle"
}

csv_to_model_offer = {v: k for k, v in model_to_csv_offer.items()}

# Fallback statis (menggunakan varian paling dasar/kecil dari CSV)
package_details = {
    "General Offer": {
        "title": "🎁 General Offer — Super Seru 6 GB (14 Hari)",
        "price": "Rp 25.000",
        "quota": "6 GB",
        "time": "14 Hari (Berlaku 24 Jam)",
        "benefit": "Kuota internet 6 GB (harga UMB Rp25.000; outlet Rp23.999). Sumber: telkomsel.com/promo/ssdikotamu.",
        "reasoning": "Pola penggunaan data dan pengeluaran bulanan Anda berada pada kategori reguler."
    },
    "Device Upgrade Offer": {
        "title": "📱 Device Upgrade Offer — Halo Optima Bundling (73 GB/bln)",
        "price": "Rp 255.000",
        "quota": "73 GB / bulan (Promo Bundling Device 6 Bulan)",
        "time": "180 Hari (Berlaku 24 Jam)",
        "benefit": "Promo bundling device 6 bulan Rp 255.000 (harga normal Rp 666.000). Sumber: telkomsel.com/bundling.",
        "reasoning": "Merek perangkat dan tingkat pengeluaran bulanan Anda memenuhi kriteria program bundling perangkat."
    },
    "Data Booster": {
        "title": "⚡ Data Booster — Kuota Ketengan 500 MB",
        "price": "Rp 4.000",
        "quota": "0.5 GB (500 MB)",
        "time": "1 Hari (Harian)",
        "benefit": "Kuota khusus 1 aplikasi selama 1 hari (perkiraan tarif umum). Sumber: telkomsel.com/jelajah.",
        "reasoning": "Penggunaan data Anda rendah atau membutuhkan tambahan kuota harian yang paling hemat."
    },
    "Retention Offer": {
        "title": "🤝 Retention Offer — Combo SAKTI 25 GB",
        "price": "Rp 68.000",
        "quota": "25 GB (15 GB Internet + 10 GB App + 75 mnt Nelpon + 400 SMS)",
        "time": "30 Hari (Berlaku 24 Jam)",
        "benefit": "Paket lengkap retensi pelanggan dengan kuota kombinasi. Sumber: telkomsel.com/jelajah.",
        "reasoning": "Berdasarkan riwayat keluhan dan pola penggunaan, Anda layak mendapatkan penawaran loyalitas khusus."
    },
    "Top-up Promo": {
        "title": "💳 Upgrade Offer — Super Seru 65 GB (28 Hari)",
        "price": "Rp 100.000",
        "quota": "65 GB + 300 menit sesama Telkomsel",
        "time": "28 Hari (Berlaku 24 Jam)",
        "benefit": "Opsi upgrade kuota besar bernilai tinggi (outlet Rp 96.999). Sumber: telkomsel.com/promo/ssdikotamu.",
        "reasoning": "Frekuensi isi ulang dan tingkat pemakaian Anda cocok untuk upgrade ke paket berkapasitas lebih besar."
    },
    "Streaming Partner Pack": {
        "title": "🎬 Video Bundle — MAXStream 6 GB",
        "price": "Rp 15.000",
        "quota": "6 GB kuota MAXStream",
        "time": "7 Hari (Berlaku 24 Jam)",
        "benefit": "6 GB kuota MAXStream + langganan video premium 7 hari. Sumber: telkomsel.com/jelajah.",
        "reasoning": "Persentase penggunaan video Anda sesuai dengan paket hiburan dan streaming hemat."
    },
    "Roaming Pass": {
        "title": "✈️ Roaming Pass — Internet RoaMAX Western 3 GB",
        "price": "Rp 200.000",
        "quota": "3 GB Roaming Wilayah Western",
        "time": "3 Hari (Berlaku 24 Jam)",
        "benefit": "Koneksi luar negeri resmi katalog RoaMAX Jan 2026 untuk wilayah Western. Sumber: assets.telkomsel.com.",
        "reasoning": "Skor perjalanan Anda menunjukkan mobilitas tinggi antar wilayah atau luar negeri."
    },
    "Family Plan Offer": {
        "title": "👨‍👩‍👧 Family Plan — Kuota Keluarga Lite",
        "price": "Rp 150.000",
        "quota": "25 GB (20 GB Internet + 5 GB Entertainment, s.d. 6 anggota)",
        "time": "30 Hari (Berlaku 24 Jam)",
        "benefit": "Berbagi kuota bersama hingga 6 anggota keluarga. Sumber: telkomsel.com/paket/kuotakeluarga.",
        "reasoning": "Karakteristik penggunaan bulanan Anda ideal untuk pengelolaan paket kolektif keluarga."
    },
    "Voice Bundle": {
        "title": "📞 Voice Bundle — SurpriseDeal Nelpon 300 Menit",
        "price": "Rp 5.000",
        "quota": "300 Menit Telepon ke Semua Operator",
        "time": "30 Hari (Berlaku 24 Jam)",
        "benefit": "300 mnt semua operator (promo SIMPATI Jan 2026). Sumber: telkomsel.com/jelajah.",
        "reasoning": "Durasi panggilan rata-rata Anda lebih dominan dibandingkan penggunaan data seluler."
    }
}

emoji_map = {
    "General Offer": "🎁",
    "Device Upgrade Offer": "📱",
    "Data Booster": "⚡",
    "Retention Offer": "🤝",
    "Top-up Promo": "💳",
    "Streaming Partner Pack": "🎬",
    "Roaming Pass": "✈️",
    "Family Plan Offer": "👨‍👩‍👧",
    "Voice Bundle": "📞"
}


def pick_best_package(pkg_name, monthly_spend, avg_data_usage_gb, used_package_names=None):
    """
    Memilih paket dari katalog_telkomsel_indonesia_2026.csv yang harga & kuotanya
    PALING SESUAI dengan inputan user.
    Dilengkapi mekanisme anti-mismatch dua arah (under-capacity & over-priced)
    dengan batas fleksibel untuk kategori khusus (Roaming Pass) serta penalti
    rasio harga yang seimbang pada Weighted Manhattan Distance.
    """
    if used_package_names is None:
        used_package_names = set()

    base = package_details.get(pkg_name, package_details["General Offer"]).copy()
    if catalog_df.empty:
        return base, None

    target_spend = max(float(monthly_spend), 0.0)
    target_gb = max(float(avg_data_usage_gb), 0.0)

    def score_df(df_in):
        d = df_in.copy()
        d["price_diff"] = (d["harga"].astype(float) - target_spend).abs()
        d["gb_diff"] = (d["volume_kuota_gb"].astype(float) - target_gb).abs()
        if target_spend > 0:
            over_ratio = np.maximum((d["harga"].astype(float) / target_spend) - 2.0, 0.0)
        else:
            over_ratio = 0.0
        d["match_score"] = (d["price_diff"] / 10000.0) + (d["gb_diff"] / 5.0) + (over_ratio * 4.0)
        return d

    csv_target = model_to_csv_offer.get(pkg_name, pkg_name)
    subset = catalog_df[catalog_df["target_offer"] == csv_target].copy()
    fallback_used = False
    fallback_reason = ""

    if subset.empty:
        subset = catalog_df.copy()
        fallback_used = True
        fallback_reason = f"kategori {csv_target} kosong di katalog"
    else:
        subset_scored = score_df(subset)
        max_price_in_cat = float(subset_scored["harga"].max())
        min_price_in_cat = float(subset_scored["harga"].min())
        max_gb_in_cat = float(subset_scored["volume_kuota_gb"].max())

        is_under_price = (target_spend >= 100000) and (max_price_in_cat < target_spend * 0.4)
        is_under_gb = (target_gb >= 30.0) and (max_gb_in_cat < target_gb * 0.4)
        over_multiplier = 6.0 if csv_target == "Roaming Pass" else 2.5
        is_over_price = (target_spend > 0) and (min_price_in_cat > target_spend * over_multiplier)

        if is_under_price or is_under_gb or is_over_price:
            global_pool = catalog_df[~catalog_df["nama_paket"].isin(used_package_names)].copy()
            if global_pool.empty:
                global_pool = catalog_df.copy()
            subset = global_pool
            fallback_used = True
            if is_over_price:
                fallback_reason = f"harga di kategori {csv_target} terlalu tinggi dibanding budget"
            else:
                fallback_reason = f"kapasitas kategori {csv_target} kurang sesuai dengan profil"

    scored = score_df(subset)

    if target_spend <= 15000 and target_gb <= 2.0:
        chosen = scored.sort_values(by=["harga", "volume_kuota_gb"], ascending=[True, True]).iloc[0]
    else:
        non_dup = scored[~scored["nama_paket"].isin(used_package_names)]
        pool = non_dup if not non_dup.empty else scored
        chosen = pool.sort_values(by=["match_score", "price_diff", "harga"], ascending=[True, True, True]).iloc[0]

    chosen_csv_cat = str(chosen["target_offer"])
    chosen_model_cat = csv_to_model_offer.get(chosen_csv_cat, pkg_name)
    icon = emoji_map.get(chosen_model_cat, "📦")
    harga_fmt = f"Rp {int(chosen['harga']):,}".replace(",", ".")
    kuota_val = float(chosen["volume_kuota_gb"])
    kuota_str = f"{kuota_val:g} GB" if kuota_val > 0 else "Khusus Telepon / Menit"
    masa_str = f"{int(chosen['masa_aktif'])} Hari ({chosen['tipe_waktu']})"

    spend_fmt = f"Rp {int(target_spend):,}".replace(",", ".")
    if target_spend <= 15000 and target_gb <= 2.0:
        reasoning = f"Disesuaikan ke paket paling hemat dari katalog Telkomsel untuk profil penggunaan awal (pengeluaran {spend_fmt} & {target_gb:g} GB)."
    elif fallback_used:
        reasoning = f"Dialihkan ke katalog lintas-kategori karena {fallback_reason} (pengeluaran {spend_fmt} & {target_gb:g} GB)."
    else:
        reasoning = f"Sesuai kategori prediksi model ({csv_target}) dan paling mendekati pengeluaran {spend_fmt} & penggunaan {target_gb:g} GB Anda."

    return {
        "title": f"{icon} {chosen_csv_cat} — {chosen['nama_paket']}",
        "price": harga_fmt,
        "quota": kuota_str,
        "time": masa_str,
        "benefit": f"{chosen['keunggulan']} (Sumber: {chosen['sumber_data']})",
        "reasoning": reasoning
    }, str(chosen["nama_paket"])


# --- FUNGSI PREDIKSI & TAMPILKAN HASIL ---
def predict_and_display(
    plan_type, brand_device, avg_data_usage_gb, pct_video_usage,
    avg_call_duration, sms_freq, monthly_spend, topup_freq,
    travel_score, complaint_count, customer_id="BARU"
):
    if onnx_session is None:
        st.error("Model ONNX belum dimuat.")
        return

    anomalies = []
    if monthly_spend < 10000:
        anomalies.append("💰 Pengeluaran bulanan (Monthly Expenses) sangat kecil / Rp 0.")
    if avg_data_usage_gb == 0 and pct_video_usage > 0:
        anomalies.append("📊 Penggunaan data 0 GB tetapi persentase video tinggi (tidak konsisten).")

    is_ultra_low = (
        float(monthly_spend) <= 15000
        and float(avg_data_usage_gb) <= 2.0
        and float(travel_score) <= 0.2
    )

    if anomalies:
        st.warning(
            "⚠️ **Catatan Sistem (Deteksi Nilai Ekstrem/Anomali):**\n"
            + "\n".join([f"- {a}" for a in anomalies])
            + "\n\n_Sistem otomatis menyesuaikan pencocokan katalog ke paket paling kecil & terjangkau._"
        )

    safe_monthly_spend = max(float(monthly_spend), 10000.0)
    safe_data_usage = max(float(avg_data_usage_gb), 0.5)
    normalized_video_usage = float(pct_video_usage) / 100.0 if float(pct_video_usage) > 1.0 else float(pct_video_usage)

    inputs = {
        "plan_type": np.array([[str(plan_type)]], dtype=object),
        "device_brand": np.array([[str(brand_device)]], dtype=object),
        "avg_data_usage_gb": np.array([[safe_data_usage]], dtype=np.float32),
        "pct_video_usage": np.array([[normalized_video_usage]], dtype=np.float32),
        "avg_call_duration": np.array([[float(avg_call_duration)]], dtype=np.float32),
        "sms_freq": np.array([[float(sms_freq)]], dtype=np.float32),
        "monthly_spend": np.array([[safe_monthly_spend]], dtype=np.float32),
        "topup_freq": np.array([[float(topup_freq)]], dtype=np.float32),
        "travel_score": np.array([[float(travel_score)]], dtype=np.float32),
        "complaint_count": np.array([[float(complaint_count)]], dtype=np.float32),
    }

    outputs = onnx_session.run(None, inputs)
    raw_probs = outputs[1][0]

    if isinstance(raw_probs, dict):
        sorted_classes = sorted(raw_probs.items(), key=lambda x: x[1], reverse=True)
    else:
        sorted_classes = sorted([(i, prob) for i, prob in enumerate(raw_probs)], key=lambda x: x[1], reverse=True)

    ranked_list = []
    for class_key, prob in sorted_classes:
        if isinstance(class_key, str):
            p_name = class_key if class_key in package_details else "General Offer"
        else:
            p_name = labels_mapping.get(int(class_key), "General Offer")
        ranked_list.append((p_name, float(prob)))

    if is_ultra_low:
        low_priority = {"Data Booster": 0, "Voice Bundle": 1, "Streaming Partner Pack": 2, "General Offer": 3}
        ranked_list.sort(key=lambda x: (low_priority.get(x[0], 9), -x[1]))

    top_5_recommendations = ranked_list[:5]

    top1_pkg_name, top1_prob = top_5_recommendations[0]
    try:
        save_prediction(
            customer_id=customer_id,
            plan_type=plan_type,
            device_brand=brand_device,
            avg_data_usage_gb=float(avg_data_usage_gb),
            pct_video_usage=normalized_video_usage,
            avg_call_duration=avg_call_duration,
            sms_freq=sms_freq,
            monthly_spend=float(monthly_spend),
            topup_freq=topup_freq,
            travel_score=travel_score,
            complaint_count=complaint_count,
            top_recommendation=top1_pkg_name,
            confidence=top1_prob
        )
    except Exception:
        pass

    st.success("Analisis Berhasil Dilakukan!")
    st.markdown("### 🏆 Top-5 Rekomendasi Paket untuk Anda")

    used_package_names = set()
    for rank, (pkg_name, prob) in enumerate(top_5_recommendations, 1):
        details, chosen_name = pick_best_package(pkg_name, monthly_spend, avg_data_usage_gb, used_package_names)
        if chosen_name:
            used_package_names.add(chosen_name)

        badge_text = "Rekomendasi Hemat" if is_ultra_low else f"Probabilitas: {prob*100:.1f}%"

        st.markdown(f"""
            <div class="matchify-card">
                <div>
                    <span class="badge-rank">Peringkat #{rank}</span>
                    <span class="badge-score">{badge_text}</span>
                </div>
                <h3 style="margin: 12px 0px 8px 0px; color: #1F2937; font-size: 18px;">{details['title']}</h3>
                <hr style="margin: 8px 0px; border: none; border-top: 1px solid #E2E8F0;">
                <p style="margin: 4px 0px; font-size: 15px; color: #606376; font-weight: bold;">💰 Harga Resmi: {details['price']}</p>
                <p style="margin: 4px 0px; font-size: 14px; color: #4B5563;">📦 <b>Kuota / Benefit:</b> {details['quota']}</p>
                <p style="margin: 4px 0px; font-size: 14px; color: #4B5563;">⏰ <b>Masa Aktif:</b> {details['time']}</p>
                <p style="margin: 4px 0px; font-size: 14px; color: #4B5563;">✨ <b>Keunggulan:</b> {details['benefit']}</p>
                <p style="margin: 8px 0px 0px 0px; font-size: 13px; color: #6B7280; font-style: italic; background-color: #FFFFFF; padding: 8px; border-radius: 6px; border: 1px solid #E2E8F0;">💡 <b>Alasan Sistem:</b> {details['reasoning']}</p>
            </div>
        """, unsafe_allow_html=True)


# --- 4. NAVIGASI TAB ---
tab_rekomendasi, tab_katalog, tab_riwayat = st.tabs([
    "🚀 Generate Rekomendasi",
    "📋 Katalog Harga Paket",
    "📜 Riwayat Prediksi"
])

# === TAB 1: INPUT CUSTOMER ID & FORM ===
with tab_rekomendasi:
    st.markdown('<div class="section-title">GENERATE OFFER RECOMMENDATION</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### 1. Cek ID Pelanggan")
        col_id, col_btn = st.columns([3, 1])
        with col_id:
            customer_id_input = st.text_input(
                "Masukkan Customer ID:",
                placeholder="Contoh: C00001 (kosongkan atau isi ID baru jika belum terdaftar)",
                label_visibility="collapsed"
            )
        with col_btn:
            cek_id_btn = st.button("🔍 Cek ID", use_container_width=True)

    cust_id_clean = customer_id_input.strip().upper()
    user_found = False
    user_row = None

    if cust_id_clean and not customer_df.empty:
        matched = customer_df[customer_df["customer_id"] == cust_id_clean]
        if not matched.empty:
            user_found = True
            user_row = matched.iloc[0]

    if not user_found and cust_id_clean:
        try:
            conn = sqlite3.connect(DB_PATH)
            db_matched = pd.read_sql_query(
                "SELECT * FROM prediction_history WHERE customer_id = ? ORDER BY id DESC LIMIT 1",
                conn,
                params=(cust_id_clean,)
            )
            conn.close()
            if not db_matched.empty:
                matched = db_matched.rename(columns={"device_brand": "brand_device"})
                user_found = True
                user_row = matched.iloc[0]
        except Exception:
            pass

    if user_found:
        st.success(f"✅ ID Pelanggan **{cust_id_clean}** ditemukan! Data perilaku otomatis dimuat dari sistem.")
        with st.expander("Lihat Profil Data Pelanggan", expanded=True):
            st.dataframe(matched, use_container_width=True, hide_index=True)

        if st.button("🚀 Generate Top-5 Recommendations", use_container_width=True, key="btn_existing"):
            predict_and_display(
                plan_type=str(user_row.get("plan_type", "Prepaid")),
                brand_device=str(user_row.get("brand_device", "Samsung")),
                avg_data_usage_gb=float(user_row.get("avg_data_usage_gb", 5.0)),
                pct_video_usage=float(user_row.get("pct_video_usage", 0.3)),
                avg_call_duration=float(user_row.get("avg_call_duration", 10.0)),
                sms_freq=int(user_row.get("sms_freq", 10)),
                monthly_spend=float(user_row.get("monthly_spend", 100000)),
                topup_freq=int(user_row.get("topup_freq", 3)),
                travel_score=float(user_row.get("travel_score", 0.2)),
                complaint_count=int(user_row.get("complaint_count", 0)),
                customer_id=cust_id_clean
            )

        with st.expander("✏️ Ada perubahan kebiasaan? Perbarui Data Profil"):
            plan_options = ["Prepaid", "Postpaid"]
            current_plan = str(user_row.get("plan_type", "Prepaid"))
            plan_idx = plan_options.index(current_plan) if current_plan in plan_options else 0

            brand_options = ["Samsung", "Xiaomi", "Apple", "Oppo", "Vivo", "Realme", "Huawei"]
            current_brand = str(user_row.get("brand_device", "Samsung"))
            brand_idx = brand_options.index(current_brand) if current_brand in brand_options else 0

            raw_video = float(user_row.get("pct_video_usage", 0.3))
            display_video = raw_video * 100.0 if raw_video <= 1.0 else raw_video

            with st.form("update_existing_form"):
                col_u1, col_u2 = st.columns(2)
                with col_u1:
                    u_plan_type = st.selectbox("Payment Type (Prabayar/Pascabayar):", plan_options, index=plan_idx)
                    u_avg_data_usage_gb = st.number_input("Average Data Usage (GB):", min_value=0.0, value=float(user_row.get("avg_data_usage_gb", 5.0)), step=0.5)
                    u_avg_call_duration = st.number_input("Average call duration (minutes):", min_value=0.0, value=float(user_row.get("avg_call_duration", 10.0)), step=1.0)
                    u_monthly_spend = st.number_input("Monthly Expenses (Rp):", min_value=0, value=int(float(user_row.get("monthly_spend", 100000))), step=10000)
                    u_travel_score = st.number_input("Travel Score (0.0 - 1.0):", min_value=0.0, max_value=1.0, value=min(max(float(user_row.get("travel_score", 0.2)), 0.0), 1.0), step=0.01)
                with col_u2:
                    u_brand_device = st.selectbox("Device brand:", brand_options, index=brand_idx)
                    u_pct_video_usage = st.number_input("Video usage percentage (0-100):", min_value=0.0, max_value=100.0, value=min(max(display_video, 0.0), 100.0), step=1.0)
                    u_sms_freq = st.number_input("SMS Frequency:", min_value=0, value=int(user_row.get("sms_freq", 10)), step=1)
                    u_topup_freq = st.number_input("Topup Frequency:", min_value=0, value=int(user_row.get("topup_freq", 3)), step=1)
                    u_complaint_count = st.number_input("Jumlah Keluhan:", min_value=0, value=int(user_row.get("complaint_count", 0)), step=1)

                st.markdown("")
                update_submitted = st.form_submit_button("🔄 Update & Generate Rekomendasi Baru", use_container_width=True)

            if update_submitted:
                predict_and_display(
                    plan_type=u_plan_type,
                    brand_device=u_brand_device,
                    avg_data_usage_gb=u_avg_data_usage_gb,
                    pct_video_usage=u_pct_video_usage,
                    avg_call_duration=u_avg_call_duration,
                    sms_freq=u_sms_freq,
                    monthly_spend=u_monthly_spend,
                    topup_freq=u_topup_freq,
                    travel_score=u_travel_score,
                    complaint_count=u_complaint_count,
                    customer_id=cust_id_clean
                )

    else:
        if cust_id_clean:
            st.info(f"ℹ️ ID **{cust_id_clean}** belum terdaftar di sistem. Silakan lengkapi form profil di bawah ini untuk mendapatkan rekomendasi.")
        else:
            st.info("ℹ️ Masukkan **Customer ID** di atas untuk cek otomatis, atau langsung isi **Form Profil Pelanggan** di bawah ini.")

        with st.form("recommendation_form"):
            st.markdown("#### 2. Form Data Profil Pelanggan Baru")
            col1, col2 = st.columns(2)
            with col1:
                plan_type = st.selectbox("Payment Type (Prabayar/Pascabayar):", ["Prepaid", "Postpaid"])
                avg_data_usage_gb = st.number_input("Average Data Usage (GB):", min_value=0.0, value=None, step=0.5, placeholder="Contoh: 5.0")
                avg_call_duration = st.number_input("Average call duration (minutes):", min_value=0.0, value=None, step=1.0, placeholder="Contoh: 10.0")
                monthly_spend = st.number_input("Monthly Expenses (Rp):", min_value=0, value=None, step=10000, placeholder="Contoh: 100000")
                travel_score = st.number_input("Travel Score (0.0 - 1.0):", min_value=0.0, max_value=1.0, value=None, step=0.01, placeholder="Contoh: 0.28")
            with col2:
                brand_device = st.selectbox("Device brand:", ["Samsung", "Xiaomi", "Apple", "Oppo", "Vivo", "Realme", "Huawei"])
                pct_video_usage = st.number_input("Video usage percentage (0-100):", min_value=0.0, max_value=100.0, value=None, step=1.0, placeholder="Contoh: 40")
                sms_freq = st.number_input("SMS Frequency:", min_value=0, value=None, step=1, placeholder="Contoh: 15")
                topup_freq = st.number_input("Topup Frequency:", min_value=0, value=None, step=1, placeholder="Contoh: 3")
                complaint_count = st.number_input("Jumlah Keluhan:", min_value=0, value=None, step=1, placeholder="Contoh: 0")

            st.markdown("")
            submitted = st.form_submit_button("🚀 Generate Top-5 Recommendations", use_container_width=True)

        if submitted:
            if None in [avg_data_usage_gb, avg_call_duration, monthly_spend, travel_score, pct_video_usage, sms_freq, topup_freq, complaint_count]:
                st.warning("⚠️ Mohon isi semua kolom data terlebih dahulu sebelum melakukan generate rekomendasi!")
                st.stop()

            predict_and_display(
                plan_type, brand_device, avg_data_usage_gb, pct_video_usage,
                avg_call_duration, sms_freq, monthly_spend, topup_freq,
                travel_score, complaint_count,
                customer_id=cust_id_clean if cust_id_clean else "BARU"
            )

# === TAB 2: KATALOG HARGA PAKET (MENAMPILKAN PENUH 55 PAKET DARI CSV) ===
with tab_katalog:
    st.markdown('<div class="section-title">KATALOG HARGA & BENEFIT PAKET</div>', unsafe_allow_html=True)

    if not catalog_df.empty:
        kategori_list = ["Semua Kategori"] + sorted(catalog_df["target_offer"].dropna().astype(str).unique().tolist())
        pilih_kat = st.selectbox("Filter Kategori:", kategori_list)
        filtered_cat = catalog_df if pilih_kat == "Semua Kategori" else catalog_df[catalog_df["target_offer"].astype(str) == pilih_kat]
        st.caption(f"Menampilkan **{len(filtered_cat)}** dari **{len(catalog_df)}** paket resmi katalog Telkomsel 2026.")

        cols = st.columns(3)
        for idx, (_, row) in enumerate(filtered_cat.iterrows()):
            csv_cat = str(row["target_offer"])
            model_cat = csv_to_model_offer.get(csv_cat, csv_cat)
            icon = emoji_map.get(model_cat, "📦")
            harga_fmt = f"Rp {int(row['harga']):,}".replace(",", ".")
            kuota_val = float(row["volume_kuota_gb"])
            kuota_str = f"{kuota_val:g} GB" if kuota_val > 0 else "Khusus Telepon / Menit"
            masa_str = f"{int(row['masa_aktif'])} Hari ({row['tipe_waktu']})"

            with cols[idx % 3]:
                st.markdown(f"""
                    <div class="catalog-card">
                        <h4 style="color: #1F2937; margin-top: 0; font-size: 16px;">{icon} {csv_cat} — {row['nama_paket']}</h4>
                        <p style="color: #606376; font-size: 17px; font-weight: bold; margin: 6px 0;">💰 {harga_fmt}</p>
                        <p style="font-size: 13px; color: #4B5563; margin: 4px 0;">📦 <b>Kuota:</b> {kuota_str}</p>
                        <p style="font-size: 13px; color: #4B5563; margin: 4px 0;">⏰ <b>Masa Aktif:</b> {masa_str}</p>
                        <p style="font-size: 12px; color: #6B7280; margin-top: 8px;">✨ {row['keunggulan']} (Sumber: {row['sumber_data']})</p>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.info("File 'katalog_telkomsel_indonesia_2026.csv' tidak ditemukan. Menampilkan 9 paket ringkas fallback.")
        cols = st.columns(3)
        for idx, (pkg_key, info) in enumerate(package_details.items()):
            with cols[idx % 3]:
                st.markdown(f"""
                    <div class="catalog-card">
                        <h4 style="color: #1F2937; margin-top: 0; font-size: 16px;">{info['title']}</h4>
                        <p style="color: #606376; font-size: 17px; font-weight: bold; margin: 6px 0;">💰 {info['price']}</p>
                        <p style="font-size: 13px; color: #4B5563; margin: 4px 0;">📦 <b>Kuota:</b> {info['quota']}</p>
                        <p style="font-size: 13px; color: #4B5563; margin: 4px 0;">⏰ <b>Masa Aktif:</b> {info['time']}</p>
                        <p style="font-size: 12px; color: #6B7280; margin-top: 8px;">✨ {info['benefit']}</p>
                    </div>
                """, unsafe_allow_html=True)

# === TAB 3: RIWAYAT PREDIKSI (LOG SQLITE) ===
with tab_riwayat:
    st.markdown('<div class="section-title">RIWAYAT PREDIKSI (DATABASE SQLITE)</div>', unsafe_allow_html=True)
    try:
        conn = sqlite3.connect(DB_PATH)
        df_history = pd.read_sql_query("SELECT * FROM prediction_history ORDER BY id DESC", conn)
        conn.close()

        if df_history.empty:
            st.info("ℹ️ Belum ada riwayat prediksi yang tersimpan di database.")
        else:
            st.dataframe(df_history, use_container_width=True, hide_index=True)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label="📥 Download Log (CSV)",
                    data=df_history.to_csv(index=False).encode("utf-8"),
                    file_name="riwayat_prediksi_matchify.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col_dl2:
                with open(DB_PATH, "rb") as f:
                    st.download_button(
                        label="🗄️ Download Database (matchify.db)",
                        data=f,
                        file_name="matchify.db",
                        mime="application/octet-stream",
                        use_container_width=True
                    )
    except Exception as e:
        st.error(f"Gagal membaca database SQLite: {e}")

# --- 5. FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: #606376; font-size: 14px;'>Matchify © 2026 • All Rights Reserved</p>", unsafe_allow_html=True)
