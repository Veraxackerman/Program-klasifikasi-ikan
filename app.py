import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Klasifikasi Kesegaran Ikan",
    page_icon="🐟",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# =========================================================
# CSS KUSTOM (menyesuaikan tampilan pada mockup)
# =========================================================
st.markdown("""
<style>
    .main .block-container {
        max-width: 800px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Header hijau */
    .header-box {
        background-color: #1E6F5C;
        border-radius: 10px;
        padding: 28px 24px;
        text-align: center;
        margin-bottom: 20px;
    }
    .header-box h1 {
        color: #FFFFFF;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .header-box p {
        color: #E3F2EC;
        font-size: 14px;
        margin: 0;
    }

    /* Kartu informasi (gelap) */
    .info-box {
        background-color: #1B2430;
        border-radius: 10px;
        padding: 24px;
        margin-bottom: 24px;
        color: #FFFFFF;
    }
    .info-box h3 {
        color: #FFFFFF;
        margin-bottom: 10px;
    }
    .info-box p {
        color: #C7CDD6;
        font-size: 14.5px;
        line-height: 1.5;
    }
    .info-box .kategori-title {
        color: #FFFFFF;
        font-weight: 600;
        margin-top: 14px;
        margin-bottom: 8px;
    }
    .fresh-label { color: #3DDC97; font-weight: 500; }
    .notfresh-label { color: #FF6B6B; font-weight: 500; }

    /* Judul seksi */
    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #1B2430;
        margin: 10px 0 14px 0;
    }

    /* Kotak tips biru */
    .tips-box {
        background-color: #EAF2FB;
        border-radius: 8px;
        padding: 16px 18px;
        font-size: 13.5px;
        color: #2C3E50;
        margin-top: 18px;
    }
    .tips-box b { color: #1B2430; }

    /* Footer */
    .footer-text {
        text-align: center;
        color: #8A93A2;
        font-size: 12.5px;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="header-box">
    <h1>Klasifikasi Kesegaran Ikan</h1>
    <p>Menggunakan metode CNN MobileNetV2 untuk mengklasifikasikan tingkat kesegaran ikan</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# INFORMASI SISTEM
# =========================================================
st.markdown("""
<div class="info-box">
    <h3>Informasi Sistem</h3>
    <p>Aplikasi ini digunakan untuk mengklasifikasikan tingkat kesegaran ikan nila, kembung, dan tuna
    berdasarkan gambar ikan yang diunggah menggunakan arsitektur MobileNetV2.</p>
    <div class="kategori-title">Kategori Klasifikasi:</div>
    <p style="margin:0;">
        <span class="fresh-label">✅ Fresh (Segar)</span><br>
        <span class="notfresh-label">❌ Not Fresh (Tidak Segar)</span>
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# KONFIGURASI MODEL
# =========================================================
MODEL_PATH = "model/klasifikasi_ikan_mobilenetv2.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Fresh", "Not Fresh"]

# Label objek dari validator yang tetap diterima meski bukan "ikan murni"
# (mengatasi kasus ikan di atas piring / wadah saji)
ALLOWED_CONTEXT_LABELS = [
    "plate", "tray", "dish", "platter", "bowl", "cutting board",
    "ice", "market", "grocery store", "hand", "fish", "seafood"
]
VALIDATION_CONFIDENCE_THRESHOLD = 0.15


@st.cache_resource
def load_model():
    """Memuat model MobileNetV2 hasil fine-tuning."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None


@st.cache_resource
def load_validator():
    """
    Memuat MobileNetV2 (ImageNet) sebagai validator awal untuk
    memastikan gambar yang diunggah benar-benar berisi ikan.
    """
    return tf.keras.applications.MobileNetV2(weights="imagenet")


def validate_image(img: Image.Image, validator) -> tuple[bool, str]:
    """
    Memvalidasi apakah gambar yang diunggah mengandung ikan.

    Perbaikan:
    - Mengabaikan label wadah/piring saji yang umum agar ikan di atas
      piring tidak salah ditolak.
    - Menerapkan ambang batas kepercayaan (confidence threshold).
    - Default menerima gambar apabila tidak ada sinyal penolakan yang jelas.
    """
    try:
        img_resized = img.resize((224, 224))
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(
            np.expand_dims(np.array(img_resized), axis=0)
        )
        preds = validator.predict(arr, verbose=0)
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=5)[0]

        for _, label, confidence in decoded:
            label_clean = label.lower().replace("_", " ")
            if "fish" in label_clean or "seafood" in label_clean or "trout" in label_clean or "salmon" in label_clean:
                return True, "Gambar terdeteksi mengandung ikan."
            if any(allowed in label_clean for allowed in ALLOWED_CONTEXT_LABELS):
                if confidence >= VALIDATION_CONFIDENCE_THRESHOLD:
                    return True, "Gambar terdeteksi berada dalam konteks penyajian ikan."

        # Tidak ada sinyal penolakan kuat -> default menerima
        top_label, top_conf = decoded[0][1], decoded[0][2]
        if top_conf < 0.5:
            return True, "Validasi tidak yakin, gambar tetap diproses."

        return False, f"Gambar tidak terdeteksi sebagai ikan (terdeteksi: {top_label})."
    except Exception as e:
        # Jika validator gagal, tetap lanjutkan proses klasifikasi
        return True, f"Validasi dilewati karena error: {e}"


def predict_freshness(img: Image.Image, model):
    """Melakukan prediksi kesegaran ikan dari gambar."""
    img_resized = img.resize(IMG_SIZE)
    arr = np.array(img_resized)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)

    preds = model.predict(arr, verbose=0)[0]
    if len(preds) == 1:
        # output sigmoid biner
        prob_not_fresh = float(preds[0])
        prob_fresh = 1 - prob_not_fresh
        idx = 1 if prob_not_fresh >= 0.5 else 0
        probs = [prob_fresh, prob_not_fresh]
    else:
        idx = int(np.argmax(preds))
        probs = preds.tolist()

    return CLASS_NAMES[idx], probs[idx], probs


# =========================================================
# UNGGAH CITRA IKAN
# =========================================================
st.markdown('<div class="section-title">Unggah Citra Ikan</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
    help="35MB per file • JPG, PNG",
)

st.markdown("""
<div class="tips-box">
    <b>Tips:</b> Gunakan gambar ikan dengan pencahayaan yang baik, fokus yang jelas, dan latar belakang
    yang sederhana agar hasil klasifikasi lebih akurat.<br><br>
    <b>Catatan:</b> Hasil klasifikasi merupakan prediksi model berdasarkan gambar ikan yang diunggah
    dan tidak menggantikan pemeriksaan organoleptik secara langsung.
</div>
""", unsafe_allow_html=True)

# =========================================================
# PROSES & HASIL PREDIKSI
# =========================================================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    model = load_model()
    validator = load_validator()

    if model is not None:
        with st.spinner("Memvalidasi gambar..."):
            is_valid, message = validate_image(image, validator)

        if not is_valid:
            st.warning(f"⚠️ {message} Silakan unggah gambar ikan yang lebih jelas.")
        else:
            with st.spinner("Mengklasifikasikan kesegaran ikan..."):
                label, confidence, probs = predict_freshness(image, model)

            if label == "Fresh":
                st.success(f"✅ Hasil: **Fresh (Segar)** — Keyakinan {confidence * 100:.2f}%")
            else:
                st.error(f"❌ Hasil: **Not Fresh (Tidak Segar)** — Keyakinan {confidence * 100:.2f}%")

            with st.expander("Lihat detail probabilitas"):
                for cls_name, p in zip(CLASS_NAMES, probs):
                    st.write(f"{cls_name}: {p * 100:.2f}%")
                    st.progress(min(max(p, 0.0), 1.0))
    else:
        st.info("Model belum tersedia. Pastikan file model sudah ditempatkan di folder `model/`.")

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer-text">
    Sistem Klasifikasi Kesegaran Ikan MobileNetV2 • Streamlit © 2026 Astri Salwa Putri Madani
</div>
""", unsafe_allow_html=True)
