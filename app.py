import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Pemilah Sampah Pintar",
    page_icon="♻️",
    layout="centered"
)

st.markdown("""
    <style>
    .stApp { background-color: #f0f4f8; }
    .main-title { color: #0d47a1; text-align: center; font-weight: 800; font-size: 3rem; }
    .sub-title { color: #546e7a; text-align: center; font-size: 1.2rem; margin-bottom: 2rem; }
    div.stButton > button { width: 100%; border-radius: 12px; background-color: #1565c0; color: white; height: 3em; font-weight: bold; border: none; }
    div.stButton > button:hover { background-color: #0d47a1; transform: translateY(-2px); }
    .result-card { background-color: white; padding: 20px; border-radius: 15px; border-left: 8px solid #1565c0; box-shadow: 0 4px 12px rgba(0,0,0,0.05); margin-top: 20px; }
    .stFileUploader { border: 2px dashed #1565c0; border-radius: 15px; padding: 10px; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO('best_model_sampah.pt')

model = load_model()

with st.sidebar:
    st.markdown("<h2 style='color: #1565c0;'>ℹ️ Informasi</h2>", unsafe_allow_html=True)
    st.write("Gunakan aplikasi ini untuk membantu Anda memilah sampah.")
    st.info("Kategori: Plastik, Kaca, Kertas, Logam, dan Organik.")

st.markdown("<h1 class='main-title'>♻️ Smart Waste Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Identifikasi jenis sampah secara otomatis</p>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    image = Image.open(uploaded_file)
    
    with col1:
        st.markdown("<h4 style='text-align: center; color: #1565c0;'>Gambar Input</h4>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    
    if st.button('Mulai Proses Identifikasi'):
        with st.spinner('Sedang memproses deteksi...'):
            try:
                results = model.predict(image, conf=0.5)
                res_plotted = results[0].plot()
                
                with col2:
                    st.markdown("<h4 style='text-align: center; color: #1565c0;'>Hasil Identifikasi</h4>", unsafe_allow_html=True)
                    st.image(res_plotted, use_container_width=True)
                
                names = results[0].names
                detected_classes = [names[int(box.cls)] for box in results[0].boxes]
                
                if detected_classes:
                    st.markdown(f"""
                    <div class='result-card'>
                        <h3 style='margin-top:0; color: #1565c0;'>✅ Analisis Berhasil</h3>
                        <p style='font-size: 1.1rem;'>Jenis objek: <b>{', '.join(set(detected_classes)).upper()}</b></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning("Objek tidak dikenali.")
            except Exception as e:
                st.error("Terjadi kendala teknis.")
else:
    st.info("💡 Silakan unggah foto sampah di atas.")