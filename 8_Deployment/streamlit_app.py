"""Versi Streamlit (untuk Streamlit Community Cloud)."""
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import predict

st.set_page_config(page_title="Klasifikasi Fashion-MNIST")
st.title("Klasifikasi Fashion-MNIST")
st.write("Upload foto satu pakaian dengan background polos.")

file = st.file_uploader("Gambar pakaian", type=["png", "jpg", "jpeg", "webp"])
if file is not None:
    try:
        img = Image.open(file)
        img.load()
    except (UnidentifiedImageError, OSError):
        st.error("File tidak bisa dibaca sebagai gambar.")
        st.stop()

    probs, model_input = predict(img)
    top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]

    left, right = st.columns(2)
    left.image(img, caption="Gambar asli", width=250)
    right.image(model_input, caption="Input model (28x28)", width=250)

    st.subheader(f"Prediksi: {top3[0][0]}")
    for name, p in top3:
        st.progress(p, text=f"{name}: {p:.1%}")
