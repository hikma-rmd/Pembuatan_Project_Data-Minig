import streamlit as st
import Orange
import pickle

st.title("💻 Prediksi Kategori Laptop (KNN Model dari Orange)")
st.write("Masukkan spesifikasi laptop untuk memprediksi kategori: **Tingkat Atas**, **Menengah**, atau **Bawah**")

# 1️⃣ Load model
try:
    with open("knn_model.pkcls", "rb") as f:
        model = pickle.load(f)
    st.success("✅ Model berhasil dimuat.")
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# 2️⃣ Ambil domain dari model
domain = model.domain
st.write("**Fitur yang digunakan untuk prediksi:**", [v.name for v in domain.attributes])

# 3️⃣ Input data dari pengguna
processor_speed = st.number_input("Kecepatan Prosesor (GHz)", 1.0, 6.0, 2.5)
ram = st.number_input("RAM (GB)", 2, 64, 8)
storage = st.number_input("Kapasitas Storage (GB)", 128, 4096, 512)
screen_size = st.number_input("Ukuran Layar (inci)", 10.0, 18.0, 14.0)
weight = st.number_input("Berat Laptop (kg)", 0.5, 5.0, 1.5)
price = st.number_input("Harga Laptop (juta rupiah)", 3.0, 60.0, 10.0)

# (Brand tidak digunakan karena hanya meta, bukan fitur model)
brand = st.selectbox("Merek Laptop (tidak memengaruhi hasil prediksi)", ["Acer", "Asus", "Dell", "HP", "Lenovo"])

# 4️⃣ Bentuk data input sesuai domain (6 fitur numerik)
input_data = [[processor_speed, ram, storage, screen_size, weight, price]]

try:
    orange_table = Orange.data.Table(domain, input_data)
except Exception as e:
    st.error(f"Gagal mengonversi data ke format Orange: {e}")
    st.stop()

# 5️⃣ Prediksi kategori laptop
if st.button("🔮 Prediksi"):
    try:
        prediction = model(orange_table)
        pred_index = int(prediction[0])
        pred_label = domain.class_var.values[pred_index]
        st.success(f"🏆 Hasil Prediksi: **{pred_label}**")
    except Exception as e:
        st.error(f"Gagal melakukan prediksi: {e}")
