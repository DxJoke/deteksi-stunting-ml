import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Load model & data
lr_model = joblib.load('lr_model.pkl')
nb_model = joblib.load('nb_model.pkl')
scaler = joblib.load('scaler.pkl')
le_gender = joblib.load('le_gender.pkl')

status_order = ['severely stunted', 'stunted', 'normal', 'tinggi']
colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']

st.set_page_config(page_title="Deteksi Status Gizi Balita", page_icon="👶", layout="wide")
st.title("👶 Deteksi Dini Status Gizi Balita")
st.markdown("Mendeteksi status gizi balita menggunakan **Model dengan Akurasi Tertinggi**.")

col_input, col_result = st.columns([1, 2])

with col_input:
    st.subheader("Data Balita")
    umur = st.number_input("Umur (Bulan)", min_value=0, max_value=60, value=24, step=1)
    jk = st.selectbox("Jenis Kelamin", ['laki-laki', 'perempuan'])
    tb = st.number_input("Tinggi Badan (cm)", min_value=10.0, max_value=130.0, value=80.0, step=0.5)
    btn_pred = st.button("Prediksi Status Gizi", use_container_width=True)

if btn_pred:
    with col_result:
        st.subheader("Hasil Prediksi")
        # Preprocessing
        jk_enc = le_gender.transform([jk])[0]
        X_input = np.array([[umur, jk_enc, tb]])
        X_scaled = scaler.transform(X_input)

        # Gunakan Logistic Regression karena akurasinya paling tinggi
        pred_lr = lr_model.predict(X_scaled)[0]
        probs_lr = lr_model.predict_proba(X_scaled)[0]
        status_hasil = status_order[pred_lr]

        # Menghitung posisi jarum agar DIJAMIN tidak keluar dari kotak status utamanya
        # Kita bandingkan tarikan dari probabilitas kelas di sebelah kiri dan kanan kotak utama
        prob_left = probs_lr[pred_lr - 1] if pred_lr > 0 else 0.0
        prob_right = probs_lr[pred_lr + 1] if pred_lr < 3 else 0.0

        # Bergeser maksimal 0.45 (agar tidak menyentuh batas kotak 0.5)
        offset = prob_right - prob_left
        continuous_score = pred_lr + (offset * 0.45)

        # 1. VISUALISASI RANGE STATUS GIZI (SPEKTRUM KONTINU)
        st.markdown("#### Peta Spektrum Status Gizi Anak")
        fig, ax = plt.subplots(figsize=(10, 2.5))

        # Buat 4 kotak spektrum warna
        labels_id = ['Sangat Pendek\n(Severely Stunted)', 'Pendek\n(Stunted)', 'Normal', 'Tinggi']
        for i in range(4):
            rect = patches.Rectangle((i - 0.5, 0), 1, 1, linewidth=0, facecolor=colors[i], alpha=0.4)
            ax.add_patch(rect)
            if i < 3:
                ax.axvline(i + 0.5, color='white', linewidth=3)

            ax.text(i, 0.25, labels_id[i], ha='center', va='center', color='black', fontsize=10)

            if i == pred_lr:
                rect_hl = patches.Rectangle((i - 0.5, 0), 1, 1, linewidth=3, edgecolor='black', facecolor='none')
                ax.add_patch(rect_hl)

        # Gambar titik indikator jarum 
        ax.plot(continuous_score, 0.7, marker='v', color='black', markersize=24, markeredgecolor='white', markeredgewidth=2)
        ax.axvline(continuous_score, color='black', linestyle='--', linewidth=2.5, ymin=0, ymax=0.7)

        ax.text(continuous_score, 0.9, "Posisi Anak", ha='center', va='center', 
                color='black', fontweight='bold', fontsize=12, 
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='black', boxstyle='round,pad=0.3'))

        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0, 1.2)
        ax.axis('off')
        st.pyplot(fig)

        # 2. REKOMENDASI MEDIS
        if status_hasil == 'severely stunted':
            st.error(f"### 🚨 Status Utama: SEVERELY STUNTED (Sangat Pendek)")
            st.markdown("**Rekomendasi Penanganan Medis Cepat:**\n1. **Segera konsultasi ke Dokter Spesialis Anak (DSA)** atau puskesmas terdekat.\n2. Berikan intervensi gizi tinggi protein hewani (telur, ikan, daging).\n3. Evaluasi kemungkinan penyakit infeksi berulang.")
        elif status_hasil == 'stunted':
            st.warning(f"### ⚠️ Status Utama: STUNTED (Pendek)")
            st.markdown("**Rekomendasi Pencegahan Tambahan:**\n1. Perbaiki kualitas Makanan Pendamping ASI (MPASI).\n2. Berikan 1 butir telur setiap hari.\n3. Konsultasi ke posyandu untuk suplemen gizi tambahan.")
        elif status_hasil == 'normal':
            st.success(f"### ✅ Status Utama: NORMAL")
            st.markdown("**Rekomendasi Pemeliharaan:**\n1. Pertahankan pola makan bergizi seimbang.\n2. Pantau berat dan tinggi badan bulanan di Posyandu.")
        else:
            st.info(f"### 📈 Status Utama: TINGGI")
            st.markdown("**Rekomendasi:**\n1. Pertumbuhan linier sangat baik. Lanjutkan pola asuh gizi yang ada.\n2. Pastikan berat badan juga proporsional dengan tinggi badan.")
