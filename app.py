# Updated Streamlit Code with Modified Step 2 and Step 3
# (Full file as requested)

import streamlit as st
import pandas as pd
import pickle
import numpy as np
import json
import os

# =========================
# LOAD MODEL (SAFE)
# =========================
try:
    model = pickle.load(open("model_rf.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    with open("feature_columns.json", "r") as f:
        feature_columns = json.load(f)
except FileNotFoundError as e:
    st.error(f"File model/scaler/feature_columns tidak ditemukan: {e}")
    model = None
    scaler = None
    feature_columns = []

# KONFIGURASI HALAMAN
st.set_page_config(page_title="BeBurn", layout="wide")

# =========================
# STYLE
# =========================
st.markdown("""
     <style>
    .stApp { background-color: #faf0e6 !important; }
    section[data-testid="stSidebar"] { background-color: #3e2723 !important; padding-top: 30px; }
    section[data-testid="stSidebar"] h1 { color: white !important; text-align:center; }
    section[data-testid="stSidebar"] [role="button"] {
        width:80%!important; text-align:center!important;
        color:#faf0e6!important; background:#5d4037!important;
        border-radius:6px!important; border:none!important;
        padding:8px 14px!important; font-weight:600!important;
        margin-left:auto!important; margin-right:auto!important;
    }
    input[type="text"], input[type="number"] {
        background:#3e2723!important; color:#faf0e6!important;
        border:1px solid #5d4037!important; border-radius:6px!important;
    }
    input::placeholder { color:#e8d6c5!important; }
    h1,h2,h3,h4,h5,h6 { color:#3e2723!important; }
    p, span, label { color:#4e342e!important; }
            
    
    </style>
""", unsafe_allow_html=True)

# =========================
# STATE
# =========================
if "page" not in st.session_state:
    st.session_state.page = "beranda"
if "step" not in st.session_state:
    st.session_state.step = 1

def set_page(p):
    st.session_state.page = p

# =========================
# MENU
# =========================
def menu():
    st.sidebar.title("Menu Navigasi")
    st.sidebar.button("Beranda", on_click=lambda: set_page("beranda"))
    st.sidebar.button("Tes Burnout", on_click=lambda: set_page("tes"))
    st.sidebar.button("Tentang BeBurn", on_click=lambda: set_page("tentang"))

# =========================
# BERANDA
# =========================
def page_beranda():
    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown("<h1 style='font-size:52px;font-weight:800;'>BeBurn</h1>", unsafe_allow_html=True)
        st.subheader("Kenali risiko burnout-mu dan ambil langkah tepat bersama BeBurn")
        st.write("Aplikasi ini membantu mengukur tingkat risiko burnout serta memberikan rekomendasi kesehatan mental.")
        if st.button("Mulai Tes Burnout 👉"):
            st.session_state.step = 1
            set_page("tes")
    with col2:
        st.image("assets/kb.jpg", use_container_width=True)

# =========================
# HALAMAN TES — MODIFIED STEP 2 & 3 ONLY
# =========================
def page_tes():
    step = st.session_state.step
    st.title("Tes Burnout — BeBurn")

    # =========================
    # STEP 1 — Data diri (unchanged)
    # =========================
    if step == 1:
        st.subheader("Step 1 — Data Diri")
        nama = st.text_input("Nama lengkap", value=st.session_state.get("nama", ""))
        usia = st.number_input("Usia", 15, 80, value=int(st.session_state.get("usia", 25)))
        gender = st.selectbox("Jenis kelamin", ["Pilih...", "Laki-laki", "Perempuan"], index=0)
        pekerjaan = st.selectbox("Jenis pekerjaan", ["Pilih...", "Hybrid", "Remote", "Freelance", "Lainnya"], index=0)

        if st.button("Lanjut ➜"):
            if nama.strip()=="" or gender=="Pilih..." or pekerjaan=="Pilih...":
                st.error("Semua data diri wajib diisi.")
            else:
                st.session_state.nama = nama
                st.session_state.usia = usia
                st.session_state.gender = gender
                st.session_state.pekerjaan = pekerjaan
                st.session_state.step = 2

    # =========================
    # MODIFIED STEP 2 — hanya fitur penting (dataset)
    # =========================
    elif step == 2:
        st.subheader("Step 2 — Kondisi Kerja & Gaya Hidup")
        st.write("Isi secara jujur agar hasil assessment lebih akurat.")

        work_hours = st.number_input("Jam kerja per minggu", 10, 100, value=40)
        sleep = st.number_input("Jam tidur per hari", 3, 12, value=7)
        physical = st.number_input("Aktivitas fisik per minggu (jam)", 0, 14, value=3)
        commute = st.number_input("Waktu perjalanan kerja (menit)", 0, 180, value=30)
        stress = st.slider("Tingkat stres (1–10)", 1, 10, 5)
        wlb = st.slider("Work-life balance (1–10)", 1, 10, 5)
        manager_support = st.slider("Dukungan atasan (1–10)", 1, 10, 5)
        job_satisfaction = st.slider("Kepuasan kerja (1–10)", 1, 10, 5)
        productivity = st.slider("Produktivitas (1–10)", 1, 10, 5)
        col1, col2 = st.columns(2)
        if col1.button("⬅ Kembali", key="kembali_step2"):
            st.session_state.step = 1
        if col2.button("Prediksi Burnout ➜", key="lanjut_step2"):
            st.session_state.work_hours = work_hours
            st.session_state.stress = stress
            st.session_state.wlb = wlb
            st.session_state.manager_support = manager_support
            st.session_state.job_satisfaction = job_satisfaction
            st.session_state.sleep = sleep
            st.session_state.physical = physical
            st.session_state.productivity = productivity
            st.session_state.commute = commute
            st.session_state.step = 3

# =========================
# STEP 3 — Perhitungan Burnout Sesuai Input Step 2
# =========================
    elif step == 3:
        st.subheader("Step 3 — Hasil Assessment")

    # Ambil data dari Step 2
    work_hours = st.session_state.work_hours
    sleep = st.session_state.sleep
    physical = st.session_state.physical
    commute = st.session_state.commute
    stress = st.session_state.stress
    wlb = st.session_state.wlb
    manager_support = st.session_state.manager_support
    job_satisfaction = st.session_state.job_satisfaction
    productivity = st.session_state.productivity

    # =========================
    # HITUNG SKOR RISIKO (0–10)
    # =========================

    # Jam kerja
    if work_hours <= 40:
        skor_work_hours = 0
    else:
        skor_work_hours = min(10, (work_hours - 40) / 3)

    # Jam tidur
    if sleep >= 7:
        skor_sleep = 0
    else:
        skor_sleep = min(10, (7 - sleep) * 2)

    # Aktivitas fisik
    if physical >= 5:
        skor_physical = 0
    else:
        skor_physical = min(10, (5 - physical) * 2)

    # Waktu perjalanan
    skor_commute = min(10, commute / 15)

    # Slider
    skor_stress = stress
    skor_wlb = 10 - wlb
    skor_manager_support = 10 - manager_support
    skor_job_satisfaction = 10 - job_satisfaction
    skor_productivity = 10 - productivity

    # =========================
    # TOTAL SKOR BURNOUT
    # =========================
    total_burnout = (
        skor_work_hours +
        skor_sleep +
        skor_physical +
        skor_commute +
        skor_stress +
        skor_wlb +
        skor_manager_support +
        skor_job_satisfaction +
        skor_productivity
    )

    # =========================
    # KATEGORI RISIKO + WARNA
    # =========================
    if total_burnout <= 20:
        kategori = "AMAN"
        warna = "#2ecc71"  # hijau
    elif total_burnout <= 35:
        kategori = "WASPADA"
        warna = "#f39c12"  # oranye
    else:
        kategori = "TINGGI"
        warna = "#e74c3c"  # merah

    # =========================
    # ANALISIS FAKTOR PENYEBAB
    # =========================
    faktor = {
        "Jam kerja yang tinggi": skor_work_hours,
        "Kurang tidur": skor_sleep,
        "Aktivitas fisik rendah": skor_physical,
        "Waktu perjalanan panjang": skor_commute,
        "Tingkat stres tinggi": skor_stress,
        "Work-life balance rendah": skor_wlb,
        "Dukungan atasan rendah": skor_manager_support,
        "Kepuasan kerja rendah": skor_job_satisfaction,
        "Produktivitas menurun": skor_productivity
    }

    # Urutkan berdasarkan skor
    faktor_risiko = sorted(faktor.items(), key=lambda x: x[1], reverse=True)

    # Ambil 3 faktor paling berpengaruh
    faktor_penyebab = faktor_risiko[:3]

    # =========================
# TAMPILKAN HASIL SKOR & KATEGORI (WARNA MUNCUL)
# =========================
    st.markdown(
    f"""
    <div style="
        width:100%;
        text-align:center;
        padding:18px;
        border-radius:12px;
        margin-top:10px;
        background-color:{warna}20;
        border:2px solid {warna};
    ">
        <h2 style="color:{warna}; font-weight:900; margin:0;">
            {kategori}
        </h2>
        <p style="font-size:20px; color:#3e2723; margin-top:8px;">
            Total Skor Burnout: <b>{total_burnout:.1f}</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


    # =========================
    # TAMPILKAN FAKTOR PENYEBAB
    # =========================
    st.markdown("### Faktor Terbesar yang Mempengaruhi Burnout")

    if faktor_penyebab[0][1] <= 1:
        st.markdown("- Tidak ada faktor signifikan yang mempengaruhi.")
    else:
        for f, nilai in faktor_penyebab:
            if nilai > 1:
                st.markdown(f"- **{f}** (skor: {nilai:.1f})")

    # =========================
    # REKOMENDASI
    # =========================
    st.markdown("### Rekomendasi")

    if kategori == "AMAN":
        rekom_list = [
            "Pertahankan keseimbangan kerja dan istirahat.",
            "Jaga kualitas tidur dan rutinitas sehat.",
            "Lanjutkan aktivitas fisik rutin."
        ]
    elif kategori == "WASPADA":
        rekom_list = [
            "Kurangi tugas yang tidak prioritas.",
            "Lakukan teknik relaksasi atau mindfulness.",
            "Diskusikan beban kerja dengan atasan."
        ]
    else:
        rekom_list = [
            "Pertimbangkan mengambil jeda istirahat.",
            "Cari dukungan emosional dari orang tepercaya.",
            "Pertimbangkan konsultasi profesional."
        ]

    for r in rekom_list:
        st.markdown(f"- {r}")

    colA, colB = st.columns(2)
    if colA.button("Ulangi Assessment"):
        st.session_state.step = 1
    if colB.button("Kembali ke Beranda"):
        set_page("beranda")
        st.session_state.step = 1



# =========================
# ABOUT PAGE
# =========================
def page_tentang():
    st.title("Tentang BeBurn")
    st.write("Platform untuk mengukur risiko burnout dan memberikan rekomendasi berbasis data.")

# =========================
# RENDER
# =========================
menu()
if st.session_state.page == "beranda": page_beranda()
elif st.session_state.page == "tes": page_tes()
elif st.session_state.page == "tentang": page_tentang()
