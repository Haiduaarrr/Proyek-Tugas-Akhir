import streamlit as st # type: ignore
from ultralytics import YOLO, RTDETR # type: ignore
import os


# KONFIGURASI DASHBOARD

st.set_page_config(page_title="Deteksi Burung Kicau", page_icon="🐦")

# Sidebar untuk navigasi
st.sidebar.title("Dashboard Deteksi Burung Kicau")
page = st.sidebar.radio("Pilih Halaman:", ["Hasil Training", "Deteksi Gambar"])

# Pilihan 4 Arsitektur Utama
model_choice = st.sidebar.selectbox(
    "Pilih Model (100 Epoch):",
    ["YOLOv8s", "YOLOv11s", "YOLOv12s", "RT-DETR-l"]
)


# DEFINISI PATH LOKAL & METRIK FINAL

# Path merujuk langsung ke folder ekstraksi ZIP di komputermu
paths = {
    "YOLOv8s": r"D:\Belajar coding\Python\Notebook ipynb\Tugas Akhir\Result Training untuk revisi\YOLOv8s_Kaggle_v3_Results\YOLOv8s_Kaggle_v3",
    "YOLOv11s": r"D:\Belajar coding\Python\Notebook ipynb\Tugas Akhir\Result Training untuk revisi\YOLOv11s_Kaggle_v3_Results\YOLOv11s_Kaggle_v3",
    "YOLOv12s": r"D:\Belajar coding\Python\Notebook ipynb\Tugas Akhir\Result Training untuk revisi\YOLOv12s_Kaggle_v3_Results\YOLOv12s_Kaggle_v3",
    "RT-DETR-l": r"D:\Belajar coding\Python\Notebook ipynb\Tugas Akhir\Result Training untuk revisi\Hasil_RT_DETR_A100"
}

# Inisialisasi variabel kosong
model = None
metrics = {}
results_img = ""

# Load model dan metrik sesuai pilihan dari sidebar
if model_choice == "YOLOv8s":
    model = YOLO(os.path.join(paths["YOLOv8s"], "weights", "best.pt"))
    # Menggunakan metrik hasil Data Uji (Testing Set) sesuai Tabel 4.1
    metrics = {"Precision": 0.9450, "Recall": 0.9350, "mAP@50": 0.9650, "mAP@50-95": 0.7040}
    results_img = os.path.join(paths["YOLOv8s"], "resultsmetricv8.png")
    
elif model_choice == "YOLOv11s":
    model = YOLO(os.path.join(paths["YOLOv11s"], "weights", "best.pt"))
    # Menggunakan metrik hasil Data Uji (Testing Set) sesuai Tabel 4.1
    metrics = {"Precision": 0.9420, "Recall": 0.9280, "mAP@50": 0.9590, "mAP@50-95": 0.6950}
    results_img = os.path.join(paths["YOLOv11s"], "resultsmetricv11.png")
    
elif model_choice == "YOLOv12s":
    model = YOLO(os.path.join(paths["YOLOv12s"], "weights", "best.pt"))
    # Menggunakan metrik hasil Data Uji (Testing Set) sesuai Tabel 4.1
    metrics = {"Precision": 0.9380, "Recall": 0.9480, "mAP@50": 0.9650, "mAP@50-95": 0.7070}
    results_img = os.path.join(paths["YOLOv12s"], "resultsmetricv12.png")
    
elif model_choice == "RT-DETR-l":
    model = RTDETR(os.path.join(paths["RT-DETR-l"], "weights", "best.pt"))
    # Menggunakan metrik hasil Data Uji (Testing Set) sesuai Tabel 4.1
    metrics = {"Precision": 0.8490, "Recall": 0.7670, "mAP@50": 0.8610, "mAP@50-95": 0.5240}
    results_img = os.path.join(paths["RT-DETR-l"], "resultsmetricrt-detr.png")

# PAGE 1: HASIL TRAINING
if page == "Hasil Training":
    st.title(f"📊 Hasil Training {model_choice}")

    # Tampilkan metrik evaluasi dalam format kolom agar rapi
    st.subheader("Metrik Pengujian Keseluruhan (Testing Set)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", metrics["Precision"])
    col2.metric("Recall", metrics["Recall"])
    col3.metric("mAP@50", metrics["mAP@50"])
    col4.metric("mAP@50-95", metrics["mAP@50-95"])

    # Tampilkan grafik hasil training bawaan
    st.subheader("Grafik Perjalanan Training")
    if os.path.exists(results_img):
        st.image(results_img, caption=f"Training Metrics - {model_choice}", use_container_width=True)
    else:
        st.error(f"File gambar tidak ditemukan di path: {results_img}")

# PAGE 2: DETEKSI GAMBAR
elif page == "Deteksi Gambar":
    st.title(f"🖼️ Uji Coba Deteksi dengan {model_choice}")
    st.write("Silakan unggah gambar burung dari gantangan untuk melihat performa deteksi model.")

    # Upload gambar
    uploaded_file = st.file_uploader("Upload gambar burung (jpg/png/jpeg):", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        # Simpan sementara
        img_path = "temp_predict.jpg"
        with open(img_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Tombol untuk memicu prediksi (agar tidak otomatis berjalan dan memberatkan)
        if st.button("Mulai Deteksi 🚀"):
            with st.spinner(f"Sedang memproses dengan {model_choice}..."):
                # Prediksi menggunakan gpu (device=0) 
                results = model.predict(source=img_path, save=False, conf=0.5, device=0)

                # Mengambil waktu inferensi (dalam milidetik) dari hasil Ultralytics
                inference_time_ms = results[0].speed['inference']
                # Menghitung estimasi Frame per Second (FPS)
                fps = 1000.0 / inference_time_ms if inference_time_ms > 0 else 0

                # Tampilkan hasil visualisasi dengan bounding box
                for r in results:
                    st.image(r.plot(), caption="Hasil Deteksi Model", use_container_width=True)


                # TAMPILAN METRIK KECEPATAN DI DASHBOARD
                st.subheader("⚡ Performa Kecepatan (*Inference*)")
                st.info(f"⏱️ **Waktu Inferensi:** {inference_time_ms:.2f} ms | 🚀 **Estimasi Kecepatan:** ~{fps:.0f} FPS")

                # Tampilkan akurasi (confidence score)
                st.subheader("📈 Rincian Objek Terdeteksi")
                
                # Cek jika ada objek yang terdeteksi
                if len(results[0].boxes) == 0:
                    st.warning("Tidak ada burung yang terdeteksi dengan tingkat kepercayaan di atas 50%.")
                else:
                    for r in results:
                        for box in r.boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])
                            st.success(f"📌 **Spesies:** {model.names[cls]} | **Confidence:** {conf*100:.1f}%")