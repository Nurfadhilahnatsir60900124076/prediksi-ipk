from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi IPK Kelulusan",
    page_icon="🎓",
    layout="centered"
)

# Konstanta aplikasi
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_ipk_pipeline.pkl"

FITUR = ["IPS1", "IPS2", "IPS3"]

RENTANG_LATIH = {
    "IPS1": (2.40, 3.80),
    "IPS2": (2.60, 3.70),
    "IPS3": (2.70, 3.75)
}

# Fungsi memuat model
@st.cache_resource
def muat_model(path):
    return joblib.load(path)


# Fungsi predikat IPK
def predikat_ipk(ipk):

    if ipk <= 2.25:
        return "Kurang"

    elif ipk <= 2.75:
        return "Cukup"

    elif ipk <= 3.00:
        return "Memuaskan"

    elif ipk <= 3.50:
        return "Sangat Memuaskan"

    return "Pujian"


# Memuat model dengan error handling
try:
    model = muat_model(MODEL_PATH)

except FileNotFoundError:
    st.error(
        f"File model {MODEL_PATH} tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# Tampilan utama
st.title("Prediksi IPK Kelulusan")

st.write(
    "Masukkan IP semester 1 sampai 3 mahasiswa "
    "untuk memperoleh prediksi IPK akhir."
)

st.divider()

# Input pengguna
ipk1 = st.number_input(
    "IP Semester 1",
    0.0, 4.0, 3.0, step=0.01
)

ipk2 = st.number_input(
    "IP Semester 2",
    0.0, 4.0, 3.0, step=0.01
)

ipk3 = st.number_input(
    "IP Semester 3",
    0.0, 4.0, 3.0, step=0.01
)


# Tombol prediksi
if st.button("Prediksi IPK Akhir"):

    nilai = {
        "IPS1": ipk1,
        "IPS2": ipk2,
        "IPS3": ipk3
    }

    # Validasi input
    if all(v == 0 for v in nilai.values()):

        st.error(
            "Seluruh IP bernilai 0. "
            "Masukkan nilai IP semester yang sebenarnya."
        )

    else:

        # Mengecek rentang data latih
        luar = [
            f for f, (bawah, atas)
            in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]

        if luar:

            st.warning(
                "Nilai " + ", ".join(luar) +
                " berada di luar rentang data latih. "
                "Prediksi kurang reliable."
            )

        # Melakukan prediksi
        try:

            data = pd.DataFrame(
                [nilai],
                columns=FITUR
            )

            hasil = float(
                model.predict(data)[0]
            )

        except Exception as e:

            st.error(
                f"Prediksi gagal dilakukan: {e}"
            )

        else:

            # Membatasi hasil IPK
            hasil = min(
                max(hasil, 0.0),
                4.0
            )

            # Menampilkan hasil
            st.subheader("Hasil Prediksi")

            st.metric(
                "Prediksi IPK Akhir",
                f"{hasil:.2f}"
            )

            st.success(
                f"Predikat Kelulusan: {predikat_ipk(hasil)}"
            )

            # Membuat visualisasi
            grafik = pd.DataFrame(
                {
                    "Nilai": [
                        ipk1,
                        ipk2,
                        ipk3,
                        hasil
                    ]
                },
                index=[
                    "IP Semester 1",
                    "IP Semester 2",
                    "IP Semester 3",
                    "Prediksi IPK"
                ]
            )

            st.subheader("Grafik Perbandingan IPK")

            st.bar_chart(grafik)

            st.caption(
                "Hasil merupakan estimasi model "
                "berdasarkan pola data pelatihan."
            )
