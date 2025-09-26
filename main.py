import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# =============================================================================
# Konfigurasi Halaman Web
# =============================================================================
# Mengatur judul tab, ikon, dan layout halaman. Harus menjadi perintah pertama Streamlit.
st.set_page_config(
    page_title="Cek Jantung Sehat",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# =============================================================================
# Fungsi Model (Sama seperti sebelumnya, tidak perlu diubah)
# =============================================================================
@st.cache_data
def train_model():
    df = pd.read_csv('heart.csv')
    df_processed = df.copy()
    encoders = {}
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        encoders[col] = le
    X = df_processed.drop('HeartDisease', axis=1)
    y = df_processed['HeartDisease']
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    return model, encoders, df

try:
    model, encoders, df_original = train_model()
except FileNotFoundError:
    st.error("File 'heart.csv' tidak ditemukan. Pastikan file tersebut ada di folder yang sama.")
    st.stop()

# =============================================================================
# UI APLIKASI WEB DENGAN STREAMLIT
# =============================================================================

# --- HEADER ---
st.title("Cek Kesehatan Jantung Anda ❤️")
st.markdown("Gunakan aplikasi ini untuk mendapatkan prediksi awal mengenai kesehatan jantung Anda. Cukup masukkan data medis yang relevan di sidebar kiri.")
st.image("https://d1v11b02d41g16.cloudfront.net/wp-content/uploads/2021/11/HERO-iStock-1311977796-cardiology.jpg", caption="Jaga selalu kesehatan jantung kita!")

# --- SIDEBAR INPUT ---
st.sidebar.header('📝 Masukkan Data Anda:')

def user_input_features():
    sex_options = df_original['Sex'].unique()
    chest_pain_options = df_original['ChestPainType'].unique()
    resting_ecg_options = df_original['RestingECG'].unique()
    exercise_angina_options = df_original['ExerciseAngina'].unique()
    st_slope_options = df_original['ST_Slope'].unique()

    age = st.sidebar.slider('Usia', 1, 100, 50)
    sex = st.sidebar.selectbox('Jenis Kelamin', sex_options)
    chest_pain = st.sidebar.selectbox('Tipe Nyeri Dada', chest_pain_options)
    resting_bp = st.sidebar.slider('Tekanan Darah Istirahat (mm Hg)', 50, 250, 120)
    cholesterol = st.sidebar.slider('Kolesterol (mm/dl)', 0, 600, 200)
    fasting_bs = st.sidebar.selectbox('Gula Darah Puasa > 120 mg/dl', [0, 1], format_func=lambda x: 'Ya' if x == 1 else 'Tidak')
    resting_ecg = st.sidebar.selectbox('Hasil EKG Istirahat', resting_ecg_options)
    max_hr = st.sidebar.slider('Detak Jantung Maksimum', 60, 220, 150)
    exercise_angina = st.sidebar.selectbox('Angina Akibat Latihan', exercise_angina_options, format_func=lambda x: 'Ya' if x == 'Y' else 'Tidak')
    oldpeak = st.sidebar.slider('Oldpeak (ST Depression)', 0.0, 10.0, 1.0, 0.1)
    st_slope = st.sidebar.selectbox('Kemiringan Segmen ST', st_slope_options)

    data = {
        'Age': age, 'Sex': sex, 'ChestPainType': chest_pain, 'RestingBP': resting_bp,
        'Cholesterol': cholesterol, 'FastingBS': fasting_bs, 'RestingECG': resting_ecg,
        'MaxHR': max_hr, 'ExerciseAngina': exercise_angina, 'Oldpeak': oldpeak, 'ST_Slope': st_slope
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# --- Tombol Prediksi ---
# Membuat tombol lebih besar dan di tengah
st.markdown("---") # Garis pemisah
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button('Cek Hasil Prediksi Anda', use_container_width=True, type="primary")
st.markdown("---")

# --- HASIL PREDIKSI ---
if predict_button:
    input_df_encoded = input_df.copy()
    for col in encoders:
        le = encoders[col]
        input_df_encoded[col] = le.transform(input_df_encoded[col])

    prediction = model.predict(input_df_encoded)
    prediction_proba = model.predict_proba(input_df_encoded)

    st.header("🩺 Hasil Pemeriksaan Anda:")

    if prediction[0] == 1:
        st.error(
            "**Hasil: Terindikasi Penyakit Jantung**",
            icon="💔"
        )
        st.write("Berdasarkan data yang dimasukkan, model memprediksi adanya indikasi penyakit jantung. Disarankan untuk segera berkonsultasi dengan dokter untuk pemeriksaan lebih lanjut.")
    else:
        st.success(
            "**Hasil: Tidak Terindikasi Penyakit Jantung**",
            icon="✅"
        )
        st.write("Berdasarkan data yang dimasukkan, model tidak menemukan indikasi penyakit jantung. Tetap jaga pola hidup sehat!")

    st.subheader('Detail Probabilitas:')
    prob_col1, prob_col2 = st.columns(2)
    with prob_col1:
        st.metric(label="Probabilitas Sehat", value=f"{prediction_proba[0][0]*100:.2f}%")
    with prob_col2:
        st.metric(label="Probabilitas Penyakit Jantung", value=f"{prediction_proba[0][1]*100:.2f}%")

    # Menampilkan ringkasan data yang diinput
    with st.expander("Lihat Ringkasan Data yang Anda Masukkan"):
        st.write(input_df)