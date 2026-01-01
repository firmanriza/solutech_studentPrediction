import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import io
import os
from streamlit_option_menu import option_menu

# --- MAPPING GLOBAL ---
# Definisikan mapping untuk nama file model berdasarkan minggu
MODEL_PATHS = {
    "4": "best_logistic_regression_model_4.pkl",
    "8": "best_logistic_regression_model_8.pkl",
    "12": "best_logistic_regression_model_12.pkl",
}

# Definisikan mapping untuk nama file scaler berdasarkan minggu (DITAMBAHKAN)
SCALER_PATHS = {
    "4": "scaler_4.pkl",
    "8": "scaler_8.pkl",
    "12": "scaler_12.pkl",
}

# HATI-HATI: Model Anda mengharapkan 13 fitur. Kita asumsikan urutan fitur adalah:
MODEL_FEATURES = [
    "mata_kuliah_encoded", 
    "tugas_dikumpul", 
    "jumlah_quiz_diikuti",
    "partisipasi_forum_posts", 
    "partisipasi_forum_replies",
    "kehadiran_persentase", 
    "durasi_akses_lms_jam",
    "jumlah_materi_diakses", 
    "jumlah_akses_materi_mk",
    "keterlambatan_pengumpulan_tugas_rata2_hari",
    "frekuensi_login_mingguan",
    "jumlah_diskusi_dibuat",
    "tugas_telat_kumpul"
    # Fitur "tugas_tidak_dikumpul" TIDAK dimasukkan di sini agar sesuai dengan 13 fitur model
]

# Definisikan semua kolom input (Total 14 fitur aktivitas + NIM/NAMA). 
# Data ini LENGKAP akan disimpan di monitoring.
INPUT_COLUMNS = [
    "NIM", "NAMA", "tugas_dikumpul", "jumlah_quiz_diikuti",
    "partisipasi_forum_posts", "partisipasi_forum_replies",
    "kehadiran_persentase", "durasi_akses_lms_jam",
    "jumlah_materi_diakses", "jumlah_akses_materi_mk",
    "keterlambatan_pengumpulan_tugas_rata2_hari",
    "frekuensi_login_mingguan",
    "jumlah_diskusi_dibuat",
    "tugas_telat_kumpul", 
    "tugas_tidak_dikumpul"
]

MK_OPTIONS = [f'MK{i:03d}' for i in range(1, 11)]
MK_MAPPING = {name: float(i) for i, name in enumerate(MK_OPTIONS, 1)}

# --- Fungsi Encoding Mata Kuliah ---
def encode_mata_kuliah(df):
    """Mengubah kolom 'mata_kuliah' dari MKxxx menjadi nilai numerik."""
    df['mata_kuliah'] = df['mata_kuliah'].astype(str).str.upper().str.strip()
    df['mata_kuliah_encoded'] = df['mata_kuliah'].apply(lambda x: MK_MAPPING.get(x, np.nan))
    return df

# --- Fungsi Load Model dan Scaler Dinamis (DIUBAH) ---
def load_model_dynamic(periode_prediksi):
    """Memuat model dan scaler sesuai dengan periode yang dipilih."""
    model_file = MODEL_PATHS.get(periode_prediksi)
    scaler_file = SCALER_PATHS.get(periode_prediksi)
    
    if not model_file or not scaler_file:
        st.error(f"Error: Periode prediksi '{periode_prediksi}' tidak valid.")
        return None, None
        
    try:
        model = None
        scaler = None
        
        # Fungsi bantu untuk mencari file di folder 'models' relatif terhadap lokasi mk_page.py
        def find_and_load(file_name):
            # Dapatkan direktori tempat mk_page.py berada (dashboard_capstone/app)
            current_dir = os.path.dirname(os.path.abspath(__file__))
            # Dapatkan direktori parent (dashboard_capstone)
            parent_dir = os.path.dirname(current_dir)
            # Buat path ke folder models
            models_dir = os.path.join(parent_dir, 'models')
            
            full_path = os.path.join(models_dir, file_name)
            
            if os.path.exists(full_path):
                return joblib.load(full_path)
            else:
                return None

        # Load Model
        model = find_and_load(model_file)
        if model is None:
            st.error(f"Error: File model '{model_file}' untuk Minggu {periode_prediksi} tidak ditemukan. Harap pastikan file ada di folder 'models' atau root.")
            return None, None
        
        # Load Scaler
        scaler = find_and_load(scaler_file)
        if scaler is None:
            st.error(f"Error: File scaler '{scaler_file}' untuk Minggu {periode_prediksi} tidak ditemukan. Harap pastikan file ada di folder 'models' atau root.")
            return None, None
            
        # PENTING: Pengecekan jumlah fitur secara eksplisit
        expected_features = getattr(model, 'n_features_in_', len(MODEL_FEATURES))
            
        if expected_features != len(MODEL_FEATURES):
            st.error(f"Konfigurasi Model Salah! Model yang dimuat ({model_file}) mengharapkan **{expected_features}** fitur, tetapi kode **MODEL_FEATURES** menyediakan **{len(MODEL_FEATURES)}** fitur. Harap sesuaikan daftar MODEL_FEATURES.")
            return None, None
        
        if getattr(scaler, 'n_features_in_', 0) != len(MODEL_FEATURES):
            st.error(f"Konfigurasi Scaler Salah! Scaler yang dimuat ({scaler_file}) mengharapkan **{getattr(scaler, 'n_features_in_', 0)}** fitur, tetapi kode **MODEL_FEATURES** menyediakan **{len(MODEL_FEATURES)}** fitur.")
            return None, None
            
        return model, scaler # Mengembalikan model dan scaler
    except Exception as e:
        st.error(f"Error memuat model atau scaler: {e}")
        return None, None

# --- FUNGSI REKOMENDASI PERSONAL ---
def get_recommendation(pred_status, input_data):
    """Memberikan rekomendasi personal berdasarkan status dan data input."""
    # Pastikan keys diakses dengan lowercase jika input_data dari form/csv
    if pred_status == 'TIDAK LULUS':
        recoms = ["⚠️ **Tingkat Risiko Tinggi!** Anda diprediksi memiliki risiko tidak lulus. Segera lakukan perbaikan!"]
        
        # Rekomendasi spesifik berdasarkan input data yang rendah (menggunakan key dari INPUT_COLUMNS)
        if input_data.get('partisipasi_forum_posts', 0) < 3 or input_data.get('partisipasi_forum_replies', 0) < 3:
            recoms.append("Tingkatkan aktivitas forum. Targetkan minimal 3 postingan dan 3 balasan per minggu.")
        if input_data.get('kehadiran_persentase', 0) < 70:
            recoms.append("Pastikan kehadiran minimal 80% untuk mata kuliah ini.")
        # Cek tugas yang telat/tidak dikumpul (karena ini faktor risiko tinggi)
        if input_data.get('tugas_telat_kumpul', 0) > 1 or input_data.get('tugas_tidak_dikumpul', 0) > 0: 
            recoms.append("Kurangi keterlambatan dan pastikan semua tugas dikumpul tepat waktu.")
        if input_data.get('durasi_akses_lms_jam', 0) < 5:
            recoms.append("Tingkatkan durasi akses LMS Anda. Targetkan minimal 5 jam akses per minggu.")
        
        if len(recoms) == 1:
             recoms.append("Tinjau kembali semua aktivitas belajar Anda di LMS dan konsultasikan dengan dosen/mentor.")

        return "\n\n".join(recoms)
    else:
        return "✨ **Prediksi LULUS.** Pertahankan performa Anda! Tetap aktif dan disiplin dalam belajar."


# --- FUNGSI UTAMA PAGE MK ---
def mk_app(mk_code):
    st.title(f"Mata Kuliah: {mk_code}")
    st.markdown("---")
    
    # 💡 Pemilihan Periode Prediksi di Sidebar (Level MK)
    with st.sidebar:
        st.subheader("⚙️ Periode Prediksi")
        selected_week = st.radio(
            "Pilih Minggu Prediksi",
            options=["4", "8", "12"],
            index=2, # Default ke 12
            horizontal=True
        )
        st.markdown(f"Menggunakan Model: **Minggu {selected_week}**")
        st.markdown("---")

    # Load model dan scaler sesuai periode (DIUBAH)
    model, scaler = load_model_dynamic(selected_week)
    if model is None or scaler is None:
        return

    # Sidebar menu untuk fitur di dalam Mata Kuliah
    with st.sidebar:
        selected_feature = option_menu(
            menu_title=f"Menu {mk_code}",
            options=["Input Manual", "Bulk Input (CSV)", "Monitoring Data"],
            icons=["pencil-square", "cloud-upload", "bar-chart"],
            menu_icon="book",
            default_index=0,
            orientation="vertical",
        )
        st.markdown("---")


    # Ambil koefisien model
    try:
        # Ambil koefisien untuk kelas 'LULUS' (biasanya index 1)
        feature_coefficients = model.coef_[0]
    except Exception:
        feature_coefficients = np.zeros(len(MODEL_FEATURES))
        
    if 'monitoring_data' not in st.session_state:
        st.session_state['monitoring_data'] = pd.DataFrame() 

    # --- FUNGSI PREDIKSI DAN PENYIMPANAN DATA (DIUBAH) ---
    def predict_and_save(df_input, prediction_type="Manual"):
        # 1. Tambahkan kolom MK encoded
        df_input['mata_kuliah'] = mk_code
        df_processed = encode_mata_kuliah(df_input.copy())

        if df_processed.empty:
            st.error("Tidak ada data valid untuk diprediksi.")
            return None, None

        # 2. Siapkan data untuk model (13 fitur dari MODEL_FEATURES)
        df_to_predict = df_processed[MODEL_FEATURES].copy()
        
        # Konversi semua kolom yang dibutuhkan model ke tipe numerik
        for col in MODEL_FEATURES: 
             df_to_predict[col] = pd.to_numeric(df_to_predict[col], errors='coerce')
        
        # Hapus baris yang memiliki NaN setelah konversi (data kotor)
        original_indices = df_to_predict.index # Simpan index sebelum dropna
        df_to_predict.dropna(subset=MODEL_FEATURES, inplace=True) 
        
        if df_to_predict.empty:
            st.error("Semua data input tidak valid (bukan angka) dan dihapus. Tidak ada yang diprediksi.")
            return None, None
            
        # 3. Standardisasi Data (PENTING!)
        # Ambil semua kolom fitur untuk scaling termasuk 'mata_kuliah_encoded' (index 0)
        features_for_scaling = MODEL_FEATURES 
        
        # Copy df_to_predict sebelum scaling
        df_scaled = df_to_predict.copy()

        # Ambil kolom yang akan di-scale
        data_to_scale = df_scaled[features_for_scaling].values
        
        # Transformasi data menggunakan scaler yang dimuat
        scaled_values = scaler.transform(data_to_scale)
        
        # Gantikan nilai di df_scaled dengan nilai yang sudah di-scale
        df_scaled[features_for_scaling] = scaled_values
        
        # Data yang siap diprediksi (sudah termasuk mata_kuliah_encoded yang tidak di-scale)
        final_data_for_prediction = df_scaled[MODEL_FEATURES].values
        
        # 4. Jalankan Prediksi
        with st.spinner(f'Melakukan prediksi {prediction_type} minggu {selected_week}...'):
            # Prediksi menggunakan data yang sudah distandardisasi
            probabilities = model.predict_proba(final_data_for_prediction) 
            predictions = model.predict(final_data_for_prediction)

        # 5. Gabungkan Hasil ke DataFrame Asli
        df_results = df_input.loc[df_to_predict.index].copy() 
        df_results['Probabilitas Lulus (%)'] = probabilities[:, 1] * 100
        df_results['Probabilitas Tidak Lulus (%)'] = probabilities[:, 0] * 100
        df_results['Prediksi Hasil'] = np.where(predictions == 1, 'LULUS', 'TIDAK LULUS')
        df_results['Kode MK'] = mk_code
        df_results['Periode Prediksi'] = f"Minggu {selected_week}"
        df_results['Tipe Input'] = prediction_type
        
        # 6. Simpan ke Monitoring Data di Session State
        st.session_state['monitoring_data'] = pd.concat(
            [st.session_state['monitoring_data'], df_results], 
            ignore_index=True
        )
        st.success(f"Prediksi {prediction_type} Selesai! Data telah disimpan ke Monitoring.")
        
        return df_results, probabilities
    
    
    # --- 1. INPUT MANUAL (Prediksi Individu) ---
    if selected_feature == "Input Manual":
        st.subheader("1. Prediksi Individu (Input Manual)")
        st.caption(f"Menggunakan model prediksi **Minggu {selected_week}**.")

        with st.form("manual_input_form"):
            # Identitas
            st.markdown("##### 1. Identitas Mahasiswa")
            col_id_a, col_id_b = st.columns(2)
            with col_id_a:
                nim = st.text_input("NIM", value="A001")
            with col_id_b:
                nama = st.text_input("Nama", value="Budi Setiawan")
            
            # Aktivitas Akademik
            st.markdown("##### 2. Data Aktivitas Akademik")
            
            cols_input = st.columns(3)
            data = {}
            # Mengatur urutan input sesuai kolom yang diminta user
            input_mapping = {
                "tugas_dikumpul": (0, "Tugas Dikumpul", 5),
                "jumlah_quiz_diikuti": (1, "Jumlah Quiz Diikuti", 10),
                "partisipasi_forum_posts": (2, "Partisipasi Forum Posts", 5),
                "partisipasi_forum_replies": (0, "Partisipasi Forum Replies", 15),
                "kehadiran_persentase": (1, "Kehadiran Persentase (%)", 80.0),
                "durasi_akses_lms_jam": (2, "Durasi Akses LMS (Jam)", 40.0),
                "jumlah_materi_diakses": (0, "Jumlah Materi Diakses", 50),
                "jumlah_akses_materi_mk": (1, "Jumlah Akses Materi MK", 60),
                "keterlambatan_pengumpulan_tugas_rata2_hari": (2, "Rata-rata Keterlambatan Tugas (Hari)", 1.5),
                "frekuensi_login_mingguan": (0, "Frekuensi Login Mingguan", 4),
                "jumlah_diskusi_dibuat": (1, "Jumlah Diskusi Dibuat", 2),
                "tugas_telat_kumpul": (2, "Tugas Telat Kumpul", 2),
                "tugas_tidak_dikumpul": (0, "Tugas Tidak Dikumpul", 0),
            }
            
            for feature_key, (col_index, label, default_value) in input_mapping.items():
                with cols_input[col_index]:
                    key_unique = f"manual_{feature_key}_{mk_code}_{selected_week}"
                    if isinstance(default_value, float):
                        data[feature_key] = st.number_input(label, min_value=0.0, step=0.1, value=default_value, key=key_unique)
                    else:
                        data[feature_key] = st.number_input(label, min_value=0, step=1, value=default_value, key=key_unique)

            submitted = st.form_submit_button("Prediksi dan Simpan Data", type="primary")

        if submitted:
            # Siapkan DataFrame dari input manual
            input_data_df = pd.DataFrame([{
                'NIM': nim,
                'NAMA': nama,
                **data
            }])
            
            df_result, _ = predict_and_save(input_data_df, prediction_type="Manual")
            
            if df_result is not None:
                prediction = df_result['Prediksi Hasil'].iloc[0]
                prob_lulus = df_result['Probabilitas Lulus (%)'].iloc[0]
                
                # --- Output Hasil Utama ---
                st.markdown("---")
                st.subheader("🎉 Hasil Prediksi Individual")
                
                col_pred, col_prob = st.columns(2)
            
                with col_pred:
                    if prediction == 'LULUS':
                        st.metric(label="Status Prediksi Kelulusan", value="LULUS 🎉", delta_color="normal")
                    else:
                        st.metric(label="Status Prediksi Kelulusan", value="TIDAK LULUS 😔", delta_color="inverse")
                
                with col_prob:
                    st.metric(label="Probabilitas LULUS", value=f"{prob_lulus:.2f}%")
                
                # --- Rekomendasi Personal ---
                st.markdown("---")
                st.subheader("Rekomendasi Personal")
                input_data_recom = input_data_df.iloc[0].to_dict()
                recommendation_text = get_recommendation(prediction, input_data_recom)
                
                if prediction == "TIDAK LULUS":
                    st.error(recommendation_text)
                else:
                    st.success(recommendation_text)
                
                st.markdown("---")

                # Visualisasi & Interpretasi (sama seperti kode sebelumnya)
                st.subheader("Visualisasi Probabilitas Lulus")
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob_lulus,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Probabilitas Lulus"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#2ecc71"},
                        'steps': [
                            {'range': [0, 50], 'color': 'red'},
                            {'range': [50, 75], 'color': 'yellow'},
                            {'range': [75, 100], 'color': 'lightgreen'}],
                        'threshold': {
                            'line': {'color': "darkred", 'width': 4},
                            'thickness': 0.75,
                            'value': 50}}
                ))
                fig.update_layout(height=200, margin=dict(t=0, b=0))
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Analisis Pengaruh Fitur")
                feature_names_for_model = [f.replace('_encoded', '') for f in MODEL_FEATURES]

                importance_df = pd.DataFrame({
                    'Feature': feature_names_for_model,
                    'Coefficient': feature_coefficients,
                    'Absolute_Coefficient': np.abs(feature_coefficients),
                }).sort_values(by='Absolute_Coefficient', ascending=False)

                top_n = 5
                top_features = importance_df.head(top_n)

                colors = ['#2ecc71' if coef > 0 else '#e74c3c' for coef in top_features['Coefficient']]

                fig_importance = go.Figure(data=[go.Bar(
                    x=top_features['Coefficient'],
                    y=top_features['Feature'],
                    orientation='h',
                    marker_color=colors,
                    text=[f'{c:.2f}' for c in top_features['Coefficient']],
                    textposition='outside'
                )])

                fig_importance.update_layout(
                    title=f'Top {top_n} Fitur Paling Berpengaruh (Minggu {selected_week})',
                    xaxis_title="Koefisien (Positif=LULUS, Negatif=TIDAK LULUS)",
                    yaxis_autorange="reversed",
                    height=350,
                    margin=dict(l=10, r=10, t=30, b=10)
                )

                st.plotly_chart(fig_importance, use_container_width=True)


    # --- 2. BULK INPUT (Prediksi Massal) ---
    elif selected_feature == "Bulk Input (CSV)":
        st.subheader("2. Prediksi Massal (CSV)")
        st.caption(f"Menggunakan model prediksi **Minggu {selected_week}**.")

        required_columns_input_bulk = ["NIM", "NAMA", "mata_kuliah"] + [col for col in INPUT_COLUMNS if col not in ["NIM", "NAMA"]]

        st.markdown("##### Format Data yang Dibutuhkan (Kolom)")
        st.dataframe(pd.DataFrame(columns=required_columns_input_bulk).head(1), use_container_width=True)
        
        uploaded_file = st.file_uploader(
            "Pilih file CSV atau Excel",
            type=['csv', 'xlsx']
        )
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df_input = pd.read_csv(uploaded_file)
                else: 
                    df_input = pd.read_excel(uploaded_file)
                
                df_input.columns = df_input.columns.str.lower().str.strip() 
                
                # Normalisasi kolom yang dibutuhkan
                rename_dict = {}
                missing_cols = []
                for req_col in required_columns_input_bulk:
                    lower_col = req_col.lower()
                    if lower_col in df_input.columns:
                        rename_dict[lower_col] = req_col
                    else:
                        missing_cols.append(req_col)
                
                df_input.rename(columns=rename_dict, inplace=True)

                if missing_cols:
                    st.error("Kolom pada file yang diunggah tidak sesuai dengan format yang diminta. Harap cek kembali nama kolom.")
                    return
                
                df_to_process = df_input[required_columns_input_bulk].copy()
                
                df_to_process['mata_kuliah'] = df_to_process['mata_kuliah'].astype(str).str.upper().str.strip()
                if not df_to_process['mata_kuliah'].eq(mk_code).all():
                    st.warning(f"Terdapat data dengan kode Mata Kuliah yang berbeda dari {mk_code} di file Anda. Hanya data untuk {mk_code} yang akan diproses.")
                    df_to_process = df_to_process[df_to_process['mata_kuliah'] == mk_code]
                
                if df_to_process.empty:
                     st.warning(f"Tidak ada data Mata Kuliah {mk_code} yang valid dalam file Anda.")
                     return

                st.subheader("Data yang Diunggah dan Diproses (5 baris pertama)")
                st.dataframe(df_to_process.head(), use_container_width=True)
                
                if st.button(f"Jalankan Prediksi Massal (Minggu {selected_week})", type="primary"):
                    df_result, _ = predict_and_save(df_to_process.copy(), prediction_type="Bulk")
                    
                    if df_result is not None:
                        st.subheader("Tabel Hasil Prediksi")
                        st.dataframe(df_result, use_container_width=True)
                        
                        st.markdown("---")
                        st.subheader("Grafik Komposisi Prediksi")
                        df_pred_counts = df_result['Prediksi Hasil'].value_counts().reset_index()
                        df_pred_counts.columns = ['Prediksi Hasil', 'Count']
                        
                        fig_pie = px.pie(
                            df_pred_counts, 
                            values='Count', 
                            names='Prediksi Hasil', 
                            title='Persentase Prediksi Kelulusan Massal',
                            color_discrete_sequence=['#2ecc71', '#e74c3c'] 
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)

                        @st.cache_data
                        def convert_df(df):
                            df_clean = df.drop(columns=['Tipe Input', 'Kode MK', 'Periode Prediksi'], errors='ignore')
                            return df_clean.to_csv(index=False).encode('utf-8')

                        csv = convert_df(df_result)

                        st.download_button(
                            label="⬇️ Download Hasil Prediksi (CSV)",
                            data=csv,
                            file_name=f'hasil_prediksi_massal_{mk_code}_M{selected_week}.csv',
                            mime='text/csv',
                        )

            except Exception as e:
                st.error(f"Terjadi error saat memproses file. Pastikan data Anda bersih dan format kolom sudah sesuai. Error detail: {e}")

    # --- 3. MONITORING DATA ---
    elif selected_feature == "Monitoring Data":
        st.subheader("3. Monitoring Data")
        st.caption("Menampilkan data hasil prediksi yang telah diinput (Manual dan Massal).")
        
        df_all = st.session_state['monitoring_data']
        
        # Filter berdasarkan MK dan Periode yang dipilih
        df_mk_periode = df_all[(df_all['Kode MK'] == mk_code) & (df_all['Periode Prediksi'] == f"Minggu {selected_week}")].copy()
        
        if df_mk_periode.empty:
            st.info(f"Belum ada data yang diinput untuk **{mk_code}** pada periode **Minggu {selected_week}**.")
            return

        # 1. Metrik Utama
        total_data = len(df_mk_periode)
        lulus_count = df_mk_periode['Prediksi Hasil'].str.contains('LULUS').sum()
        tingkat_kelulusan = (lulus_count / total_data) * 100 if total_data > 0 else 0
        
        persentase_lulus = f"{tingkat_kelulusan:.2f}%"
        persentase_tidak_lulus = f"{100 - tingkat_kelulusan:.2f}%"
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Mahasiswa Diprediksi", total_data)
        col2.metric("Persentase Lulus", persentase_lulus)
        col3.metric("Persentase Tidak Lulus", persentase_tidak_lulus)
        
        st.markdown("---")

        # 2. Distribusi Kategori Kelulusan (Grafik)
        st.subheader("Distribusi Kategori Kelulusan")
        df_pred_counts = df_mk_periode['Prediksi Hasil'].value_counts().reset_index()
        df_pred_counts.columns = ['Prediksi Hasil', 'Count']
        
        fig_dist = px.bar(
            df_pred_counts,
            x='Prediksi Hasil',
            y='Count',
            color='Prediksi Hasil',
            title=f'Distribusi Prediksi Kelulusan {mk_code} (Minggu {selected_week})',
            color_discrete_map={'LULUS': '#2ecc71', 'TIDAK LULUS': '#e74c3c'},
            text_auto=True
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        st.markdown("---")

        # 3. Grafik Aktivitas yang Paling Berpengaruh (Mengambil Koefisien Model)
        st.subheader("Grafik Aktivitas Paling Berpengaruh")
        st.caption(f"Koefisien model yang digunakan untuk prediksi di periode ini: Minggu {selected_week}.")

        feature_names_for_model = [f.replace('_encoded', '') for f in MODEL_FEATURES]
        importance_df = pd.DataFrame({
            'Feature': feature_names_for_model,
            'Coefficient': feature_coefficients,
            'Absolute_Coefficient': np.abs(feature_coefficients),
        }).sort_values(by='Absolute_Coefficient', ascending=False)

        top_n = 5
        top_features = importance_df.head(top_n)

        colors = ['#2ecc71' if coef > 0 else '#e74c3c' for coef in top_features['Coefficient']]

        fig_importances_monitor = go.Figure(data=[go.Bar(
            x=top_features['Coefficient'],
            y=top_features['Feature'],
            orientation='h',
            marker_color=colors,
            text=[f'{c:.2f}' for c in top_features['Coefficient']],
            textposition='outside'
        )])

        fig_importances_monitor.update_layout(
            title=f'Top {top_n} Fitur Paling Berpengaruh (Minggu {selected_week})',
            xaxis_title="Koefisien (Positif=LULUS, Negatif=TIDAK LULUS)",
            yaxis_autorange="reversed",
            height=350,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_importances_monitor, use_container_width=True)
        
        st.markdown("---")
        
        # 4. Data Keseluruhan
        st.subheader("Tabel Data Keseluruhan")
        display_cols = ['NIM', 'NAMA', 'Periode Prediksi', 'Prediksi Hasil', 'Probabilitas Lulus (%)', 'Tipe Input'] + [col for col in INPUT_COLUMNS if col not in ['NIM', 'NAMA']]
        st.dataframe(df_mk_periode[display_cols], use_container_width=True)
