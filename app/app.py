# app.py

import streamlit as st
from streamlit_option_menu import option_menu
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database import get_user, check_password, add_user, get_dosen_assignments, get_all_dosen, update_dosen_approval, add_dosen_assignment, get_all_assignments_for_dosen, delete_dosen_assignment, search_students, get_students_by_class

st.set_page_config(
    page_title="Dashboard Prediksi Kelulusan",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
section[data-testid="stSidebar"] {
    min-width: 260px !important;
    max-width: 260px !important;
    transform: translateX(0px) !important;
}
button[kind="header"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def load_model_and_scaler(week):
    # Models are in the parent directory (root) relative to app/
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', f'best_logistic_regression_model_week_{week}.pkl')
    scaler_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', f'scaler_week_{week}.pkl')

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except FileNotFoundError:
        st.error(f"Error: Model or scaler for Week {week} not found. Please ensure {model_path} and {scaler_path} exist.")
        return None, None

def predict_label(prediction_score):
    if prediction_score == 0:
        return "Fail"
    elif prediction_score == 1:
        return "Pass"
    else:
        return "Unknown"

def get_max_limits(selected_week):
    max_tugas_quiz = selected_week
    max_akses = selected_week * 10
    return max_tugas_quiz, max_akses

def save_history(data):
    history_file = 'data/history.csv'
    os.makedirs(os.path.dirname(history_file), exist_ok=True)  # Ensure data directory exists
    df_history = pd.DataFrame([data])
    if os.path.exists(history_file):
        existing_df = pd.read_csv(history_file)
        df_history = pd.concat([existing_df, df_history], ignore_index=True)
    df_history.to_csv(history_file, index=False)

# --- Page Functions ---
def individual_prediction_page(selected_week, selected_mk, available_features, user_id=None, assigned_classes=None):
    st.header(f"Prediksi Individu (Week {selected_week})")

    # Function to reset form inputs
    def reset_form():
        # Clear student selection
        if 'selected_student_name' in st.session_state:
            del st.session_state['selected_student_name']
        if 'selected_student_nim' in st.session_state:
            del st.session_state['selected_student_nim']

        # Clear form inputs by setting them to default values
        for feature in available_features:
            key = f"{feature}_ind"
            if key in st.session_state:
                del st.session_state[key]

        # Clear search inputs
        if 'search_name_ind' in st.session_state:
            del st.session_state['search_name_ind']
        if 'select_student_ind' in st.session_state:
            del st.session_state['select_student_ind']

    # Student search section
    if assigned_classes:
        st.subheader("Cari Mahasiswa (Opsional)")

        # Select class first
        selected_class = st.selectbox("Pilih Kelas", assigned_classes, key="select_class_ind")

        if selected_class:
            # Search by name within selected class
            search_name = st.text_input("Cari berdasarkan Nama", key="search_name_ind")

            # Get students for the selected class
            all_students = get_students_by_class(selected_class)

            if all_students:
                # Filter students based on search
                if search_name:
                    students = [s for s in all_students if search_name.lower() in s['name'].lower()]
                else:
                    students = all_students

                if students:
                    # Create dropdown for student selection
                    student_options = ["Pilih Mahasiswa"] + [f"{student['name']} - {student['nim']}" for student in students]
                    selected_student_display = st.selectbox("Pilih Mahasiswa", student_options, key="select_student_ind")

                    if selected_student_display != "Pilih Mahasiswa":
                        # Find the selected student
                        selected_student = next((s for s in students if f"{s['name']} - {s['nim']}" == selected_student_display), None)
                        if selected_student:
                            st.session_state['selected_student_name'] = selected_student['name']
                            st.session_state['selected_student_nim'] = selected_student['nim']
                            st.success(f"Mahasiswa {selected_student['name']} dipilih!")
                else:
                    st.info("Tidak ada mahasiswa yang ditemukan dengan nama tersebut di kelas ini.")
            else:
                st.info("Tidak ada mahasiswa di kelas ini.")

    st.subheader("Form Data Diri Mahasiswa")
    col1, col2 = st.columns(2)
    with col1:
        default_name = st.session_state.get('selected_student_name', '')
        student_name = st.text_input("Nama Mahasiswa", value=default_name, key="student_name_ind")
    with col2:
        default_nim = st.session_state.get('selected_student_nim', '')
        student_nim = st.text_input("NIM", value=default_nim, key="student_nim_ind")

    st.subheader(f"Input Aktivitas LMS (Week {selected_week})")
    max_tugas_quiz = selected_week
    max_partisipasi_forum = selected_week * 10
    max_akses = selected_week * 10
    max_keterlambatan = 10.0 # days

    # Split features into two columns for better layout
    col1_features = available_features[:7]  # First 7 features
    col2_features = available_features[7:]  # Last 6 features

    feature_inputs = {}
    col1, col2 = st.columns(2)

    with col1:
        for feature in col1_features:
            if feature in ["tugas_dikumpul", "tugas_telat_kumpul", "tugas_tidak_dikumpul", "jumlah_quiz_diikuti"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_tugas_quiz, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature in ["partisipasi_forum_posts", "partisipasi_forum_replies", "jumlah_diskusi_dibuat"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_partisipasi_forum, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature == "kehadiran_persentase":
                feature_inputs[feature] = st.slider(f"{feature.replace('_',' ').title()}", min_value=0, max_value=100, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature in ["durasi_akses_lms_jam", "jumlah_materi_diakses", "jumlah_akses_materi_mk", "frekuensi_login_mingguan"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_akses, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature == "keterlambatan_pengumpulan_tugas_rata2_hari":
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0.0, max_value=max_keterlambatan, value=st.session_state.get(f"{feature}_ind", 0.0), step=0.1, key=f"{feature}_ind")
            else:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")

    with col2:
        for feature in col2_features:
            if feature in ["tugas_dikumpul", "tugas_telat_kumpul", "tugas_tidak_dikumpul", "jumlah_quiz_diikuti"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_tugas_quiz, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature in ["partisipasi_forum_posts", "partisipasi_forum_replies", "jumlah_diskusi_dibuat"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_partisipasi_forum, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature == "kehadiran_persentase":
                feature_inputs[feature] = st.slider(f"{feature.replace('_',' ').title()}", min_value=0, max_value=100, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature in ["durasi_akses_lms_jam", "jumlah_materi_diakses", "jumlah_akses_materi_mk", "frekuensi_login_mingguan"]:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, max_value=max_akses, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")
            elif feature == "keterlambatan_pengumpulan_tugas_rata2_hari":
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0.0, max_value=max_keterlambatan, value=st.session_state.get(f"{feature}_ind", 0.0), step=0.1, key=f"{feature}_ind")
            else:
                feature_inputs[feature] = st.number_input(f"{feature.replace('_',' ').title()}", min_value=0, value=st.session_state.get(f"{feature}_ind", 0), key=f"{feature}_ind")

    if 'individual_prediction_result' not in st.session_state:
        st.session_state['individual_prediction_result'] = None
    if 'individual_prediction_history_data' not in st.session_state:
        st.session_state['individual_prediction_history_data'] = None

    if st.button("Prediksi", key="predict_ind_button"):
        model, scaler = load_model_and_scaler(selected_week)
        if model and scaler:
            input_df = pd.DataFrame([feature_inputs])
            # Reorder columns to match scaler feature names
            input_df = input_df[scaler.feature_names_in_]
            scaled_input = scaler.transform(input_df)
            prediction = model.predict(scaled_input)[0]
            prediction_proba = model.predict_proba(scaled_input).max() # Get the highest probability
            prediction_label = predict_label(prediction)

            st.session_state['individual_prediction_result'] = (prediction_label, prediction_proba)
            st.session_state['individual_prediction_history_data'] = {
                "Nama": student_name,
                "NIM": student_nim,
                "Mata Kuliah": selected_mk,
                "Minggu": selected_week,
                "Prediksi": prediction_label,
                "Probabilitas Prediksi": f"{prediction_proba:.2f}",
                "Model Versi": f"Week {selected_week}",
                "Tanggal": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **feature_inputs
            }

            # Reset form after prediction
            reset_form()

    if st.session_state['individual_prediction_result'] is not None:
        prediction_label, prediction_proba = st.session_state['individual_prediction_result']

        color = "green"
        if prediction_label == "Fail":
            color = "red"
        elif prediction_label == "Withdrawn":
            color = "grey"
        elif prediction_label == "Pass":
            color = "blue"

        st.markdown(f"### Hasil Prediksi: <span style='color:{color}'>{prediction_label}</span>", unsafe_allow_html=True)
        st.info(f"Probabilitas Prediksi: {prediction_proba:.2f}")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Simpan ke Monitoring", key="save_ind_button"):
                save_history(st.session_state['individual_prediction_history_data'])
                st.success("Data berhasil disimpan ke Monitoring!")
                reset_form()
                st.session_state['individual_prediction_result'] = None
                st.session_state['individual_prediction_history_data'] = None
                st.rerun()
        with col2:
            if st.button("Tutup Hasil", key="close_result_button"):
                reset_form()
                st.session_state['individual_prediction_result'] = None
                st.session_state['individual_prediction_history_data'] = None
                st.rerun()

def bulk_prediction_page(selected_week, available_features, selected_mk=None, user_id=None, assigned_classes=None):
    if user_id and assigned_classes:
        # Dosen mode: Generate template from selected class
        st.header(f"Prediksi Massal (Week {selected_week})")

        st.subheader("📋 Instruksi")
        st.markdown("""
        **Pilih kelas untuk memuat data mahasiswa terdaftar, lalu isi aktivitas LMS untuk setiap mahasiswa.**

        **Kolom yang akan diisi:**
        - **Aktivitas LMS**: Isi nilai untuk setiap fitur berdasarkan data mahasiswa

        **Catatan:**
        - Semua nilai aktivitas harus berupa angka (integer atau float)
        """)

        # Select class from assigned classes
        selected_class = st.selectbox("Pilih Kelas untuk Prediksi", assigned_classes, key="select_class_bulk")

        if selected_class:
            # Get students for the selected class
            students = get_students_by_class(selected_class)

            if students:
                # Create dataframe with student data
                student_data = []
                for student in students:
                    student_data.append({
                        'Nama': student['name'],
                        'NIM': student['nim'],
                        'Mata Kuliah': selected_mk,
                        'Kelas': selected_class,
                        **{feature: 0 for feature in available_features}  # Initialize features to 0
                    })

                df_students = pd.DataFrame(student_data)

                st.subheader("Prediksi Massal Mahasiswa")
                st.markdown("**Input kolom aktivitas LMS untuk setiap mahasiswa, lalu klik 'Prediksi Massal'.**")

                # Use data_editor for editing
                edited_df = st.data_editor(
                    df_students,
                    num_rows="fixed",
                    use_container_width=True,
                    key="bulk_editor"
                )

                if st.button("Prediksi Massal", key="predict_bulk_button"):
                    # Validate that all features are filled (not NaN)
                    feature_cols = edited_df[available_features]
                    if feature_cols.isnull().any().any():
                        st.error("Semua kolom aktivitas LMS harus diisi. Pastikan tidak ada nilai kosong.")
                        return

                    model, scaler = load_model_and_scaler(selected_week)
                    if model and scaler:
                        # Prepare features for prediction
                        df_features = edited_df[available_features].copy()
                        # Reorder columns to match scaler feature names
                        df_features = df_features[scaler.feature_names_in_]
                        scaled_data = scaler.transform(df_features)
                        predictions = model.predict(scaled_data)
                        probabilities = model.predict_proba(scaled_data).max(axis=1)

                        df_results = edited_df.copy()
                        df_results['Prediksi'] = [predict_label(p) for p in predictions]
                        df_results['Probabilitas Prediksi'] = [f"{p:.2f}" for p in probabilities]
                        df_results['Model Versi'] = f"Week {selected_week}"
                        df_results['Minggu'] = selected_week
                        df_results['Tanggal'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                        st.subheader("Hasil Prediksi Massal")
                        st.dataframe(df_results)

                        csv_output = df_results.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Hasil Prediksi",
                            data=csv_output,
                            file_name=f"prediksi_massal_{selected_class}_week{selected_week}_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv",
                            mime="text/csv",
                            key="download_bulk_button"
                        )

                        # Save to history - all students are registered, so save all
                        history_file = 'data/history.csv'
                        history_cols = ["Nama", "NIM", "Mata Kuliah", "Minggu", "Prediksi", "Probabilitas Prediksi", "Model Versi", "Tanggal"] + available_features

                        df_history_to_add = df_results.reindex(columns=history_cols)

                        if os.path.exists(history_file):
                            existing_df = pd.read_csv(history_file)
                            df_history = pd.concat([existing_df, df_history_to_add], ignore_index=True)
                        else:
                            df_history = df_history_to_add

                        df_history.to_csv(history_file, index=False)
                        st.success("Hasil prediksi massal berhasil disimpan ke Monitoring!")
            else:
                st.info("Tidak ada mahasiswa terdaftar di kelas ini.")
    else:
        # Admin mode: Original CSV upload
        st.header(f"Prediksi Massal (CSV) (Week {selected_week})")

        # Template and Instructions
        st.subheader("📋 Instruksi dan Template")

        st.markdown("""
        **Kolom yang wajib ada dalam file CSV untuk prediksi massal:**

        **Data Identitas Mahasiswa (Opsional):**
        - `Nama` - Nama mahasiswa
        - `NIM` - Nomor Induk Mahasiswa
        - `Mata Kuliah` - Nama mata kuliah
        - `Kelas` - Kelas mahasiswa (format: SI-XX-XX)

        **Data Aktivitas LMS (Wajib - semua kolom berikut harus ada):**
        - `tugas_dikumpul` - Jumlah tugas yang dikumpulkan
        - `tugas_telat_kumpul` - Jumlah tugas yang dikumpulkan terlambat
        - `tugas_tidak_dikumpul` - Jumlah tugas yang tidak dikumpulkan
        - `jumlah_quiz_diikuti` - Jumlah quiz yang diikuti
        - `partisipasi_forum_posts` - Jumlah posting di forum
        - `partisipasi_forum_replies` - Jumlah balasan di forum
        - `jumlah_diskusi_dibuat` - Jumlah diskusi yang dibuat
        - `kehadiran_persentase` - Persentase kehadiran (0-100)
        - `durasi_akses_lms_jam` - Durasi akses LMS dalam jam
        - `jumlah_materi_diakses` - Jumlah materi yang diakses
        - `jumlah_akses_materi_mk` - Jumlah akses materi mata kuliah
        - `keterlambatan_pengumpulan_tugas_rata2_hari` - Rata-rata keterlambatan dalam hari
        - `frekuensi_login_mingguan` - Frekuensi login per minggu

        **Catatan:**
        - Semua nilai harus berupa angka (integer atau float)
        - Kolom identitas mahasiswa bersifat opsional, akan diisi 'N/A' jika tidak ada
        - Pastikan tidak ada kolom kosong atau nilai yang tidak valid
        """)

        # Create and provide template download
        template_data = {
            'Nama': ['Nama Mahasiswa 1', 'Nama Mahasiswa 2', 'Nama Mahasiswa 3'],
            'NIM': ['123456789', '987654321', '456789123'],
            'Mata Kuliah': ['DWBI', 'Data Mining', 'DWBI'],
            'Kelas': ['SI-46-01', 'SI-47-02', 'SI-48-03'],
            'tugas_dikumpul': [4, 3, 4],
            'tugas_telat_kumpul': [1, 0, 2],
            'tugas_tidak_dikumpul': [0, 1, 0],
            'jumlah_quiz_diikuti': [4, 4, 3],
            'partisipasi_forum_posts': [5, 3, 7],
            'partisipasi_forum_replies': [10, 8, 12],
            'jumlah_diskusi_dibuat': [2, 1, 3],
            'kehadiran_persentase': [95.0, 88.0, 92.0],
            'durasi_akses_lms_jam': [25, 20, 30],
            'jumlah_materi_diakses': [15, 12, 18],
            'jumlah_akses_materi_mk': [20, 16, 22],
            'keterlambatan_pengumpulan_tugas_rata2_hari': [0.5, 0.0, 1.2],
            'frekuensi_login_mingguan': [5, 4, 6]
        }

        template_df = pd.DataFrame(template_data)
        template_csv = template_df.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="📥 Download Template CSV",
            data=template_csv,
            file_name=f"template_prediksi_massal_week{selected_week}.csv",
            mime="text/csv",
            key="download_template"
        )

        st.markdown("---")
        uploaded_file = st.file_uploader("Upload file CSV yang sudah diisi", type=["csv"], key="bulk_upload")

        if uploaded_file:
            df_input = pd.read_csv(uploaded_file)

            # Ensure all required features are in the uploaded CSV
            missing_features = [f for f in available_features if f not in df_input.columns]
            if missing_features:
                st.error(f"File CSV yang diunggah tidak memiliki kolom fitur yang diperlukan: {', '.join(missing_features)}. Harap periksa format file Anda.")
                return

            st.subheader("Preview Data")
            st.write(df_input.head())

            if st.button("Predict Massal", key="predict_bulk_button"):
                model, scaler = load_model_and_scaler(selected_week)
                if model and scaler:
                    # Ensure only feature columns are scaled, and in the correct order
                    df_features = df_input[available_features]
                    # Reorder columns to match scaler feature names
                    df_features = df_features[scaler.feature_names_in_]
                    scaled_data = scaler.transform(df_features)
                    predictions = model.predict(scaled_data)
                    probabilities = model.predict_proba(scaled_data).max(axis=1)

                    df_results = df_input.copy()
                    df_results['Prediksi'] = [predict_label(p) for p in predictions]
                    df_results['Probabilitas Prediksi'] = [f"{p:.2f}" for p in probabilities]
                    df_results['Model Versi'] = f"Week {selected_week}"
                    df_results['Minggu'] = selected_week
                    df_results['Tanggal'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    st.subheader("Hasil Prediksi Massal")
                    st.dataframe(df_results)

                    csv_output = df_results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Hasil Prediksi",
                        data=csv_output,
                        file_name=f"prediksi_massal_week{selected_week}_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv",
                        mime="text/csv",
                        key="download_bulk_button"
                    )

                    # Save to history - ensure all history columns are present
                    history_file = 'data/history.csv'

                    # Prepare data for history, handling potentially missing student info in bulk upload
                    history_cols = ["Nama", "NIM", "Mata Kuliah", "Minggu", "Prediksi", "Probabilitas Prediksi", "Model Versi", "Tanggal"] + available_features

                    df_history_to_add = df_results.reindex(columns=history_cols)
                    df_history_to_add[['Nama', 'NIM', 'Mata Kuliah']] = df_history_to_add[['Nama', 'NIM', 'Mata Kuliah']].fillna('N/A')

                    if os.path.exists(history_file):
                        existing_df = pd.read_csv(history_file)
                        df_history = pd.concat([existing_df, df_history_to_add], ignore_index=True)
                    else:
                        df_history = df_history_to_add

                    df_history.to_csv(history_file, index=False)
                    st.success("Hasil prediksi massal berhasil disimpan ke Monitoring!")


def monitoring_dashboard_page():
    st.header("Monitoring Dashboard")
    history_file = 'data/history.csv'

    if not os.path.exists(history_file):
        st.info("Belum ada data prediksi yang disimpan.")
        return

    df_history = pd.read_csv(history_file)

    st.subheader("Ringkasan Statistik")
    total_students = len(df_history)
    st.metric("Total Mahasiswa Diprediksi", total_students)

    if total_students > 0:
        # Filter options
        st.sidebar.subheader("Filter Riwayat")
        
        all_courses = ["Semua"] + df_history["Mata Kuliah"].unique().tolist()
        filter_mk = st.sidebar.selectbox("Filter Mata Kuliah", all_courses, key="filter_mk")
        
        all_weeks = ["Semua"] + df_history["Minggu"].unique().astype(str).tolist()
        filter_week = st.sidebar.selectbox("Filter Minggu", all_weeks, key="filter_week")

        all_categories = ["Semua"] + df_history["Prediksi"].unique().tolist()
        filter_category = st.sidebar.selectbox("Filter Kategori Prediksi", all_categories, key="filter_category")

        date_range_options = st.sidebar.date_input("Rentang Tanggal", [], key="filter_date")

        filtered_df = df_history.copy()

        if filter_mk != "Semua":
            filtered_df = filtered_df[filtered_df["Mata Kuliah"] == filter_mk]
        if filter_week != "Semua":
            filtered_df = filtered_df[filtered_df["Minggu"] == int(filter_week)]
        if filter_category != "Semua":
            filtered_df = filtered_df[filtered_df["Prediksi"] == filter_category]
        if date_range_options:
            start_date = pd.to_datetime(date_range_options[0])
            end_date = pd.to_datetime(date_range_options[1]) if len(date_range_options) > 1 else start_date
            filtered_df['Tanggal_Parsed'] = pd.to_datetime(filtered_df['Tanggal'])
            filtered_df = filtered_df[(filtered_df['Tanggal_Parsed'] >= start_date) & (filtered_df['Tanggal_Parsed'] <= end_date)]
            filtered_df = filtered_df.drop(columns=['Tanggal_Parsed'])

        st.subheader("Analisis Hasil Prediksi")

        # Distribution of predictions
        pred_counts = filtered_df['Prediksi'].value_counts()
        if not pred_counts.empty:
            st.markdown("**Distribusi Prediksi:**")
            st.dataframe(pred_counts.reset_index().rename(columns={'index': 'Kategori', 'Prediksi': 'Jumlah'}))

            # Pie chart for distribution
            fig1, ax1 = plt.subplots()
            ax1.pie(pred_counts, labels=pred_counts.index, autopct='%1.1f%%', startangle=90, colors=['green', 'red', 'grey', 'blue'])
            ax1.axis('equal') # Equal aspect ratio ensures that pie is drawn as a circle.
            st.pyplot(fig1)
        else:
            st.info("Tidak ada data untuk grafik distribusi prediksi dengan filter saat ini.")

        # Predictions by Course
        if 'Mata Kuliah' in filtered_df.columns and not filtered_df.empty:
            pred_by_mk = filtered_df.groupby('Mata Kuliah')['Prediksi'].value_counts().unstack(fill_value=0)
            if not pred_by_mk.empty:
                st.markdown("**Prediksi per Mata Kuliah:**")
                st.dataframe(pred_by_mk)
                fig2, ax2 = plt.subplots(figsize=(10, 6))
                pred_by_mk.plot(kind='bar', stacked=True, ax=ax2)
                ax2.set_title('Prediksi per Mata Kuliah')
                ax2.set_ylabel('Jumlah Mahasiswa')
                ax2.tick_params(axis='x', rotation=45)
                st.pyplot(fig2)
            else:
                st.info("Tidak ada data untuk grafik prediksi per mata kuliah dengan filter saat ini.")

        # Predictions by Week
        if 'Minggu' in filtered_df.columns and not filtered_df.empty:
            pred_by_week = filtered_df.groupby('Minggu')['Prediksi'].value_counts().unstack(fill_value=0)
            if not pred_by_week.empty:
                st.markdown("**Prediksi per Minggu:**")
                st.dataframe(pred_by_week)
                fig3, ax3 = plt.subplots(figsize=(10, 6))
                pred_by_week.plot(kind='line', marker='o', ax=ax3)
                ax3.set_title('Tren Prediksi Mingguan')
                ax3.set_ylabel('Jumlah Mahasiswa')
                st.pyplot(fig3)
            else:
                st.info("Tidak ada data untuk grafik tren prediksi mingguan dengan filter saat ini.")
        
        st.subheader("Tabel Riwayat Prediksi")
        st.dataframe(filtered_df.drop(columns=['Tanggal_Parsed'] if 'Tanggal_Parsed' in filtered_df.columns else [], errors='ignore'))
    else:
        st.info("Tidak ada data prediksi yang tersedia untuk analisis.")


def admin_dosen_management_page():
    st.header("Manajemen Dosen")

    # Get all dosen
    dosen_list = get_all_dosen()

    if not dosen_list:
        st.info("Belum ada dosen yang terdaftar.")
        return

    st.subheader("Daftar Dosen")
    for dosen in dosen_list:
        with st.expander(f"{dosen['username']} - {'Disetujui' if dosen['is_approved'] else 'Menunggu Persetujuan'}"):
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.write(f"**Username:** {dosen['username']}")
                st.write(f"**Status:** {'Disetujui' if dosen['is_approved'] else 'Menunggu Persetujuan'}")
                st.write(f"**Dibuat:** {dosen['created_at']}")

            with col2:
                if dosen['is_approved'] == 0:
                    if st.button("Setujui", key=f"approve_{dosen['id']}"):
                        update_dosen_approval(dosen['id'], 1)
                        st.success(f"Dosen {dosen['username']} telah disetujui!")
                        st.rerun()
                else:
                    if st.button("Tolak", key=f"reject_{dosen['id']}"):
                        update_dosen_approval(dosen['id'], 0)
                        st.success(f"Dosen {dosen['username']} telah ditolak!")
                        st.rerun()

            with col3:
                # Show assignments
                assignments = get_all_assignments_for_dosen(dosen['id'])
                if assignments:
                    st.write("**Penugasan:**")
                    for assignment in assignments:
                        st.write(f"- {assignment['course_name']} ({assignment['class_name']})")
                        if st.button("Hapus", key=f"delete_{assignment['id']}"):
                            delete_dosen_assignment(assignment['id'])
                            st.success("Penugasan dihapus!")
                            st.rerun()
                else:
                    st.write("*Belum ada penugasan*")

    st.subheader("Tambah Penugasan Mata Kuliah")
    approved_dosen = [d for d in dosen_list if d['is_approved'] == 1]
    if approved_dosen:
        selected_dosen = st.selectbox("Pilih Dosen", [d['username'] for d in approved_dosen], key="select_dosen")
        course_options = [
            "DWBI",
            "Data Mining",
            "Keamanan Sistem Informasi",
            "Manajemen Rantai Pasok",
            "Sistem Operasi"
        ]
        selected_course = st.selectbox("Pilih Mata Kuliah", course_options, key="select_course")

        # Generate class options: SI-46-01 to SI-46-10, SI-47-01 to SI-47-10, SI-48-01 to SI-48-10
        class_options = []
        for batch in ['46', '47', '48']:
            for class_num in range(1, 11):
                class_options.append(f'SI-{batch}-{class_num:02d}')

        selected_class = st.selectbox("Pilih Kelas", class_options, key="select_class")

        if st.button("Tambah Penugasan", key="add_assignment"):
            dosen_id = next(d['id'] for d in approved_dosen if d['username'] == selected_dosen)
            success, message = add_dosen_assignment(dosen_id, selected_course, selected_class)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    else:
        st.info("Belum ada dosen yang disetujui untuk diberi penugasan.")

def monitoring_dashboard_page_filtered(user_id):
    st.header("Monitoring Dashboard")
    history_file = 'data/history.csv'

    if not os.path.exists(history_file):
        st.info("Belum ada data prediksi yang disimpan.")
        return

    df_history = pd.read_csv(history_file)

    # Filter by dosen's assigned courses
    assignments = get_dosen_assignments(user_id)
    assigned_courses = [a['course_name'] for a in assignments]
    assigned_classes = list(set([a['class_name'] for a in assignments]))
    if assigned_courses:
        df_history = df_history[df_history['Mata Kuliah'].isin(assigned_courses)]
    else:
        st.info("Anda belum ditugaskan ke mata kuliah manapun.")
        return

    st.subheader("Ringkasan Statistik")
    total_students = len(df_history)
    st.metric("Total Mahasiswa Diprediksi", total_students)

    if total_students > 0:
        # Filter options - moved to main page for better organization
        with st.expander("🔍 Filter Data Monitoring", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                all_courses = ["Semua"] + assigned_courses
                filter_mk = st.selectbox("Filter Mata Kuliah", all_courses, key="filter_mk")
            with col2:
                all_classes = ["Semua"] + assigned_classes
                filter_class = st.selectbox("Filter Kelas", all_classes, key="filter_class")
            with col3:
                all_weeks = ["Semua"] + df_history["Minggu"].unique().astype(str).tolist()
                filter_week = st.selectbox("Filter Minggu", all_weeks, key="filter_week")

            col4, col5 = st.columns(2)
            with col4:
                all_categories = ["Semua"] + df_history["Prediksi"].unique().tolist()
                filter_category = st.selectbox("Filter Kategori Prediksi", all_categories, key="filter_category")
            with col5:
                date_range_options = st.date_input("Rentang Tanggal", [], key="filter_date")

        filtered_df = df_history.copy()

        if filter_mk != "Semua":
            filtered_df = filtered_df[filtered_df["Mata Kuliah"] == filter_mk]
        if filter_class != "Semua":
            # Assuming class info is not directly in history, we'll filter by course and show class averages
            pass
        if filter_week != "Semua":
            filtered_df = filtered_df[filtered_df["Minggu"] == int(filter_week)]
        if filter_category != "Semua":
            filtered_df = filtered_df[filtered_df["Prediksi"] == filter_category]
        if date_range_options:
            start_date = pd.to_datetime(date_range_options[0])
            end_date = pd.to_datetime(date_range_options[1]) if len(date_range_options) > 1 else start_date
            filtered_df['Tanggal_Parsed'] = pd.to_datetime(filtered_df['Tanggal'])
            filtered_df = filtered_df[(filtered_df['Tanggal_Parsed'] >= start_date) & (filtered_df['Tanggal_Parsed'] <= end_date)]
            filtered_df = filtered_df.drop(columns=['Tanggal_Parsed'])

        st.subheader("Analisis Hasil Prediksi")

        # Class Performance Overview
        if filter_mk != "Semua" and not filtered_df.empty:
            st.markdown(f"### 📊 Overview {filter_mk}")

            # Calculate class averages and progress
            course_data = filtered_df[filtered_df["Mata Kuliah"] == filter_mk]

            # Group by week and calculate percentages
            weekly_stats = course_data.groupby('Minggu')['Prediksi'].value_counts().unstack(fill_value=0)
            weekly_stats['Total'] = weekly_stats.sum(axis=1)
            weekly_stats['Pass_Rate'] = ((weekly_stats.get('Pass', 0) + weekly_stats.get('Distinction', 0)) / weekly_stats['Total'] * 100).round(1)
            weekly_stats['Fail_Rate'] = ((weekly_stats.get('Fail', 0) + weekly_stats.get('Withdrawn', 0)) / weekly_stats['Total'] * 100).round(1)

            col1, col2, col3 = st.columns(3)
            with col1:
                week4_pass = weekly_stats.loc[4, 'Pass_Rate'] if 4 in weekly_stats.index else 0
                st.metric("Week 4 Pass Rate", f"{week4_pass}%")
            with col2:
                week8_pass = weekly_stats.loc[8, 'Pass_Rate'] if 8 in weekly_stats.index else 0
                st.metric("Week 8 Pass Rate", f"{week8_pass}%")
            with col3:
                week12_pass = weekly_stats.loc[12, 'Pass_Rate'] if 12 in weekly_stats.index else 0
                st.metric("Week 12 Pass Rate", f"{week12_pass}%")

            # Progress Line Chart
            if len(weekly_stats) > 1:
                st.markdown("### 📈 Tren Kemajuan Kelas")
                fig, ax = plt.subplots(figsize=(10, 6))
                weeks = sorted(weekly_stats.index)
                pass_rates = [weekly_stats.loc[w, 'Pass_Rate'] for w in weeks]
                ax.plot(weeks, pass_rates, marker='o', linewidth=3, markersize=8, color='green', label='Pass Rate')
                ax.fill_between(weeks, pass_rates, alpha=0.3, color='green')
                ax.set_title(f'Tren Tingkat Kelulusan - {filter_mk}', fontsize=14, fontweight='bold')
                ax.set_xlabel('Minggu', fontsize=12)
                ax.set_ylabel('Persentase Kelulusan (%)', fontsize=12)
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 100)
                for i, (week, rate) in enumerate(zip(weeks, pass_rates)):
                    ax.annotate(f'{rate}%', (week, rate), xytext=(0, 10), textcoords='offset points',
                              ha='center', fontsize=10, fontweight='bold')
                st.pyplot(fig)

        # Distribution of predictions
        pred_counts = filtered_df['Prediksi'].value_counts()
        if not pred_counts.empty:
            st.markdown("### 📋 Distribusi Prediksi Saat Ini")
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(pred_counts.reset_index().rename(columns={'index': 'Kategori', 'Prediksi': 'Jumlah'}))
            with col2:
                # Pie chart for better readability
                fig1, ax1 = plt.subplots(figsize=(8, 6))
                colors = {'Pass': 'green', 'Fail': 'red', 'Distinction': 'blue', 'Withdrawn': 'grey'}
                ax1.pie(pred_counts.values, labels=pred_counts.index, autopct='%1.1f%%',
                       colors=[colors.get(cat, 'blue') for cat in pred_counts.index], startangle=90)
                ax1.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
                ax1.set_title('Distribusi Prediksi', fontweight='bold')
                st.pyplot(fig1)

        # Weekly Progress Tracking
        if 'Minggu' in filtered_df.columns and not filtered_df.empty:
            st.markdown("### 📈 Tren Mingguan")
            weekly_trend = filtered_df.groupby('Minggu')['Prediksi'].value_counts().unstack(fill_value=0)

            if not weekly_trend.empty:
                # Create line chart for each prediction category
                fig2, ax2 = plt.subplots(figsize=(12, 6))
                colors = {'Pass': 'green', 'Fail': 'red', 'Distinction': 'blue', 'Withdrawn': 'grey'}
                for col in weekly_trend.columns:
                    if col in colors:
                        ax2.plot(weekly_trend.index, weekly_trend[col], marker='o',
                               label=col, color=colors[col], linewidth=2, markersize=6)

                ax2.set_title('Tren Prediksi per Minggu', fontsize=14, fontweight='bold')
                ax2.set_xlabel('Minggu', fontsize=12)
                ax2.set_ylabel('Jumlah Mahasiswa', fontsize=12)
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                st.pyplot(fig2)

                # Show weekly summary table
                st.markdown("**Ringkasan per Minggu:**")
                weekly_summary = weekly_trend.copy()
                weekly_summary['Total'] = weekly_summary.sum(axis=1)
                weekly_summary['Pass Rate (%)'] = ((weekly_summary.get('Pass', 0) + weekly_summary.get('Distinction', 0)) / weekly_summary['Total'] * 100).round(1)
                st.dataframe(weekly_summary)

        # Individual Student Records with Delete Option
        st.subheader("📝 Riwayat Prediksi Individual")

        # Add search functionality and reset button
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            search_name = st.text_input("Cari berdasarkan Nama", key="search_name_monitoring")
        with col2:
            search_nim = st.text_input("Cari berdasarkan NIM", key="search_nim_monitoring")
        with col3:
            if st.button("🔄 Reset Semua", key="reset_all_monitoring"):
                # Delete all history data for this dosen
                df_history = df_history.drop(df_history.index)
                df_history.to_csv(history_file, index=False)
                st.success("Semua data berhasil dihapus!")
                st.rerun()

        display_df = filtered_df.copy()

        # Apply search filters
        if search_name:
            display_df = display_df[display_df['Nama'].str.contains(search_name, case=False, na=False)]
        if search_nim:
            display_df = display_df[display_df['NIM'].str.contains(search_nim, case=False, na=False)]

        if not display_df.empty:
            # Show records with delete buttons
            for idx, row in display_df.iterrows():
                with st.expander(f"{row['Nama']} - {row['NIM']} | {row['Mata Kuliah']} | Week {row['Minggu']} | {row['Prediksi']}"):
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.write(f"**Nama:** {row['Nama']}")
                        st.write(f"**NIM:** {row['NIM']}")
                        st.write(f"**Mata Kuliah:** {row['Mata Kuliah']}")
                        st.write(f"**Minggu:** {row['Minggu']}")
                        st.write(f"**Prediksi:** {row['Prediksi']}")
                        st.write(f"**Probabilitas:** {row['Probabilitas Prediksi']}")
                        st.write(f"**Tanggal:** {row['Tanggal']}")
                    with col2:
                        st.write("**Detail Aktivitas:**")
                        for feature in ['tugas_dikumpul', 'tugas_telat_kumpul', 'tugas_tidak_dikumpul',
                                      'jumlah_quiz_diikuti', 'partisipasi_forum_posts', 'partisipasi_forum_replies',
                                      'jumlah_diskusi_dibuat', 'kehadiran_persentase', 'durasi_akses_lms_jam',
                                      'jumlah_materi_diakses', 'jumlah_akses_materi_mk', 'keterlambatan_pengumpulan_tugas_rata2_hari',
                                      'frekuensi_login_mingguan']:
                            if feature in row.index:
                                st.write(f"{feature.replace('_',' ').title()}: {row[feature]}")
                    with col3:
                        if st.button("🗑️ Hapus Data", key=f"delete_{idx}"):
                            # Remove the row from history
                            df_history = df_history.drop(idx)
                            df_history.to_csv(history_file, index=False)
                            st.success("Data berhasil dihapus!")
                            st.rerun()
        else:
            st.info("Tidak ada data yang sesuai dengan filter pencarian.")

    else:
        st.info("Tidak ada data prediksi yang tersedia untuk analisis.")

def student_search_page(user_id, assigned_classes):
    st.header("Cari Mahasiswa")

    # Create class to course mapping
    assignments = get_dosen_assignments(user_id)
    class_to_course = {a['class_name']: a['course_name'] for a in assignments}

    # Search inputs
    col1, col2 = st.columns(2)
    with col1:
        search_name = st.text_input("Cari berdasarkan Nama", key="search_name")
    with col2:
        search_nim = st.text_input("Cari berdasarkan NIM", key="search_nim")

    # Filter by class
    selected_class = st.selectbox("Filter berdasarkan Kelas", ["Semua"] + assigned_classes, key="filter_class")

    if st.button("Cari", key="search_button"):
        # Determine query
        query = search_name or search_nim or ""

        # Get students based on search criteria
        if query:
            students = search_students(query, selected_class if selected_class != "Semua" else None)
        else:
            # If no search criteria, show all students from assigned classes
            students = []
            for class_name in assigned_classes:
                if selected_class == "Semua" or class_name == selected_class:
                    students.extend(get_students_by_class(class_name))

        if students:
            st.subheader("Hasil Pencarian")
            for student in students:
                course_name = class_to_course.get(student['class_name'], "Tidak diketahui")
                with st.expander(f"{student['name']} - {student['nim']} ({student['class_name']})"):
                    st.write(f"**Nama:** {student['name']}")
                    st.write(f"**NIM:** {student['nim']}")
                    st.write(f"**Kelas:** {student['class_name']}")
                    st.write(f"**Mata Kuliah:** {course_name}")
        else:
            st.info("Tidak ada mahasiswa yang ditemukan dengan kriteria pencarian.")

# --- Authentication Functions ---
def login_page():
    st.title("Login Dashboard Prediksi Kelulusan")
    st.subheader("Masuk ke Akun Anda")

    username = st.text_input("Username", key="login_username")
    password = st.text_input("Password", type="password", key="login_password")

    if st.button("Login", key="login_button"):
        user = get_user(username)
        if user and check_password(user['password_hash'], password):
            if user['is_approved'] == 1:
                st.session_state['logged_in'] = True
                st.session_state['user'] = user
                st.success("Login berhasil!")
                st.rerun()
            else:
                st.error("Akun Anda belum disetujui oleh Admin.")
        else:
            st.error("Username atau password salah.")

def registration_page():
    st.title("Registrasi Dosen")
    st.subheader("Daftar Akun Baru (Hanya untuk Dosen)")

    username = st.text_input("Username", key="reg_username")
    password = st.text_input("Password", type="password", key="reg_password")
    confirm_password = st.text_input("Konfirmasi Password", type="password", key="reg_confirm_password")

    if st.button("Daftar", key="reg_button"):
        if password != confirm_password:
            st.error("Password dan konfirmasi password tidak cocok.")
        elif len(password) < 6:
            st.error("Password minimal 6 karakter.")
        else:
            success, message = add_user(username, password, 'dosen', is_approved=0)
            if success:
                st.success("Registrasi berhasil! Tunggu persetujuan dari Admin.")
            else:
                st.error(message)

# --- Main Application Logic ---
def main_app():
    # Custom CSS for professional and elegant design
    st.markdown("""
    <style>
    /* Global Styles */
    .main {
        background: white;
        color: #333;
    }

    /* Header Styling */
    .stTitle, .stHeader {
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 600;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Card-like containers */
    .css-1d391kg, .css-12oz5g7 {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Input fields styling */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input,
    .stSlider > div > div > div > div {
        background: #f8f9fa;
        border: 2px solid #e9ecef;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        color: #495057;
    }

    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus,
    .stNumberInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        outline: none;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    .stButton > button:active {
        transform: translateY(0);
    }

    /* Success/Error messages */
    .stSuccess, .stError, .stInfo, .stWarning {
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }

    .stSuccess {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        color: white;
    }

    .stError {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        color: white;
    }

    .stInfo {
        background: linear-gradient(135deg, #2196F3 0%, #1976D2 100%);
        color: white;
    }

    /* Sidebar styling */
    .css-1lcbmhc, .css-1d391kg {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        padding: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #666;
        font-weight: 500;
        transition: all 0.3s ease;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }

    /* Dataframe styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }

    .dataframe th {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        padding: 1rem;
        text-align: center;
    }

    .dataframe td {
        padding: 0.75rem 1rem;
        text-align: center;
        border-bottom: 1px solid #e9ecef;
    }

    /* Metric cards */
    .css-1xarl3l {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 10px;
        font-weight: 600;
        color: #495057;
        border: 1px solid #dee2e6;
    }

    /* Progress bars and sliders */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }

    /* File uploader */
    .stFileUploader > div > div > div > div {
        background: #f8f9fa;
        border: 2px dashed #667eea;
        border-radius: 10px;
        padding: 2rem;
        transition: all 0.3s ease;
    }

    .stFileUploader > div > div > div > div:hover {
        background: rgba(102, 126, 234, 0.05);
        border-color: #764ba2;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }

    /* Login page specific styling */
    .login-container {
        max-width: 400px;
        margin: 2rem auto;
        padding: 2rem;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .login-title {
        text-align: center;
        color: #2c3e50;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* Form containers */
    .form-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Column spacing */
    .css-1l02zno {
        gap: 2rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Responsive design */
    @media (max-width: 768px) {
        .css-1d391kg, .css-12oz5g7 {
            padding: 1rem;
            margin: 0.5rem 0;
        }

        .stButton > button {
            padding: 0.5rem 1rem;
            font-size: 0.9rem;
        }

        .login-container {
            margin: 1rem;
            padding: 1.5rem;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    # Check if user is logged in
    if 'logged_in' not in st.session_state or not st.session_state['logged_in']:
        # Show login/registration options
        tab1, tab2 = st.tabs(["Login", "Registrasi Dosen"])
        with tab1:
            login_page()
        with tab2:
            registration_page()
        return

    # User is logged in
    user = st.session_state['user']
    st.sidebar.title(f"Dashboard - {user['username']} ({user['role']})")

    if user['role'] == 'admin':
        # Admin Dashboard
        selected_page = option_menu(
            menu_title=None,
            options=["Manajemen Dosen"],
            icons=["people"],
            menu_icon="cast",
            default_index=0,
            orientation="vertical",
            key="admin_menu"
        )

        if selected_page == "Manajemen Dosen":
            admin_dosen_management_page()

    elif user['role'] == 'dosen':
        # Dosen Dashboard - filtered by assignments
        assignments = get_dosen_assignments(user['id'])
        if not assignments:
            st.warning("Anda belum ditugaskan ke mata kuliah manapun. Hubungi Admin.")
            return

        # Get unique courses and classes for this dosen
        assigned_courses = list(set([a['course_name'] for a in assignments]))
        assigned_classes = list(set([a['class_name'] for a in assignments]))

        selected_page = option_menu(
            menu_title=None,
            options=["Prediksi Individu", "Prediksi Massal", "Monitoring"],
            icons=["person", "cloud-upload", "activity"],
            menu_icon="cast",
            default_index=0,
            orientation="vertical",
            key="dosen_menu"
        )

                # Sidebar for Week Selection (Dropdown)
        st.sidebar.markdown("### Pilih Minggu Prediksi")

        week_options = {
            "Early Detection (Minggu 4)": 4,
            "Mid-term Evaluation (Minggu 8)": 8,
            "Final Evaluation (Minggu 12)": 12,
        }

        # Ambil nilai default dari session_state
        default_week = st.session_state.get('selected_week_dosen', 4)

        # Tentukan index default
        default_index = list(week_options.values()).index(default_week)

        selected_week_label = st.sidebar.selectbox(
            "Periode Prediksi",
            options=list(week_options.keys()),
            index=default_index,
            key="week_select_dosen"
        )

        # Simpan ke session_state sebagai integer (4 / 8 / 12)
        st.session_state.selected_week_dosen = week_options[selected_week_label]

        selected_week = st.session_state.selected_week_dosen
        # Sidebar for Course Selection - filtered by assignments
        selected_mk = st.sidebar.selectbox("Mata Kuliah", assigned_courses, key="mk_select")

        # Get classes for the selected course
        course_assignments = [a for a in assignments if a['course_name'] == selected_mk]
        course_classes = [a['class_name'] for a in course_assignments]

        # Sidebar for Class Selection
        selected_class_sidebar = st.sidebar.selectbox("Kelas", course_classes, key="class_select")

        available_features = [
            "tugas_dikumpul", "tugas_telat_kumpul", "tugas_tidak_dikumpul", "jumlah_quiz_diikuti",
            "partisipasi_forum_posts", "partisipasi_forum_replies", "jumlah_diskusi_dibuat",
            "kehadiran_persentase", "durasi_akses_lms_jam", "jumlah_materi_diakses",
            "jumlah_akses_materi_mk", "keterlambatan_pengumpulan_tugas_rata2_hari", "frekuensi_login_mingguan"
        ]

        if selected_page == "Prediksi Individu":
            individual_prediction_page(selected_week, selected_mk, available_features, user_id=user['id'], assigned_classes=course_classes)
        elif selected_page == "Prediksi Massal":
            bulk_prediction_page(selected_week, available_features, selected_mk=selected_mk, user_id=user['id'], assigned_classes=course_classes)
        elif selected_page == "Monitoring":
            monitoring_dashboard_page_filtered(user['id'])

    # Logout button
    if st.sidebar.button("Logout", key="logout_button"):
        st.session_state['logged_in'] = False
        st.session_state['user'] = None
        st.rerun()

if __name__ == '__main__':
    main_app()
