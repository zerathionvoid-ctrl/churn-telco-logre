import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📞")


@st.cache_resource
def load_model():
    return joblib.load("model_churn.pkl")


model = load_model()

st.title("Prediksi Churn Pelanggan Telekomunikasi")
st.write("Masukkan data pelanggan, lalu klik tombol prediksi. Model: Logistic Regression "
         "(dataset Telco Customer Churn).")

yn = ["Yes", "No"]
svc = ["Yes", "No", "No internet service"]

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Lansia (Senior Citizen)", ["No", "Yes"])
    partner = st.selectbox("Punya pasangan", yn)
    dependents = st.selectbox("Punya tanggungan", yn)
    tenure = st.number_input("Lama berlangganan (bulan)", 0, 72, 12)
    phone = st.selectbox("Layanan telepon", yn)
    multi = st.selectbox("Banyak saluran telepon", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Layanan internet", ["DSL", "Fiber optic", "No"])
    online_sec = st.selectbox("Online Security", svc)
with col2:
    online_bak = st.selectbox("Online Backup", svc)
    device = st.selectbox("Device Protection", svc)
    tech = st.selectbox("Tech Support", svc)
    tv = st.selectbox("Streaming TV", svc)
    movies = st.selectbox("Streaming Movies", svc)
    contract = st.selectbox("Jenis kontrak", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Tagihan paperless", yn)
    payment = st.selectbox("Metode pembayaran", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Biaya bulanan", 0.0, 200.0, 70.0, step=0.5)

total = st.number_input("Total biaya", 0.0, 10000.0, float(round(tenure * monthly, 2)), step=1.0)

if st.button("Prediksi"):
    data = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
        "DeviceProtection": device, "TechSupport": tech, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }])
    prob = model.predict_proba(data)[0, 1]
    st.metric("Probabilitas churn", f"{prob:.1%}")
    st.progress(float(prob))
    if prob >= 0.5:
        st.error("Pelanggan berisiko tinggi berhenti berlangganan (churn).")
    else:
        st.success("Pelanggan diperkirakan tetap berlangganan.")
