import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import time

# =============================
# PAGE SETTINGS
# =============================

st.set_page_config(
    page_title="AI Drug Discovery",
    page_icon="💊",
    layout="centered"
)

# =============================
# LOGIN SYSTEM
# =============================

USERNAME = "user"
PASSWORD = "1234"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():

    st.title("🔐 Login Page")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username == USERNAME and password == PASSWORD:

            st.session_state.logged_in = True

            st.success("Login Successful!")

            st.rerun()

        else:

            st.error("Invalid Username or Password")

# Show login first
if not st.session_state.logged_in:

    login()

    st.stop()

# =============================
# TITLE
# =============================

st.title("💊 AI in Drug Discovery")

st.write(
    "AI-based prototype for predicting possible drug candidates using Machine Learning."
)

# =============================
# LOAD DATASET
# =============================

data = pd.read_csv("drug_dataset.csv")

# =============================
# MACHINE LEARNING
# =============================

le_disease = LabelEncoder()
le_drug = LabelEncoder()

data['Disease_encoded'] = le_disease.fit_transform(data['Disease'])

data['Drug_encoded'] = le_drug.fit_transform(data['Drug1'])

X = data[['Disease_encoded']]

y = data['Drug_encoded']

model = DecisionTreeClassifier()

model.fit(X, y)

# =============================
# SIDEBAR
# =============================

st.sidebar.header("📌 Project Information")

st.sidebar.write("Project: AI in Drug Discovery")

st.sidebar.write("Algorithm: Decision Tree")

st.sidebar.write("Technology: Python + Streamlit + AI")

st.sidebar.write("Dataset Type: Disease-Drug Dataset")

# =============================
# USER INPUT
# =============================

disease = st.text_input("Enter Disease Name")

# =============================
# PREDICT BUTTON
# =============================

if st.button("Predict Drug"):

    with st.spinner("AI analyzing medical dataset..."):

        time.sleep(2)

    try:

        # Convert input properly
        disease = disease.capitalize()

        # Encode disease
        disease_encoded = le_disease.transform([disease])[0]

        # Predict drug
        prediction = model.predict([[disease_encoded]])

        # Decode prediction
        predicted_drug = le_drug.inverse_transform(prediction)[0]

        # REAL AI CONFIDENCE SCORE
        probabilities = model.predict_proba([[disease_encoded]])

        confidence = round(max(probabilities[0]) * 100, 2)

        # Get disease row
        row = data[data['Disease'] == disease].iloc[0]

        # =============================
        # DISPLAY RESULTS
        # =============================

        st.success(f"Primary Predicted Drug: {predicted_drug}")

        st.info(f"Drug Type: {row['Drug_Type']}")

        st.write(f"Description: {row['Description']}")

        st.write(f"AI Confidence Score: {confidence}%")

        # =============================
        # PROGRESS BAR
        # =============================

        st.progress(int(confidence))

        # =============================
        # ALTERNATIVE DRUGS
        # =============================

        st.subheader("💊 Alternative Drug Suggestions")

        st.write(f"• {row['Drug1']}")

        st.write(f"• {row['Drug2']}")

        st.write(f"• {row['Drug3']}")

        # =============================
        # AI EXPLANATION
        # =============================

        st.subheader("🤖 How AI Works")

        st.write(
            "AI analyzes disease-drug datasets and identifies patterns to predict possible drug candidates faster than traditional manual analysis."
        )

        # =============================
        # DATA VISUALIZATION
        # =============================

        st.subheader("📊 Drug Availability Per Disease")

        chart_data = pd.DataFrame({
            "Disease": data["Disease"],
            "Drug Count": [3] * len(data)
        })

        st.bar_chart(chart_data.set_index("Disease"))

    except:

        st.error("Disease not found in dataset")

# =============================
# FOOTER
# =============================

st.markdown("---")

st.caption("Mini Project: AI in Drug Discovery")