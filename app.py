import streamlit as st
import joblib
import streamlit as st
import joblib
import os

st.title("Titanic Survival Prediction")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "titanic_model.pkl")
model = joblib.load(MODEL_PATH)

pclass = st.number_input("Passenger Class (1, 2, 3)", min_value=1, max_value=3, value=3)
sex = st.selectbox("Sex", options=["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, value=32.2)
embarked = st.selectbox("Port of Embarkation", options=["C", "Q", "S"])
embarked_mapping = {"C": 0, "Q": 1, "S": 2}
sex_mapping = {"male": 0, "female": 1}
sex_encoded = sex_mapping[sex]
embarked_encoded = embarked_mapping[embarked]
if st.button("Predict Survival"):
    sample_passenger = [[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]]
    prediction = model.predict(sample_passenger)
    if prediction[0] == 1:
        st.success("The passenger is predicted to have survived.")  
    else:
        st.error("The passenger is predicted to have not survived.")
        