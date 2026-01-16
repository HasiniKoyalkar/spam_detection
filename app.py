
import streamlit as st
import pickle

st.title("SMS Spam Classifier")

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

text = st.text_area("Enter SMS text:")

if st.button("Predict"):
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Not Spam")
