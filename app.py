import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(page_title="Spam Email Detector")

st.title("📧 Spam Email Detection")
st.write("Enter an email message below.")

email = st.text_area("Email Message")

if st.button("Predict"):

    if email.strip() == "":
        st.warning("Please enter an email.")

    else:

        email_vector = vectorizer.transform([email])

        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            st.error("🚫 This is a Spam Email")
        else:
            st.success("✅ This is a Ham (Not Spam) Email")