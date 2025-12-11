import streamlit as st
import pickle

# Load the trained model
try:
    with open('truth_detector.pkl', 'rb') as f:
        pipe = pickle.load(f)
except FileNotFoundError:
    st.error("Model file not found! Make sure 'truth_detector.pkl' is in the same folder.")
    st.stop()

st.set_page_config(page_title="Truth Detector", page_icon="🕵️‍♀️")

st.title("🕵️‍♀️ Fake News Detector")
st.markdown("### Paste a news headline or article below to check if it's **REAL** or **FAKE**.")

# Text Input
user_text = st.text_area("Enter News Text Here:", height=200, placeholder="Type or paste the article content here...")

# Button
if st.button("Check Authenticity"):
    if user_text.strip() == "":
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing text patterns..."):
            # Predict
            prediction = pipe.predict([user_text])[0]
            
            # Display Result
            if prediction == 1:
                st.success("✅ CREDIBLE NEWS DETECTED")
                st.write("This text matches the writing style of reliable reporting.")
            else:
                st.error("🚨 FAKE NEWS / CLICKBAIT DETECTED")
                st.write("Be careful! This text uses sensationalist language often found in misinformation.")

st.markdown("---")
st.caption("Built with AI using Linear SVC & TF-IDF")