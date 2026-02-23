# app.py

import streamlit as st
import pickle
import re
import string
import time

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="AI Spam Detector", page_icon="📧", layout="centered")

# -----------------------------
# GLASSMORPHISM STYLE
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0f172a,#020617);
    color: white;
}

.glass {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
    border-radius: 15px;
    padding: 20px;
    border: 1px solid rgba(255,255,255,0.1);
}

.title {
    font-size:36px;
    text-align:center;
    font-weight:bold;
}

.prob-bar {
    height:20px;
    border-radius:10px;
    background: rgba(255,255,255,0.1);
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -----------------------------
# CLEAN TEXT
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# -----------------------------
# HEADER
# -----------------------------
st.markdown('<div class="title">📧 AI Spam Detector</div>', unsafe_allow_html=True)
st.write("")

st.markdown('<div class="glass">', unsafe_allow_html=True)

user_input = st.text_area("Type your message here:", height=150)

if st.button("🔍 Analyze Message"):

    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:

        # Animation
        progress = st.progress(0)
        for i in range(101):
            progress.progress(i)
            time.sleep(0.01)

        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])

        prediction = model.predict(vectorized)[0]
        probs = model.predict_proba(vectorized)[0]

        # Find spam probability
        spam_index = list(model.classes_).index("spam")
        spam_prob = round(probs[spam_index] * 100, 2)

        st.write("")

        # RESULT CARD
        if prediction == "spam":
            st.error(f"🚨 SPAM MESSAGE DETECTED — {spam_prob}% confidence")
        else:
            st.success(f"✅ SAFE MESSAGE — {100 - spam_prob}% confidence")

        # PROBABILITY METER
        st.write("### 📊 Spam Probability Meter")
        st.progress(int(spam_prob))

st.markdown('</div>', unsafe_allow_html=True)
