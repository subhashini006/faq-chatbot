import streamlit as st
import pandas as pd
import nltk
import string
import ssl

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# SSL Fix for Streamlit Cloud
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download NLTK data
nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')

# Load FAQ dataset
df = pd.read_csv("FAQ_Chatbot_Project/faqs.csv")

# Text preprocessing function
def preprocess_text(text):

    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = word_tokenize(text)

    stop_words = set(stopwords.words('english'))

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Process FAQ questions
df["Processed_Questions"] = df["Question"].apply(preprocess_text)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(df["Processed_Questions"])

# Chatbot response function
def chatbot_response(user_input):

    processed_input = preprocess_text(user_input)

    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match_index = similarity.argmax()

    best_score = similarity[0][best_match_index]

    if best_score > 0.2:
        return df.iloc[best_match_index]["Answer"]
    else:
        return "Sorry, I could not understand your question."

# Streamlit Page Config
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f2027,
        #203a43,
        #2c5364
    );
    background-size: cover;
    background-attachment: fixed;
}

body::before {
    content: "";
    position: fixed;
    top: -200px;
    left: -200px;
    width: 500px;
    height: 500px;
    background: rgba(0, 198, 255, 0.15);
    border-radius: 50%;
    filter: blur(100px);
    z-index: -1;
}

body::after {
    content: "";
    position: fixed;
    bottom: -200px;
    right: -200px;
    width: 500px;
    height: 500px;
    background: rgba(0, 114, 255, 0.15);
    border-radius: 50%;
    filter: blur(100px);
    z-index: -1;
}

h1 {
    text-align: center;
    color: #000000;
    font-size: 52px;
    font-weight: bold;
    background-color: rgba(255,255,255,0.88);
    padding: 14px;
    border-radius: 15px;
}

.stTextInput > div > div > input {
    background-color: rgba(255,255,255,0.95);
    color: black;
    border-radius: 12px;
    padding: 14px;
    font-size: 18px;
    border: none;
}

.stButton button {
    width: 100%;
    background: linear-gradient(to right, #00c6ff, #0072ff);
    color: white;
    border-radius: 12px;
    height: 52px;
    font-size: 20px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background: linear-gradient(to right, #0072ff, #00c6ff);
    color: white;
}

.chat-box {
    background-color: rgba(255,255,255,0.12);
    padding: 20px;
    border-radius: 15px;
    margin-top: 20px;
    font-size: 20px;
    color: white;
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.2);
}

.welcome-box {
    background-color: rgba(255,255,255,0.10);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 20px;
    margin-top: 20px;
    margin-bottom: 25px;
    color: white;
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.2);
}

.question-label {
    color: white;
    font-size: 22px;
    font-weight: bold;
    margin-bottom: 5px;
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("🤖 AI FAQ Chatbot")

# Chatbot Images
col1, col2, col3 = st.columns(3)

with col1:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/4712/4712109.png",
        width=130
    )

with col2:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/8649/8649595.png",
        width=130
    )

with col3:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/8943/8943377.png",
        width=130
    )

# Welcome Box
st.markdown("""
<div class="welcome-box">
✨ Welcome to the AI FAQ Chatbot ✨<br><br>
Ask your questions and get instant answers using NLP and Machine Learning.
</div>
""", unsafe_allow_html=True)

# Question Label
st.markdown(
    "<div class='question-label'>Enter your question:</div>",
    unsafe_allow_html=True
)

# User Input
user_input = st.text_input(
    "",
    placeholder="Type your question here..."
)

# Send Button
if st.button("Send"):

    if user_input:

        response = chatbot_response(user_input)

        st.markdown(f"""
        <div class="chat-box">
        <b>🧑 You:</b> {user_input}
        <br><br>
        <b>🤖 Chatbot:</b> {response}
        </div>
        """, unsafe_allow_html=True)
