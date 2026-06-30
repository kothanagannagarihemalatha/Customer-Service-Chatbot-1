import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Customer Service Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Customer Service Chatbot")

st.write(
    "Ask me anything about orders, refunds, shipping, accounts and more."
)

data = pd.read_csv("faq.csv", sep="|")

questions = data["Question"]

answers = data["Answer"]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(questions)

user_input = st.text_input(
    "Type your question"
)

if st.button("Send"):

    user_vector = vectorizer.transform(
        [user_input]
    )

    similarity = cosine_similarity(
        user_vector,
        X
    )

    best_match = similarity.argmax()

    confidence = similarity[0][best_match]

    st.subheader("🤖 Chatbot Reply")

    if confidence > 0.25:

        st.success(
            answers[best_match]
        )

        st.info(
            f"Confidence : {confidence*100:.2f}%"
        )

    else:

        st.warning(
            "Sorry, I could not understand your question."
        )
