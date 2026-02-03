import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# App title
st.title("📩 Spam Message Detector AI")

# Training data
data = {
    "message": [
        "Win a free iPhone",
        "Free prize waiting for you",
        "Limited time offer claim now",
        "Congratulations you won money",
        "Click here to get reward",
        "Hey how are you",
        "Let's meet tomorrow",
        "Are you coming today",
        "Call me when free",
        "See you at dinner"
    ],
    "label": [
        1, 1, 1, 1, 1,
        0, 0, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

# Train model
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]

model = MultinomialNB()
model.fit(X, y)

# User input
user_input = st.text_input("Enter a message:")

# Predict button
if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)

        if prediction[0] == 1:
            st.error("🚫 This message is SPAM")
        else:
            st.success("✅ This message is NOT spam")
