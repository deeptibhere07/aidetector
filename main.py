import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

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

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model and vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model and Vectorizer saved successfully!")
