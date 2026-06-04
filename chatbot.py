import json
import random
import string
import nltk

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download NLTK data (only first time)
nltk.download('punkt')

# Initialize stemmer
stemmer = PorterStemmer()

# -------------------------------
# 🔧 Preprocessing Functions
# -------------------------------

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    tokens = [stemmer.stem(word) for word in tokens]
    return tokens

def preprocess_text(text):
    return " ".join(preprocess(text))


# -------------------------------
# 📂 Load intents.json
# -------------------------------

with open("intents.json") as file:
    data = json.load(file)

texts = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        texts.append(preprocess_text(pattern))
        labels.append(intent["tag"])


# -------------------------------
# 🔢 TF-IDF Vectorization
# -------------------------------

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)


# -------------------------------
# 🤖 Train Model
# -------------------------------

model = LogisticRegression()
model.fit(X, labels)


# -------------------------------
# 🎯 Predict Intent
# -------------------------------

def predict_intent(user_input):
    processed = preprocess_text(user_input)
    vec = vectorizer.transform([processed])
    return model.predict(vec)[0]


# -------------------------------
# 💬 Get Response
# -------------------------------

def get_response(tag):
    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])


# -------------------------------
# 🔁 Chat Loop
# -------------------------------

print("🤖 Chatbot is running! Type 'exit' to quit.\n")

print("🤖 Chatbot is running! Type 'exit' to quit.\n")
print("You can ask me things like:")
print("- Say hello")
print("- Ask for study tips")
print("- Ask for motivation")
print("- Ask for a joke")
print("- Ask about programming")
print("- Ask for career advice\n")  

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    try:
        tag = predict_intent(user_input)
        response = get_response(tag)
        print("Bot:", response)
    except:
        print("Bot: Sorry, I didn't understand that.")

      