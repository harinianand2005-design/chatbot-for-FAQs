import json
import nltk
import string
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

# Load FAQs
with open("faqs.json", "r") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Casual responses
greetings = ["hi", "hello", "hey", "good morning", "good evening"]
greeting_replies = [
    "Hey there! 😊 How can I help you today?",
    "Hi! 👋 Ask me anything about admissions.",
    "Hello! I'm here to help you."
]

thanks_words = ["thanks", "thank you", "thx"]
thanks_replies = [
    "You're welcome! 😊",
    "Glad I could help!",
    "Anytime! 👍"
]

fallback_replies = [
    "Hmm 🤔 I didn’t quite get that. Could you rephrase?",
    "Sorry, I’m not sure about that. Try asking about admission, hostel, or eligibility.",
    "Can you ask that in a different way?"
]

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

clean_questions = [clean_text(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(clean_questions)

print("🤖 Hey! I'm your FAQ Chatbot. Type 'exit' to leave.")

while True:
    user_input = input("\nYou: ").strip().lower()

    if user_input == "exit":
        print("Chatbot: Bye! Have a great day 😊")
        break

    # Greetings
    if any(word in user_input for word in greetings):
        print("Chatbot:", random.choice(greeting_replies))
        continue

    # Thanks
    if any(word in user_input for word in thanks_words):
        print("Chatbot:", random.choice(thanks_replies))
        continue

    # FAQ matching
    user_input_clean = clean_text(user_input)
    user_vector = vectorizer.transform([user_input_clean])
    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match = similarity.argmax()
    best_score = similarity[0][best_match]

    if best_score < 0.2:
        print("Chatbot:", random.choice(fallback_replies))
    else:
        print("Chatbot:", answers[best_match])