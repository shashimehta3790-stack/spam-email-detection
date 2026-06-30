"""
Spam Email Detection - Prediction Script
Loads the trained model and classifies any new email/SMS text as Spam or Not Spam.

Usage:
    python3 predict.py "your email text here"
"""
import sys
import re
import pickle

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_model():
    with open("spam_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict(text, model, vectorizer):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    confidence = proba[classes.index(pred)]
    return pred, confidence

if __name__ == "__main__":
    model, vectorizer = load_model()

    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:])
        label, conf = predict(email_text, model, vectorizer)
        print(f"\nInput: {email_text}")
        print(f"Prediction: {label.upper()}  (confidence: {conf*100:.1f}%)")
    else:
        # Interactive demo mode with sample test cases
        samples = [
            "Congratulations! You have won a free vacation, click here to claim now",
            "Hey, can you send me the meeting notes from yesterday?",
            "URGENT: verify your bank account immediately to avoid suspension",
            "Let's grab lunch tomorrow around 1pm, does that work for you?",
        ]
        print("Running demo predictions on sample messages:\n")
        for s in samples:
            label, conf = predict(s, model, vectorizer)
            print(f"[{label.upper():4}] ({conf*100:.1f}%)  {s}")
