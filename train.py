"""
Spam Email Detection - Training Script
Trains a real Naive Bayes classifier on labeled email/SMS text data
and saves the trained model + vectorizer for reuse.
"""
import re
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load dataset
df = pd.read_csv("dataset.csv")
print(f"Loaded {len(df)} samples ({(df.label=='spam').sum()} spam, {(df.label=='ham').sum()} ham)")

# 2. Simple text cleaning (no external NLTK download needed)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)

# 4. TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_vec)
print("\n--- Evaluation on test set ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"Recall   : {recall_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"F1-score : {f1_score(y_test, y_pred, pos_label='spam'):.2f}")
print("\nConfusion Matrix (rows=actual, cols=predicted) [ham, spam]:")
print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))

# 7. Save model + vectorizer
with open("spam_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and vectorizer saved as spam_model.pkl and vectorizer.pkl")
