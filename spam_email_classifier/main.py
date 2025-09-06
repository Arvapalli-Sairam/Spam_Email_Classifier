# spam_email_classifier.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Sample dataset (no external CSV required)
data = {
    'text': [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now.",
        "Dear friend, can we meet tomorrow for lunch?",
        "Limited time offer! Get 50% off on all products. Buy now!",
        "Hi Mom, just wanted to check on you. How are you feeling today?",
        "URGENT! Your account has been compromised. Verify your account immediately.",
        "Hey, are we still going to the movie tonight?",
        "Winner! You have been selected for a free cruise to Bahamas. Respond now!",
        "Don't forget to bring the documents for the meeting.",
        "Get cheap meds online without prescription. Order now!",
        "Good morning! Hope you have a great day ahead."
    ],
    'label': [
        'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham'
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

# Vectorize text data
vectorizer = TfidfVectorizer()
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vectors, y_train)

# Predictions
y_pred = model.predict(X_test_vectors)

# Evaluation
print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test on new emails
new_emails = [
    "Congratulations! You have won a lottery. Claim your prize.",
    "Can you send me the notes from yesterday's class?"
]

new_vectors = vectorizer.transform(new_emails)
predictions = model.predict(new_vectors)
print("\n--- New Email Predictions ---")
for email, label in zip(new_emails, predictions):
    print(f"Email: '{email}' => Prediction: {label}")

# Instructions to run the script:
# 1. Save this file as spam_email_classifier.py
# 2. Install dependencies: pip install pandas scikit-learn
# 3. Run: python spam_email_classifier.py
