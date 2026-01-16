import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, classification_report
from preprocess import clean_text

# Load saved model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load dataset
df = pd.read_csv("data/spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

# Preprocess
df['text'] = df['text'].apply(clean_text)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Vectorize
X = vectorizer.transform(df['text'])
y = df['label']

# Predict
y_pred = model.predict(X)

# Evaluation
print("Accuracy:", accuracy_score(y, y_pred))
print("\nClassification Report:\n")
print(classification_report(y, y_pred))
