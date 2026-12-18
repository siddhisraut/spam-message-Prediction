
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Display Dataset Information
print("Spam Message Detection Model")
print("--------------------------------")

print("Dataset Shape:", df.shape)
print("Dataset Columns:", df.columns.tolist())

# Select Message and Label Columns
df = df[["v2", "v1"]]

df.columns = ["message", "label"]

# Remove Missing Values
df = df.dropna()

# Convert Labels
df["label"] = df["label"].str.lower().str.strip()

# Separate Input and Output
X = df["message"]
y = df["label"]

# Convert Text into Numerical Data
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Model
model = MultinomialNB()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nTraining Data:", X_train.shape[0])
print("Testing Data:", X_test.shape[0])

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Model
pickle.dump(model, open("spam_model(1).pkl", "wb"))

# Save Vectorizer
pickle.dump(vectorizer, open("vectorizer(1).pkl", "wb"))

print("\nModel Saved Successfully!")
print("File Name: spam_model(1).pkl")
print("Vectorizer Saved Successfully!")
print("File Name: vectorizer(1).pkl")