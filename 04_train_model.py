import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

# Load prepared data
data = pd.read_csv("data/model_data.csv")

print("DATA LOADED")
print("Shape:", data.shape)

# Separate features and target
X = data["ml_text"].fillna("")
y = data["target"]

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Build machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )
    ),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        )
    )
])

# Train model
print("\nTRAINING MODEL...")
model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("\nMODEL PERFORMANCE")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["NOT FIT", "FIT"]
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# Create models folder
os.makedirs("models", exist_ok=True)

# Save trained model
joblib.dump(model, "models/resume_classifier.joblib")

print("\nMODEL SAVED SUCCESSFULLY!")