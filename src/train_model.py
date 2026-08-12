import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# 1. Load dataset
# -----------------------------

df = pd.read_csv("data/train.csv")

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nMissing values:")
print(df.isnull().sum().sum())


# -----------------------------
# 2. Separate features/target
# -----------------------------

X = df.drop("Activity", axis=1)

encoder = LabelEncoder()
y = encoder.fit_transform(df["Activity"])


# -----------------------------
# 3. Train-test split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------
# 4. Train model
# -----------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# -----------------------------
# 5. Evaluate
# -----------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)


# -----------------------------
# 6. Save models
# -----------------------------

os.makedirs("models", exist_ok=True)

with open("models/activity_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("models/label_encoder.pkl", "wb") as file:
    pickle.dump(encoder, file)


print("\nModels saved successfully!")