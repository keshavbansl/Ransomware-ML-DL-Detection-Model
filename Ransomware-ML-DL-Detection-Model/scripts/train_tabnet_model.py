import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pytorch_tabnet.tab_model import TabNetClassifier
import torch

# === Load Data ===
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")
y_train = pd.read_csv("dataset/y_train.csv").values.ravel()
y_test = pd.read_csv("dataset/y_test.csv").values.ravel()

# === Normalize ===
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Encode Labels ===
label_encoder = LabelEncoder()
y_train_enc = label_encoder.fit_transform(y_train)
y_test_enc = label_encoder.transform(y_test)

# === Train TabNet ===
clf = TabNetClassifier()
clf.fit(
    X_train_scaled, y_train_enc,
    eval_set=[(X_test_scaled, y_test_enc)],
    max_epochs=100,
    patience=20,
    batch_size=1024,
    virtual_batch_size=128,
    num_workers=0,
    drop_last=False
)

# === Predict ===
preds = clf.predict(X_test_scaled)

# === Evaluate ===
accuracy = accuracy_score(y_test_enc, preds)
precision = precision_score(y_test_enc, preds, average='macro', zero_division=0)
recall = recall_score(y_test_enc, preds, average='macro', zero_division=0)
f1 = f1_score(y_test_enc, preds, average='macro', zero_division=0)

print("\n🧠 TabNet Model Evaluation:")
print(f"✅ Accuracy:  {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall:    {recall:.4f}")
print(f"✅ F1 Score:  {f1:.4f}")
