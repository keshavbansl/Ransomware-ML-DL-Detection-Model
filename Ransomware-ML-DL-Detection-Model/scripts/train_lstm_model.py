# train_lstm_model.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

import os

# ---------------- STEP 1: Load Data ----------------
dataset_path = os.path.join("dataset")
x_train_path = os.path.join(dataset_path, "X_train.csv")
x_test_path = os.path.join(dataset_path, "X_test.csv")
y_train_path = os.path.join(dataset_path, "y_train.csv")
y_test_path = os.path.join(dataset_path, "y_test.csv")

X_train = pd.read_csv(x_train_path)
X_test = pd.read_csv(x_test_path)
y_train = pd.read_csv(y_train_path).values.ravel()
y_test = pd.read_csv(y_test_path).values.ravel()

# ---------------- STEP 2: Normalize Features ----------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- STEP 3: Reshape for LSTM ----------------
# LSTM expects 3D input: (samples, time_steps, features)
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))


# # Debug print: Check label values before one-hot encoding
# print("✅ Min label:", y_train.min())
# print("✅ Max label:", y_train.max())
# print("✅ Unique labels:", np.unique(y_train))

# ---------------- STEP 4: One-hot Encode Labels ----------------
num_classes = len(np.unique(y_train))  # Automatically detect number of classes
y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_test_cat = to_categorical(y_test, num_classes=num_classes)


# ---------------- STEP 5: Build LSTM Model ----------------
model = Sequential([
    LSTM(64, input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')   # Output layer (26 ransomware families)
])

model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- STEP 6: Train Model ----------------
model.fit(X_train_lstm, y_train_cat, epochs=20, batch_size=32, validation_split=0.2)

# ---------------- STEP 7: Evaluate Model ----------------
y_pred_probs = model.predict(X_test_lstm)
y_pred = np.argmax(y_pred_probs, axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

# ---------------- STEP 8: Print Results ----------------
print("🔍 LSTM Deep Learning Model Evaluation")
print(f"Accuracy         : {accuracy:.4f}")
print(f"Precision (macro): {precision:.4f}")
print(f"Recall (macro)   : {recall:.4f}")
print(f"F1 Score (macro) : {f1:.4f}")
