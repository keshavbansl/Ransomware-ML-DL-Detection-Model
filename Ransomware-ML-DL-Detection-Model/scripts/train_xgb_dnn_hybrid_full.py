import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# === Load Data ===
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")
y_train = pd.read_csv("dataset/y_train.csv").values.ravel()
y_test = pd.read_csv("dataset/y_test.csv").values.ravel()

# === Scale Features for DNN ===
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Encode Labels for DNN ===
num_classes = len(np.unique(y_train))
y_train_cat = to_categorical(y_train, num_classes=num_classes)

# === Step 1: Train XGBoost ===
print("📦 Training XGBoost...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_train, y_train)
xgb_probs = xgb_model.predict_proba(X_test)

# === Step 2: Train DNN ===
print("🧠 Training DNN...")
dnn_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')
])
dnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
dnn_model.fit(
    X_train_scaled, y_train_cat,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)
dnn_probs = dnn_model.predict(X_test_scaled)

# === Step 3: Hybrid Prediction ===
hybrid_probs = 0.5 * xgb_probs + 0.5 * dnn_probs
hybrid_preds = np.argmax(hybrid_probs, axis=1)

# === Step 4: Evaluation ===
accuracy = accuracy_score(y_test, hybrid_preds)
precision = precision_score(y_test, hybrid_preds, average='macro', zero_division=0)
recall = recall_score(y_test, hybrid_preds, average='macro', zero_division=0)
f1 = f1_score(y_test, hybrid_preds, average='macro', zero_division=0)

print("\n🔗 XGBoost + DNN Hybrid Model Evaluation:")
print(f"✅ Accuracy:  {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall:    {recall:.4f}")
print(f"✅ F1 Score:  {f1:.4f}")
