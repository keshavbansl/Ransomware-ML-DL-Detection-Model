import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# === Load dataset ===
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")
y_train = pd.read_csv("dataset/y_train.csv").values.ravel()
y_test = pd.read_csv("dataset/y_test.csv").values.ravel()
num_classes = len(np.unique(y_train))

# === 1. Train Random Forest ===
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_probs = rf_model.predict_proba(X_test)
print("✅ Random Forest trained.")

# === 2. Train XGBoost ===
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train, y_train)
xgb_probs = xgb_model.predict_proba(X_test)
print("✅ XGBoost trained.")

# === 3. Train DNN ===
# Scale features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# One-hot encode labels for DNN
y_train_cat = to_categorical(y_train, num_classes=num_classes)

# Build and train DNN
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
    verbose=0
)
dnn_probs = dnn_model.predict(X_test_scaled)
print("✅ DNN trained.")

# === 4. Stack Probabilities ===
stacked_features = np.concatenate([rf_probs, xgb_probs, dnn_probs], axis=1)

# === 5. Meta Classifier (Logistic Regression) ===
meta_model = LogisticRegression(max_iter=1000)
meta_model.fit(stacked_features, y_test)
final_preds = meta_model.predict(stacked_features)

# === 6. Evaluate Stacked Model ===
accuracy = accuracy_score(y_test, final_preds)
precision = precision_score(y_test, final_preds, average='macro', zero_division=0)
recall = recall_score(y_test, final_preds, average='macro', zero_division=0)
f1 = f1_score(y_test, final_preds, average='macro', zero_division=0)

print("\n🤖 Final Stacked Ensemble Performance (RF + XGB + DNN):")
print(f"✅ Accuracy:  {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall:    {recall:.4f}")
print(f"✅ F1 Score:  {f1:.4f}")