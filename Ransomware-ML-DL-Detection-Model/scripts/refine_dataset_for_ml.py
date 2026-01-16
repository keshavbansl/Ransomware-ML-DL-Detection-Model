import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Step 1: Load the dataset
df = pd.read_csv("dataset/final_dataset.csv")

# Step 2: Drop unhelpful columns
columns_to_drop = ['md5', 'sha1']  # Drop more if needed
df.drop(columns=columns_to_drop, errors='ignore', inplace=True)

# Step 3: Encode the 'Family' column as target
le = LabelEncoder()
df['Family_encoded'] = le.fit_transform(df['Family'])

# Convert hex strings like '0x2b66' to integers (if any)
for col in df.columns:
    if df[col].dtype == object and df[col].str.startswith("0x").any():
        try:
            df[col] = df[col].apply(lambda x: int(x, 16) if isinstance(x, str) and x.startswith("0x") else x)
        except Exception as e:
            print(f"⚠️ Skipping column '{col}' due to conversion error: {e}")

# Keep only numeric columns to avoid string conversion errors
df = df.select_dtypes(include=['number'])

# Step 4: Separate features and label
X = df.drop(columns=['Family', 'Class', 'Category', 'Family_encoded'], errors='ignore')
y = df['Family_encoded']

# Step 5: Split into train/test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 6: Save preprocessed sets (optional)
X_train.to_csv("dataset/X_train.csv", index=False)
X_test.to_csv("dataset/X_test.csv", index=False)
y_train.to_csv("dataset/y_train.csv", index=False)
y_test.to_csv("dataset/y_test.csv", index=False)

# Save label mapping for reference
label_map = dict(zip(le.classes_, le.transform(le.classes_)))
pd.Series(label_map).to_csv("dataset/family_label_map.csv")

print("✅ Dataset refined and train/test sets saved successfully.")
