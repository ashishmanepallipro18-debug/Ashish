"""
model.py — Train and save the Random Forest classifier
Run this ONCE before starting the Streamlit app:
    python model.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle

print("=" * 50)
print("  Training AI Model — Customer Rating Predictor")
print("=" * 50)

# ── Load Data ──
df = pd.read_csv('cleaned_sales.csv')
print(f"\n✅ Loaded {len(df)} rows of data")

# ── Create target label ──
df['HighRating'] = (df['Rating'] >= 7).astype(int)
high = df['HighRating'].sum()
print(f"   High ratings (≥7): {high} | Low ratings: {len(df) - high}")

# ── Encode text columns ──
le = LabelEncoder()
for col in ['Branch', 'City', 'Customer type', 'Gender', 'Product line', 'Payment']:
    df[col] = le.fit_transform(df[col])

# ── Select features ──
features = ['Branch', 'City', 'Customer type', 'Gender',
            'Product line', 'Payment', 'Unit price', 'Quantity', 'Total']
X = df[features]
y = df['HighRating']

# ── Train / Test Split ──
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\n✅ Train size: {len(X_train)} | Test size: {len(X_test)}")

# ── Train Model ──
print("\n⏳ Training Random Forest (100 trees)...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ── Evaluate ──
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {acc:.2%}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['Low Rating', 'High Rating']))

# ── Feature Importance ──
importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
print("📊 Feature Importance:")
for feat, imp in importances:
    bar = '█' * int(imp * 50)
    print(f"   {feat:<20} {bar} {imp:.3f}")

# ── Save Model ──
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n✅ model.pkl saved successfully!")
print("   Now run: streamlit run app.py")
