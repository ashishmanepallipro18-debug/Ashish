"""
explore.py — Quick data exploration script
Run this to understand your dataset before building the dashboard:
    python explore.py
"""

import pandas as pd

print("=" * 55)
print("  Data Exploration — Supermarket Sales Dataset")
print("=" * 55)

df = pd.read_csv('supermarket_sales.csv')

print(f"\n📦 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n📋 Columns:")
for col in df.columns:
    print(f"   • {col} ({df[col].dtype})")

print("\n🔍 First 5 rows:")
print(df.head().to_string())

print("\n❓ Missing values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   None! Clean dataset ✅")
else:
    print(missing[missing > 0])

print("\n📊 Numeric summary:")
print(df.describe().round(2).to_string())

print("\n🏙️  Sales by City:")
print(df.groupby('City')['Total'].agg(['sum', 'count', 'mean']).round(2))

print("\n🛒 Sales by Product Line:")
print(df.groupby('Product line')['Total'].sum().sort_values(ascending=False).round(2))

print("\n💳 Payment Methods:")
print(df['Payment'].value_counts())

print("\n⭐ Rating Stats:")
print(f"   Min: {df['Rating'].min()} | Max: {df['Rating'].max()} | Avg: {df['Rating'].mean():.2f}")
high = (df['Rating'] >= 7).sum()
print(f"   High ratings (≥7): {high} ({high/len(df):.1%})")

# Save cleaned version
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month_name()
df['Day']   = df['Date'].dt.day_name()
df.to_csv('cleaned_sales.csv', index=False)
print("\n✅ cleaned_sales.csv saved!")
