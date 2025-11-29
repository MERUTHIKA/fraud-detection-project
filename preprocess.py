import pandas as pd
import numpy as np
import os

# Paths
RAW_PATH = "data/raw/fraud_detection_dataset_LLM.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(RAW_PATH)

# ----- BASIC INFO -----
print("Before cleaning:", df.shape)
print(df.head())

# ----- MISSING VALUES -----
df['kyc_verified'] = df['kyc_verified'].fillna('No')

if df['account_age_days'].isna().sum() > 0:
    df['account_age_days'] = df['account_age_days'].fillna(df['account_age_days'].median())

df = df.dropna(subset=['transaction_amount'])  # drop if null

# ----- CLEANING & FORMATTING -----
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df = df.dropna(subset=['timestamp'])

df['transaction_amount'] = (
    df['transaction_amount']
    .astype(str)
    .str.replace(',', '')
    .str.strip()
)
df['transaction_amount'] = pd.to_numeric(df['transaction_amount'], errors='coerce')
df = df.dropna(subset=['transaction_amount'])

# ----- ENCODING -----
df['kyc_verified'] = df['kyc_verified'].str.lower().map({'yes': 1, 'no': 0})
df['channel'] = df['channel'].str.upper()

# Create dummy columns
df = pd.get_dummies(df, columns=['channel'], prefix='ch')

# ----- DATETIME FEATURES -----
df['hour'] = df['timestamp'].dt.hour
df['weekday'] = df['timestamp'].dt.weekday
df['is_weekend'] = df['weekday'].isin([5, 6]).astype(int)

# ----- FINAL CHECK -----
print("After cleaning:", df.shape)
print(df.head())

# Save cleaned file
OUTPUT_FILE = f"{OUT_DIR}/clean_transactions.csv"
df.to_csv(OUTPUT_FILE, index=False)

print("Cleaned dataset saved at:", OUTPUT_FILE)
