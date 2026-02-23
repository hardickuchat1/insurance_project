#!/usr/bin/env python3"""
setup_and_run.py — One-click project setup
Insurance Claim Prediction (MCA Project)

Run this file to:
  1. Generate the dataset
  2. Train all models
  3. Run EDA analysis
  4. Start the Flask web app

Usage: python setup_and_run.py
"""
import os
import sys

print("=" * 60)
print("  INSURANCE CLAIM PREDICTION — MCA AI PROJECT")
print("  One-Click Setup & Launch")
print("=" * 60)

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('static/charts', exist_ok=True)

# Step 1: Generate dataset
print("\n[1/4] Generating Dataset...")
os.chdir('data')
exec(open('generate_dataset.py').read())
os.chdir('..')

# Step 2: Train models
print("\n[2/4] Training Models...")
from train_model import train_all
train_all()

# Step 3: EDA
print("\n[3/4] Running EDA...")
try:
    exec(open('eda.py').read())
except Exception as e:
    print(f"  EDA skipped: {e}")

# Step 4: Launch app
print("\n[4/4] Starting Flask Application...")
print("  ✓ Open http://localhost:5000 in your browser")
print("  ✓ Press Ctrl+C to stop\n")
os.system('python app.py')
