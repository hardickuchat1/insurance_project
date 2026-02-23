"""
eda.py — Exploratory Data Analysis
Insurance Claim Prediction Project (MCA)
Generates all EDA charts and saves them as PNG files
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 120

os.makedirs('static/charts', exist_ok=True)
df = pd.read_csv('data/insurance_claims.csv')

print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.dtypes)
print(df.describe())

# 1. Class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Insurance Claim Dataset — EDA', fontsize=16, fontweight='bold')
labels = ['Approved', 'Rejected']
counts = df['claim_status'].value_counts()
axes[0].pie(counts, labels=labels, autopct='%1.1f%%',
            colors=['#4CAF50', '#F44336'], startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Claim Status Distribution')

sns.countplot(x='policy_type', hue='claim_status', data=df, ax=axes[1],
              palette={0: '#F44336', 1: '#4CAF50'})
axes[1].set_title('Approvals by Policy Type')
axes[1].set_xlabel('Policy Type')
axes[1].legend(['Rejected', 'Approved'])
plt.tight_layout()
plt.savefig('static/charts/eda_1_distribution.png')
plt.close()

# 2. Age & Claims distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df['age'], bins=20, kde=True, ax=axes[0], color='#1565C0')
axes[0].set_title('Age Distribution of Policyholders')
axes[0].set_xlabel('Age')
sns.boxplot(x='claim_status', y='claim_amount', data=df, ax=axes[1],
            palette={0: '#F44336', 1: '#4CAF50'})
axes[1].set_title('Claim Amount by Status')
axes[1].set_xticklabels(['Rejected', 'Approved'])
plt.tight_layout()
plt.savefig('static/charts/eda_2_demographics.png')
plt.close()

# 3. Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))
num_df = df.select_dtypes(include=np.number)
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='Blues',
            ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/charts/eda_3_correlation.png')
plt.close()

# 4. Incident analysis
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sev_order = ['Minor', 'Major', 'Total Loss']
approval_by_sev = df.groupby('incident_severity')['claim_status'].mean() * 100
approval_by_sev = approval_by_sev.reindex(sev_order)
axes[0].bar(sev_order, approval_by_sev, color=['#42A5F5', '#FF9800', '#F44336'], edgecolor='white', linewidth=2)
axes[0].set_title('Approval Rate by Severity')
axes[0].set_ylabel('Approval Rate (%)')
for i, v in enumerate(approval_by_sev):
    axes[0].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')

past_claims_rate = df.groupby('past_claims')['claim_status'].mean() * 100
axes[1].plot(past_claims_rate.index, past_claims_rate.values,
             marker='o', color='#1565C0', linewidth=2.5, markersize=8)
axes[1].set_title('Approval Rate vs Past Claims')
axes[1].set_xlabel('Number of Past Claims')
axes[1].set_ylabel('Approval Rate (%)')
axes[1].fill_between(past_claims_rate.index, past_claims_rate.values, alpha=0.15, color='#1565C0')
plt.tight_layout()
plt.savefig('static/charts/eda_4_incidents.png')
plt.close()

print("\n✓ EDA charts saved to static/charts/")
