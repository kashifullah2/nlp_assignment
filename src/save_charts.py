import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Load data
with open('results.json', 'r') as f:
    results = json.load(f)
df = pd.DataFrame(results)

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'

# 1. Comparison Bar Chart
plt.figure(figsize=(10, 6))
df_melted = df.melt(id_vars='Technique', value_vars=['Accuracy', 'F1-Score'])
ax = sns.barplot(data=df_melted, x='Technique', y='value', hue='variable', palette=['#4f46e5', '#a5b4fc'])
plt.title('Performance Comparison: Accuracy vs F1-Score', fontsize=14, fontweight='bold', pad=20)
plt.ylim(0, 1.1)
plt.ylabel('Score')
plt.xlabel('Extraction Technique')
plt.xticks(rotation=15)
plt.legend(title='Metric', frameon=True, facecolor='white')
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f'{p.get_height():.2f}', 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha = 'center', va = 'center', 
                   xytext = (0, 9), 
                   textcoords = 'offset points',
                   fontsize=9)
plt.tight_layout()
plt.savefig('comparison_chart.png', dpi=300)
plt.close()

# 2. Precision/Recall Radar-like chart (using grouped bar for simplicity and clarity)
plt.figure(figsize=(10, 6))
df_metrics = df.melt(id_vars='Technique', value_vars=['Precision', 'Recall'])
sns.lineplot(data=df_metrics, x='Technique', y='value', hue='variable', marker='o', linewidth=2.5, palette=['#ef4444', '#10b981'])
plt.title('Precision and Recall Stability Across Techniques', fontsize=14, fontweight='bold', pad=20)
plt.ylim(0, 1.1)
plt.ylabel('Score')
plt.xticks(rotation=15)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('metrics_dist.png', dpi=300)
plt.close()

print("Charts saved as comparison_chart.png and metrics_dist.png")
