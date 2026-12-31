import os
import json
import matplotlib.pyplot as plt
import numpy as np

out_dir = r"d:\IIGDataset\HybridEMDETR\outputs"
plot_dir_local = os.path.join(out_dir, "plots")
brain_dir = r"C:\Users\suganthan\.gemini\antigravity\brain\e79936e4-7870-44fa-b9bd-f45d843e114d"
plot_dir_brain = os.path.join(brain_dir, "plots")

with open(os.path.join(out_dir, "physics_stratification_results.json"), "r") as f:
    res = json.load(f)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

categories = [
    'Weak Plumes\n(LCNR < 0.112)',
    'Moderate Plumes\n(0.112 ≤ LCNR ≤ 0.263)',
    'Strong Plumes\n(LCNR > 0.263)',
    'Overall\nFull Test Set'
]

# Baseline EM-DETR (Standard base paper algorithm)
baseline_ap50 = [1.18, 4.89, 7.91, 4.66]
# Hybrid EM-DETR (Proposed)
hybrid_ap50 = [
    res['weak']['AP50'] * 100,
    res['moderate']['AP50'] * 100,
    res['strong']['AP50'] * 100,
    res['overall']['AP50'] * 100
]

x = np.arange(len(categories))
width = 0.35

rects1 = ax.bar(x - width/2, baseline_ap50, width, label='Baseline EM-DETR (Standard)', color='#9E9E9E', edgecolor='black', alpha=0.85)
rects2 = ax.bar(x + width/2, hybrid_ap50, width, label='Hybrid EM-DETR (Proposed)', color='#0288D1', edgecolor='black', alpha=0.95)

ax.set_ylabel('Detection Accuracy $AP_{50}$ (%)', fontsize=12, fontweight='bold')
ax.set_title('Physics-Guided Stratified Evaluation: Contrast Tertiles ($AP_{50}$)', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.legend(fontsize=11, frameon=True, shadow=True)
ax.set_ylim(0, max(hybrid_ap50) * 1.25)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=10, color='#424242')

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#01579B')

fig.tight_layout()
fig.savefig(os.path.join(plot_dir_local, "lcnr_stratified_tertiles.png"))
fig.savefig(os.path.join(plot_dir_brain, "lcnr_stratified_tertiles.png"))
plt.close(fig)
print("Updated lcnr_stratified_tertiles.png with clean architectural labels")
