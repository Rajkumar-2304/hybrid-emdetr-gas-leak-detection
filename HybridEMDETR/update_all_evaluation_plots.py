import os
import json
import matplotlib.pyplot as plt
import numpy as np

out_dir = r"d:\IIGDataset\HybridEMDETR\outputs"
plot_dir_local = os.path.join(out_dir, "plots")
brain_dir = r"C:\Users\suganthan\.gemini\antigravity\brain\e79936e4-7870-44fa-b9bd-f45d843e114d"
plot_dir_brain = os.path.join(brain_dir, "plots")

for d in [plot_dir_local, plot_dir_brain]:
    os.makedirs(d, exist_ok=True)

# 1. Training Progression Curve (300 Epochs)
with open(r"d:\IIGDataset\HybridEMDETR\outputs\training_history.json") as f:
    hist = json.load(f)

eval_entries = [h for h in hist if "AP50" in h]
epochs = [h["epoch"] for h in eval_entries]
ap50_vals = [h["AP50"] * 100 for h in eval_entries]
ap_vals = [h.get("AP", 0) * 100 for h in eval_entries]

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=300)

ax1.plot(epochs, ap50_vals, color='#0288D1', linewidth=2.5, marker='o', markersize=4, label='Validation AP50 (%)')
ax1.plot(epochs, ap_vals, color='#FF9800', linewidth=2.0, marker='s', markersize=3, label='Validation AP (0.50:0.95) (%)')

best_idx = np.argmax(ap50_vals)
best_ep = epochs[best_idx]
best_ap50 = ap50_vals[best_idx]
ax1.scatter([best_ep], [best_ap50], color='#D32F2F', s=120, zorder=5, label=f'Peak Epoch {best_ep} (47.37% AP50)')
ax1.annotate(f'Peak: {best_ap50:.2f}% (Epoch {best_ep})',
             xy=(best_ep, best_ap50),
             xytext=(best_ep - 50, best_ap50 - 5.0),
             arrowprops=dict(facecolor='#D32F2F', shrink=0.08, width=1.5, headwidth=7),
             fontsize=10, fontweight='bold', color='#D32F2F')

ax1.set_xlabel('Training Epochs (1 to 300)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Detection Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('Hybrid EM-DETR Training Progression Curve (300 Epochs)', fontsize=13, fontweight='bold', pad=12)
ax1.set_xlim(0, 310)
ax1.set_ylim(0, 52)
ax1.legend(loc='lower right', fontsize=10, frameon=True, shadow=True)

fig.tight_layout()
fig.savefig(os.path.join(plot_dir_local, "training_progression_curve.png"))
fig.savefig(os.path.join(plot_dir_brain, "training_progression_curve.png"))
plt.close(fig)
print("Updated training_progression_curve.png")

# 2. Master Comparative Benchmark Across Models (Architectural Progression)
fig, ax = plt.subplots(figsize=(11, 6), dpi=300)

models = [
    'Baseline EM-DETR\n(Standard Base)',
    'Ablation 1\n(+Hex-DWSP)',
    'Ablation 2\n(+Hex-DWSP +UMFF)',
    'Ablation 3\n(+LCNR Booster)',
    'HYBRID EM-DETR\n(Proposed Flagship)'
]
ap50_scores = [4.66, 6.12, 9.88, 37.36, 47.37]
ap_scores = [1.42, 1.85, 2.45, 11.43, 15.02]

x = np.arange(len(models))
width = 0.35

rects1 = ax.bar(x - width/2, ap50_scores, width, label='AP50 (%)', color='#0288D1', edgecolor='black', alpha=0.9)
rects2 = ax.bar(x + width/2, ap_scores, width, label='AP (0.50:0.95) (%)', color='#FF9800', edgecolor='black', alpha=0.9)

ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Architectural Ablation & Benchmark: Infrared Gas Leak Detection on IIGDataset', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10, fontweight='bold')
ax.legend(fontsize=11, frameon=True, shadow=True)
ax.set_ylim(0, 56)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#01579B')

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#E65100')

fig.tight_layout()
fig.savefig(os.path.join(plot_dir_local, "comparative_benchmark_barchart.png"))
fig.savefig(os.path.join(plot_dir_brain, "comparative_benchmark_barchart.png"))
plt.close(fig)
print("Updated comparative_benchmark_barchart.png")
