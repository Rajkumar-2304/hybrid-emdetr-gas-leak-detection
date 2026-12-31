import os
import matplotlib.pyplot as plt
import numpy as np

out_dir = r"d:\IIGDataset\HybridEMDETR_NoSCASM\outputs\plots"
brain_dir = r"C:\Users\suganthan\.gemini\antigravity\brain\e79936e4-7870-44fa-b9bd-f45d843e114d\plots"
os.makedirs(out_dir, exist_ok=True)
os.makedirs(brain_dir, exist_ok=True)

categories = ['Weak Plumes\n(<0.112)', 'Moderate Plumes\n(0.112-0.263)', 'Strong Plumes\n(>0.263)', 'Overall\nFull Test Set']

with_scasm = [35.28, 34.07, 34.17, 47.37]
no_scasm = [36.36, 33.13, 36.32, 48.72]

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

x = np.arange(len(categories))
width = 0.35

rects1 = ax.bar(x - width/2, with_scasm, width, label='With SCASM (Channel Suppression)', color='#78909C', edgecolor='black', alpha=0.9)
rects2 = ax.bar(x + width/2, no_scasm, width, label='Without SCASM (Direct UMFF -> Decoder)', color='#2E7D32', edgecolor='black', alpha=0.95)

ax.set_ylabel('Detection Accuracy $AP_{50}$ (%)', fontsize=12, fontweight='bold')
ax.set_title('Ablation Study: Impact of SCASM Channel Suppression on Gas Leak Detection', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.legend(fontsize=11, frameon=True, shadow=True)
ax.set_ylim(0, 56)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=10, color='#37474F')

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1B5E20')

fig.tight_layout()
fig.savefig(os.path.join(out_dir, "scasm_ablation_comparison.png"))
fig.savefig(os.path.join(brain_dir, "scasm_ablation_comparison.png"))
plt.close(fig)
print("Saved scasm_ablation_comparison.png successfully.")
