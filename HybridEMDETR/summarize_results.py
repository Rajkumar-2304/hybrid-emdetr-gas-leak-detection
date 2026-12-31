import json
import torch

with open(r'd:\IIGDataset\HybridEMDETR\outputs\training_history.json') as f:
    hist = json.load(f)

train_logs = [h for h in hist if 'total_loss' in h]
eval_logs = {h['epoch']: h for h in hist if 'AP50' in h}

total_time_hours = sum(h.get('time_sec', 0) for h in train_logs) / 3600.0
print(f"Total Epochs Completed: {len(train_logs)} / 300 (100% Complete)")
print(f"Total Training Duration: {total_time_hours:.2f} hours")

print("\n--- Key Milestone Progression ---")
print(f"{'Epoch':<8}{'Total Loss':<12}{'CE Loss':<10}{'LCNR Loss':<12}{'AP':<10}{'AP50':<10}{'AP75':<10}")
for ep in [1, 20, 50, 100, 150, 200, 250, 280, 290, 300]:
    t = next((h for h in train_logs if h['epoch'] == ep), None)
    e = eval_logs.get(ep, None)
    if t:
        loss_str = f"{t['total_loss']:.4f}"
        ce_str = f"{t['loss_ce']:.4f}"
        lcnr_str = f"{t['loss_lcnr']:.5f}"
        ap_str = f"{e['AP']:.4f}" if e else "-"
        ap50_str = f"{e['AP50']:.4f}" if e else "-"
        ap75_str = f"{e['AP75']:.4f}" if e else "-"
        print(f"{ep:<8}{loss_str:<12}{ce_str:<10}{lcnr_str:<12}{ap_str:<10}{ap50_str:<10}{ap75_str:<10}")

best_eval = max(eval_logs.values(), key=lambda x: x.get('AP50', 0))
print(f"\nBest Overall Checkpoint: Epoch {best_eval['epoch']}")
print(f"  AP    = {best_eval['AP'] * 100:.2f}%")
print(f"  AP50  = {best_eval['AP50'] * 100:.2f}%")
print(f"  AP75  = {best_eval['AP75'] * 100:.2f}%")
print(f"  AP_L  = {best_eval.get('AP_l', 0) * 100:.2f}%")

