import json

with open(r'd:\IIGDataset\HybridEMDETR\outputs\training_history.json') as f:
    hist = json.load(f)

train_map = {h['epoch']: h for h in hist if 'total_loss' in h}
eval_map = {h['epoch']: h for h in hist if 'AP50' in h}

print(f"{'Epoch':<7}{'TrainLoss':<12}{'BboxLoss':<11}{'GIoULoss':<11}{'CELoss':<10}{'LCNRLoss':<11}{'AP50':<9}{'AP':<9}{'LR':<10}")
for ep in range(150, 301, 10):
    t = train_map.get(ep, {})
    e = eval_map.get(ep, {})
    tl = f"{t.get('total_loss',0):.4f}"
    bl = f"{t.get('loss_bbox',0):.4f}"
    gl = f"{t.get('loss_giou',0):.4f}"
    ce = f"{t.get('loss_ce',0):.5f}"
    lc = f"{t.get('loss_lcnr',0):.5f}"
    ap50 = f"{e.get('AP50',0)*100:.2f}%" if e else "-"
    ap = f"{e.get('AP',0)*100:.2f}%" if e else "-"
    lr = f"{t.get('lr',0):.2e}"
    print(f"{ep:<7}{tl:<12}{bl:<11}{gl:<11}{ce:<10}{lc:<11}{ap50:<9}{ap:<9}{lr:<10}")

# Look at last 10 individual epochs to see gradient of loss
print("\n--- Last 10 Consecutive Epochs (291 to 300) ---")
print(f"{'Epoch':<7}{'TrainLoss':<12}{'BboxLoss':<11}{'GIoULoss':<11}{'CELoss':<10}{'LCNRLoss':<11}{'AP50':<9}")
for ep in range(291, 301):
    t = train_map.get(ep, {})
    e = eval_map.get(ep, {})
    tl = f"{t.get('total_loss',0):.4f}"
    bl = f"{t.get('loss_bbox',0):.4f}"
    gl = f"{t.get('loss_giou',0):.4f}"
    ce = f"{t.get('loss_ce',0):.5f}"
    lc = f"{t.get('loss_lcnr',0):.5f}"
    ap50 = f"{e.get('AP50',0)*100:.2f}%" if e else "-"
    print(f"{ep:<7}{tl:<12}{bl:<11}{gl:<11}{ce:<10}{lc:<11}{ap50:<9}")
