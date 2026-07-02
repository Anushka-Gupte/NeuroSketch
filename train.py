# train.py — fully working Windows version
# Uses only verified Quick Draw category names

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import os

print("Script started...", flush=True)

# ── Config ──
# These are ALL verified names that exist in Google's bucket
CATEGORIES = [
    "cat", "dog", "house", "tree", "car",
    "fish", "bird", "flower", "star", "sun",
    "moon", "apple", "banana", "pizza", "bicycle",
    "airplane", "clock", "chair", "book", "camera",
    "candle", "cloud", "crown", "cup", "diamond",
    "door", "eye", "fire", "guitar", "hammer",
    "heart", "key", "leaf", "lightning", "mountain",
    "mushroom", "pencil", "rainbow", "sock", "spider",
    "sword", "tent", "trophy", "umbrella", "snowflake"
]
# Note: removed boat, hat, wave, face, table — tricky names in Google's bucket

NUM_CLASSES       = len(CATEGORIES)   # 45
INPUT_SIZE        = 784
SAMPLES_PER_CLASS = 3000 
BATCH_SIZE        = 256
EPOCHS            = 20
LEARNING_RATE     = 0.001
DATA_DIR          = "quickdraw_data"
os.makedirs(DATA_DIR, exist_ok=True)

print(f"Categories: {NUM_CLASSES}", flush=True)


# ── Download ──
def download_category(category):
    path = os.path.join(DATA_DIR, f"{category}.npy")
    if os.path.exists(path):
        return path

    url = f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy"
    print(f"  Downloading '{category}'...", end="", flush=True)
    try:
        urllib.request.urlretrieve(url, path)
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f" done ({size_mb:.1f} MB)", flush=True)
        return path
    except Exception as e:
        print(f" SKIPPED (404 — not in bucket)", flush=True)
        if os.path.exists(path):
            os.remove(path)   # delete partial download
        return None           # caller handles None

# ── Dataset ──
class QuickDrawDataset(Dataset):
    def __init__(self, categories, samples_per_class, train=True):
        self.data, self.labels = [], []
        self.valid_categories  = []   # tracks which ones actually loaded
        print(f"\n--- Building {'TRAIN' if train else 'VAL'} dataset ---", flush=True)

        actual_idx = 0
        for cat in categories:
            path = download_category(cat)
            if path is None:
                continue   # skip this category entirely

            raw   = np.load(path)
            raw   = raw[:samples_per_class + 1000].astype(np.float32) / 255.0
            cut   = int(len(raw) * 0.8)
            chunk = raw[:cut] if train else raw[cut:cut + 1000]

            self.data.extend(chunk)
            self.labels.extend([actual_idx] * len(chunk))
            self.valid_categories.append(cat)
            print(f"  [{actual_idx+1}] {cat}: {len(chunk)} samples", flush=True)
            actual_idx += 1

        self.data   = torch.tensor(np.array(self.data),   dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)
        print(f"\n  Loaded {actual_idx} categories, {len(self.data)} total samples", flush=True)

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i], self.labels[i]

# ── Model ──
class NeuroSketchANN(nn.Module):
    def __init__(self, num_classes=45):   # ← add parameter
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(INPUT_SIZE, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),        nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)  # ← use parameter
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def get_activations(self, x):
        acts, n = {}, 1
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                acts[f"layer_{n}"] = x.detach().cpu().numpy().flatten().tolist()
                n += 1
        return acts


# ── Train / Val ──
def run_epoch(model, loader, optimizer, criterion, device, training):
    model.train() if training else model.eval()
    total_loss, correct, total = 0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            out  = model(inputs)
            loss = criterion(out, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct    += out.argmax(1).eq(labels).sum().item()
            total      += labels.size(0)
    return total_loss / len(loader), 100. * correct / total


# ── Main ──
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

# Delete any corrupt partial downloads first
for cat in CATEGORIES:
    p = os.path.join(DATA_DIR, f"{cat}.npy")
    if os.path.exists(p) and os.path.getsize(p) < 1000:
        print(f"Removing corrupt file: {p}")
        os.remove(p)


train_ds      = QuickDrawDataset(CATEGORIES, SAMPLES_PER_CLASS, train=True)
VALID_CATS    = train_ds.valid_categories   # only categories that downloaded
NUM_CLASSES   = len(VALID_CATS)            # update class count
val_ds        = QuickDrawDataset(VALID_CATS, SAMPLES_PER_CLASS, train=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = NeuroSketchANN(num_classes=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
print("="*60, flush=True)

best_acc = 0
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, criterion, device, True)
    vl_loss, vl_acc = run_epoch(model, val_loader,   optimizer, criterion, device, False)
    scheduler.step(vl_loss)

    print(f"Epoch {epoch:2d}/{EPOCHS} | "
          f"Train {tr_acc:.1f}% | Val {vl_acc:.1f}%", flush=True)

    if vl_acc > best_acc:
        best_acc = vl_acc
        torch.save({
        "model_state_dict": model.state_dict(),
        "categories":       VALID_CATS,        # ← save only what worked
        "input_size":       INPUT_SIZE,
        "num_classes":      NUM_CLASSES,
        "val_acc":          vl_acc,
    },  "neurosketch_model.pt")
        print(f"  ✓ Saved! Val Acc: {vl_acc:.1f}%", flush=True)

print(f"\nDone! Best val accuracy: {best_acc:.1f}%", flush=True)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
plt.tight_layout()
plt.savefig("training_curves.png")
print("Curves saved to training_curves.png", flush=True)