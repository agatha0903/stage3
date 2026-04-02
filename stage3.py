#!/usr/bin/env python3
# -*- coding: utf-8 -*-




import os, random, argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image, ImageOps, ImageFilter
import matplotlib.pyplot as plt


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from sklearn.metrics import (
    f1_score, accuracy_score, confusion_matrix,
    classification_report
)


# =========================================
# Config
# =========================================
T = 20                  # sequence length
STRIDE = 5              # sliding window stride
IMG_SIZE = (128, 128)




DATA_ROOT = Path("/home/stage3/dataset/new labeling/stage3_NEWlabeling")
RUN_ROOT = Path("/home/stage3_final_select/output/")
RUN_ROOT.mkdir(exist_ok=True)


TEST_GROUP = {8, 12, 14, 20, 24, 29, 31}






# =========================================
# Dataset
# =========================================
class UltrasoundSequenceDataset(Dataset):
    def __init__(self, dirs, augment=False):
        self.set_dirs = [Path(d) for d in dirs]
        self.augment = augment
        self.windows = []
        # flie check
        for sd in self.set_dirs:
            xlsx = sd / "force_label.xlsx"
            img_dir = sd / "image200"


            if not xlsx.exists() or not img_dir.exists():
                continue

            df = pd.read_excel(xlsx, engine='openpyxl')
            if "Contact_Label" not in df.columns:
                continue


            labels = df["Contact_Label"].to_numpy(dtype=np.int64)
            n = len(labels)
            if n < T:
                continue
            # generating sliding window
            for s in range(0, n - T + 1, STRIDE):
                # majority vote
                win = labels[s:s + T]
                votes = np.bincount(win, minlength=4)
                maj = int(np.argmax(votes[1:4]) + 1)


                if np.count_nonzero(votes[1:4] == votes[1:4].max()) > 1:
                  maj = int(win[T // 2])


                self.windows.append((sd, s, maj))


        # time reverse probability
        self.time_reverse_prob = 0.5


    def __len__(self):
        return len(self.windows)
    # augmentation
    def _sample_aug(self):
        gamma = random.uniform(0.8, 1.2)
        sigma = random.uniform(0.0, 0.7)
        flip = random.random() < 0.5
        return gamma, sigma, flip


    def _apply_aug(self, img, gamma, sigma, flip):
        img = img.convert("L").resize(IMG_SIZE, Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (np.clip(arr, 0, 1) ** gamma)
        img = Image.fromarray((arr * 255).astype(np.uint8))


        if sigma > 1e-6:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


        if flip:
            img = ImageOps.mirror(img)


        return img


    def _to_tensor(self, img):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, 0)
        return torch.from_numpy(arr)


    def __getitem__(self, idx):
        sd, s, lab = self.windows[idx]
        img_dir = sd / "image200"


        if self.augment:
            gamma, sigma, flip = self._sample_aug()
        else:
            gamma, sigma, flip = 1.0, 0.0, False


        frames = []
        for k in range(s, s + T):
            with Image.open(img_dir / f"{k+1}.tiff") as img:
                if self.augment:
                    img = self._apply_aug(img, gamma, sigma, flip)
                else:
                    img = img.convert("L").resize(IMG_SIZE, Image.BILINEAR)
                frames.append(self._to_tensor(img))


        x = torch.stack(frames, dim=0)


        # -------------------------
        # Time Reverse Augmentation
        # -------------------------
        if self.augment and random.random() < self.time_reverse_prob:
            x = torch.flip(x, dims=[0])






        y = torch.tensor(lab - 1, dtype=torch.long)
        return x, y




# =========================================
# Model
# =========================================
class ResNet18BiLSTM(nn.Module):
    def __init__(self, hidden_size=128, num_layers=1, num_classes=3):
        super().__init__()


        # not pretrained
        m = resnet18(pretrained = False)
        m.conv1 = nn.Conv2d(
            1, m.conv1.out_channels,
            kernel_size=m.conv1.kernel_size,
            stride=m.conv1.stride,
            padding=m.conv1.padding,
            bias=False
        )
        m.fc = nn.Identity()


        self.feature_extractor = m
        self.lstm = nn.LSTM(
            512, hidden_size, num_layers,
            batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)


    def forward(self, x):
        B, T, _, H, W = x.shape
        feats = self.feature_extractor(x.view(B*T, 1, H, W))
        feats = feats.view(B, T, -1)
        out, _ = self.lstm(feats)
        out = out.mean(dim=1)
        return self.fc(out)




# =========================================
# Evaluation , acc, f1, confusion matrix ...
# =========================================
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []


    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            ys.extend(y.cpu().numpy())
            ps.extend(pred.cpu().numpy())


    acc = accuracy_score(ys, ps)
    f1 = f1_score(ys, ps, average="macro", zero_division=0)


    cm = confusion_matrix(ys, ps, labels=[0,1,2])
    rep = classification_report(
        ys, ps,
        labels=[0,1,2],
        target_names=["untouched","optimal","compressed"],
        digits=3,
        zero_division=0
    )
    return f1, acc, cm, rep, ys, ps




# =========================================
# Main Training Function
# =========================================
def main():


    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(DATA_ROOT))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--early_stop", type=int, default=10)
    args = ap.parse_args()




    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


    run_dir = RUN_ROOT
    split_dir = run_dir / "splits"
    split_dir.mkdir(exist_ok=True)


    # -----------------------------------------
    # Subject discovery
    # -----------------------------------------
    all_dirs = [p for p in Path(args.root).iterdir()
                if p.is_dir() and (p / "image200").exists()]


    test_dirs = [p for p in all_dirs
                 if p.name.isdigit() and int(p.name) in TEST_GROUP]


    remaining_dirs = [p for p in all_dirs if p not in test_dirs]
    random.shuffle(remaining_dirs)


    N = len(remaining_dirs)
    n_train = int(0.8 * N)
    n_val = N - n_train


    train_dirs = remaining_dirs[:n_train]
    val_dirs   = remaining_dirs[n_train:]


    print("Train subjects:", len(train_dirs))
    print("Validation subjects:", len(val_dirs))
    print("Test subjects:", len(test_dirs))
    print("Test folders:", [p.name for p in test_dirs])


    np.save(split_dir / "train.npy", np.array([str(p) for p in train_dirs]))
    np.save(split_dir / "val.npy",   np.array([str(p) for p in val_dirs]))
    np.save(split_dir / "test.npy",  np.array([str(p) for p in test_dirs]))


    # -----------------------------------------
    # Dataset Loading
    # -----------------------------------------
    train_ds = UltrasoundSequenceDataset(train_dirs, augment=True)
    val_ds   = UltrasoundSequenceDataset(val_dirs)
    test_ds  = UltrasoundSequenceDataset(test_dirs)


    if len(train_ds) == 0:
        raise RuntimeError("Train dataset is empty. Check force_label.xlsx and Contact_Label column.")


    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size)


    # -----------------------------------------
    # Model, Loss, Optimizer
    # -----------------------------------------
    model = ResNet18BiLSTM().to(device)


    counts = np.bincount([(lab - 1) for *_, lab in train_ds.windows], minlength=3)
    counts[counts == 0] = 1.0
    weights = 1.0 / np.sqrt(counts)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


    # -----------------------------------------
    # Training Loop
    # -----------------------------------------
    best_f1 = -1
    patience = 0
    log_records = []
    log_path = run_dir / "training_log.csv"


    for epoch in range(1, args.epochs+1):


        model.train()
        total_loss = 0


        for x, y in tqdm(train_loader, desc=f"Epoch {epoch:02d}", leave=False):
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


            total_loss += loss.item() * x.size(0)


        scheduler.step()
        train_loss = total_loss / len(train_ds)


        val_f1, val_acc, cm, rep, _, _ = evaluate(model, val_loader, device)


        log_records.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_f1": val_f1,
            "val_acc": val_acc
        })
        pd.DataFrame(log_records).to_csv(log_path, index=False)


        print(f"[{epoch:02d}] train_loss={train_loss:.4f}, val_f1={val_f1:.3f}, val_acc={val_acc:.3f}")


        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0


            torch.save(model.state_dict(), run_dir / "best_model.pth")
            pd.DataFrame(cm).to_csv(run_dir / "best_confusion.csv", index=False)


            with open(run_dir / "best_metrics.csv", "w") as f:
                f.write(f"epoch,{epoch}\nval_f1,{val_f1:.4f}\nval_acc,{val_acc:.4f}\n")


            print("New best model saved.")


        else:
            patience += 1
            if patience >= args.early_stop:
                print("Early stopping triggered.")
                break


    # -----------------------------------------
    # Test Evaluation
    # -----------------------------------------
    print("\nRunning Test Evaluation...")


    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device))
    test_f1, test_acc, cm, rep, ys, ps = evaluate(model, test_loader, device)


    pd.DataFrame(cm).to_csv(run_dir / "test_confusion_matrix.csv", index=False)
    pd.DataFrame({"y_true": ys, "y_pred": ps}).to_csv(run_dir / "test_predictions.csv", index=False)


    with open(run_dir / "test_summary.txt", "w") as f:
        f.write(rep)
        f.write(f"\nTest Macro-F1: {test_f1:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")


    print(rep)
    print("Test macro-F1:", test_f1)
    print("Test accuracy:", test_acc)




if __name__ == "__main__":
    main()
