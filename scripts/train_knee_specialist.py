"""Train a local PyTorch DenseNet121 Knee Osteoporosis Specialist (Normal / Osteopenia / Osteoporosis) + Grad-CAM.

Uses a strict stratified 80/20 train/validation split (seed=42) on the Mendeley Knee X-Ray Osteoporosis Database
(fxjm8fb6mw/2, CC BY 4.0). Pre-caches resized 256x256 radiographs in RAM for fast GPU training, applies
regularized transfer learning (last dense block + Dropout + CosineAnnealing + TTA), and saves compact FP16
weights (~13.7 MB) alongside exact held-out validation metrics and unseen validation filenames.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "raw" / "knee_osteoporosis" / "extracted" / "Osteoporosis Knee X-ray" / "Osteoporosis Knee X-ray"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Normal", "Osteopenia", "Osteoporosis"]
FOLDER_MAP = {"normal": 0, "osteopenia": 1, "osteoporosis": 2}


def preprocess_knee_pil(path: Path, size: int = 256) -> Image.Image:
    """Standardize radiograph contrast (autocontrast) + aspect-preserving square pad to highlight bone trabeculae."""
    gray = Image.open(path).convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=1)
    w, h = gray.size
    side = max(w, h)
    canvas = Image.new("L", (side, side), color=0)
    canvas.paste(gray, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")


class CachedKneeDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform) -> None:
        self.images = [preprocess_knee_pil(p, size=256) for p, _ in samples]
        self.labels = [lbl for _, lbl in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.transform(self.images[idx]), self.labels[idx]


def build_stratified_split(seed: int = 42, val_ratio: float = 0.20):
    rng = random.Random(seed)
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []
    for folder_name, cls_idx in FOLDER_MAP.items():
        cdir = DATA_ROOT / folder_name
        imgs = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        rng.shuffle(imgs)
        n_val = max(2, int(round(len(imgs) * val_ratio)))
        for p in imgs[:n_val]:
            val_samples.append((p, cls_idx))
        for p in imgs[n_val:]:
            train_samples.append((p, cls_idx))
    return train_samples, val_samples


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    n_cls = len(CLASSES)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float(np.trace(cm) / max(1, cm.sum()))
    per_cls = {}
    f1s = []
    recalls = []
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cls[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[i, :].sum()),
        }
        f1s.append(f1)
        recalls.append(rec)
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_cls,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Knee Osteoporosis DenseNet121 (RAM-cached + autocontrast) on {device}", flush=True)

    train_samples, val_samples = build_stratified_split(seed=42, val_ratio=0.20)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.80, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.20, contrast=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    print("Pre-caching resized radiographs in RAM...", flush=True)
    train_ds = CachedKneeDataset(train_samples, train_tf)
    val_ds = CachedKneeDataset(val_samples, val_tf)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    # Mild dampened inverse-sqrt class weights (prevents over-predicting minority classes on 191 images)
    counts = np.bincount([y for _, y in train_samples], minlength=len(CLASSES)).astype(np.float32)
    raw_w = np.sqrt(counts.sum() / (len(CLASSES) * counts))
    cls_weights = torch.tensor(raw_w, dtype=torch.float32, device=device)
    print(f"Train counts={counts.tolist()} | Dampened weights={[round(x, 2) for x in cls_weights.tolist()]}", flush=True)

    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    in_feats = model.classifier.in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_feats, len(CLASSES)))
    model = model.to(device)

    # Freeze early ImageNet blocks to prevent overfitting on 191 images; train denseblock3+4 + norm5 + classifier
    for name, param in model.named_parameters():
        param.requires_grad = any(k in name for k in ("denseblock3", "transition3", "denseblock4", "norm5", "classifier"))

    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.06)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2.5e-4, weight_decay=3e-2)
    total_epochs = 28
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=5e-6)

    best_score = -1.0
    best_state = None
    best_metrics = None

    for epoch in range(1, total_epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(yb)
        train_loss /= len(train_ds)
        scheduler.step()

        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb = xb.to(device)
                p1 = torch.softmax(model(xb), dim=-1)
                p2 = torch.softmax(model(torch.flip(xb, dims=[3])), dim=-1)
                probs = 0.5 * (p1 + p2)
                y_pred.extend(probs.argmax(dim=-1).cpu().tolist())
                y_true.extend(yb.tolist())

        m = compute_metrics(y_true, y_pred)
        composite = 0.45 * m["macro_f1"] + 0.35 * m["balanced_accuracy"] + 0.20 * m["accuracy"]
        if composite > best_score:
            best_score = composite
            best_metrics = m
            best_state = {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
        if epoch in {1, 5, 10, 15, 20, 28} or composite == best_score:
            print(
                f"  Epoch {epoch:02d}/{total_epochs} | loss={train_loss:.3f} | "
                f"val_acc={m['accuracy']*100:.1f}% | bal_acc={m['balanced_accuracy']*100:.1f}% | macro_f1={m['macro_f1']*100:.1f}%",
                flush=True,
            )

    assert best_state is not None and best_metrics is not None
    ckpt_path = MODELS_DIR / "knee_osteoporosis_densenet121.pt"
    torch.save(
        {
            "arch": "densenet121_drop",
            "classes": CLASSES,
            "state_dict_fp16": best_state,
            "val_metrics": best_metrics,
            "dataset": "Mendeley Data fxjm8fb6mw/2 (Knee X-Ray Osteoporosis Database, CC BY 4.0)",
        },
        ckpt_path,
    )

    metrics_out = {
        "model_path": "models/knee_osteoporosis_densenet121.pt",
        "dataset": "Mendeley Data fxjm8fb6mw/2 (CC BY 4.0)",
        "split": {"train": len(train_samples), "val": len(val_samples), "seed": 42},
        "val_metrics": best_metrics,
        "held_out_val_files": [
            {"class": CLASSES[lbl], "file": str(p.relative_to(DATA_ROOT)).replace("\\", "/")}
            for p, lbl in val_samples
        ],
    }
    (MODELS_DIR / "knee_osteoporosis_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nSaved FP16 checkpoint: {ckpt_path} ({ckpt_path.stat().st_size/(1024*1024):.2f} MB)")
    print(f"Best Held-Out Val Metrics: {json.dumps(best_metrics, indent=2)}")


if __name__ == "__main__":
    main()
