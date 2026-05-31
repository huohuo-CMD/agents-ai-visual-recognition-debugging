#!/usr/bin/env python3
"""
Fire Detection Model Training Script
Transfer learning with ResNet18 / MobileNetV3
"""
import os
import sys
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from core.fire_detector import FireDetectionModel
from core.config import MODEL_DIR, INPUT_SIZE


def get_transforms(augment: bool = True):
    """Get training and validation transforms."""
    base = [
        transforms.Resize((INPUT_SIZE + 32, INPUT_SIZE + 32)),
        transforms.CenterCrop(INPUT_SIZE) if not augment else transforms.RandomCrop(INPUT_SIZE),
    ]
    if augment:
        base += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        ]
    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    return transforms.Compose(base)


def create_dataloaders(data_dir: str, batch_size: int, num_workers: int = 4):
    """Create train/val dataloaders with class balancing."""
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_dataset = datasets.ImageFolder(str(train_dir), transform=get_transforms(augment=True))
    val_dataset = datasets.ImageFolder(str(train_dir), transform=get_transforms(augment=False))

    # Use subset for validation (hold-out from train dir if val dir missing)
    if val_dir.exists() and len(list(val_dir.rglob("*.jpg"))) > 0:
        val_dataset = datasets.ImageFolder(str(val_dir), transform=get_transforms(augment=False))
        train_indices = list(range(len(train_dataset)))
        val_indices = list(range(len(val_dataset)))
    else:
        # 80/20 split
        n_total = len(train_dataset)
        n_val = int(n_total * 0.2)
        indices = torch.randperm(n_total).tolist()
        train_indices = indices[n_val:]
        val_indices = indices[:n_val]
        val_dataset = train_dataset

    # Compute class weights for balanced sampling
    train_labels = [train_dataset.targets[i] for i in train_indices]
    class_counts = torch.bincount(torch.tensor(train_labels))
    class_weights = 1.0 / class_counts.float()
    sample_weights = class_weights[train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"Classes: {train_dataset.classes}")
    print(f"Train samples: {len(train_indices)}")
    print(f"Val samples: {len(val_indices)}")

    return train_loader, val_loader, train_dataset.classes


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        if device.type == 'cuda':
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({"loss": loss.item(), "acc": 100.0 * correct / total})

    return running_loss / total, 100.0 * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="[Validate]"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100.0 * correct / total
    return running_loss / total, accuracy, all_labels, all_preds


def plot_history(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy (%)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train fire detection model")
    parser.add_argument("--data-dir", default="data", help="Data root directory")
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--unfreeze-epoch", type=int, default=10, help="Epoch to unfreeze backbone")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-dir", default=str(MODEL_DIR))
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    train_loader, val_loader, classes = create_dataloaders(
        args.data_dir, args.batch_size, args.workers
    )
    num_classes = len(classes)

    # Model
    model = FireDetectionModel(backbone=args.backbone, num_classes=num_classes, pretrained=True)
    model = model.to(device)

    # Freeze backbone initially
    for param in model.backbone.parameters():
        param.requires_grad = False
    print("Backbone frozen for initial training.")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    start_epoch = 0
    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0)
        best_acc = checkpoint.get("best_acc", 0.0)
        history = checkpoint.get("history", history)
        print(f"Resumed from epoch {start_epoch}")

    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        print(f"\n=== Epoch {epoch + 1}/{args.epochs} ===")

        # Progressive unfreezing
        if epoch == args.unfreeze_epoch:
            print("Unfreezing backbone for fine-tuning...")
            for param in model.backbone.parameters():
                param.requires_grad = True
            # Add backbone params to optimizer with lower LR
            optimizer.add_param_group({"params": model.backbone.parameters(), "lr": args.lr * 0.1})

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch + 1)
        val_loss, val_acc, labels, preds = validate(model, val_loader, criterion, device)

        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = Path(args.save_dir) / "fire_resnet18_best.pth"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "history": history,
                "classes": classes,
                "config": vars(args),
            }, save_path)
            print(f"Best model saved (acc={best_acc:.2f}%)")

        # Save latest
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_acc": best_acc,
            "history": history,
            "classes": classes,
        }, Path(args.save_dir) / "fire_resnet18_latest.pth")

    # Final artifacts
    plot_history(history, str(Path(args.save_dir) / "training_curves.png"))
    with open(Path(args.save_dir) / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best validation accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {args.save_dir}/fire_resnet18_best.pth")


if __name__ == "__main__":
    main()
