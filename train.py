#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Label mapping based on README order
WNID_TO_LABEL = {
    'n02124075': 0,  # Egyptian cat
    'n07753592': 1,  # banana
    'n02504458': 2,  # African elephant
    'n03792782': 3,  # mountain bike
}
NUM_CLASSES = 4

torch.backends.cudnn.benchmark = True

class H2ListDataset(Dataset):
    """Dataset that reads filenames from train/test txt and infers class by wnid prefix.

    Assumes file list contains filenames like 'n02124075_1234.JPEG' and files are stored under:
        data_root/<wnid>/<filename>
    """
    def __init__(self, data_root: str, list_file: str, transform=None):
        self.data_root = Path(data_root)
        self.list_file = Path(list_file)
        self.transform = transform

        assert self.list_file.exists(), f"List file not found: {self.list_file}"
        assert self.data_root.exists(), f"Data root not found: {self.data_root}"

        with open(self.list_file, 'r') as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        self.items: List[Tuple[Path, int]] = []
        for fname in lines:
            # infer wnid from prefix before underscore
            wnid = fname.split('_', 1)[0]
            if wnid not in WNID_TO_LABEL:
                continue
            label = WNID_TO_LABEL[wnid]
            full_path = self.data_root / wnid / fname
            if not full_path.exists():
                alt = next(self.data_root.glob(f"{wnid}/{fname}"), None)
                if alt is None:
                    raise FileNotFoundError(f"Missing image file: {full_path}")
                full_path = alt
            self.items.append((full_path, label))

        if len(self.items) == 0:
            raise RuntimeError("No items found. Check your data_root and list files.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with Image.open(path) as img:
            img = img.convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, label

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class EncoderClassifier(nn.Module):
    """Use only the UNet encoder as a feature extractor + GAP + FC for classification."""
    def __init__(self, num_classes: int = NUM_CLASSES, base_ch: int = 16, dropout: float = 0.2):
        super().__init__()
        # Encoder (same as UNet encoder)
        self.inc = DoubleConv(3, base_ch)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch, base_ch * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch * 2, base_ch * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch * 4, base_ch * 8))
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_ch * 8, base_ch * 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.ReLU(inplace=True),
        )
        # Classification head
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_ch * 8, num_classes),
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x4 = self.bottleneck(x4)
        x = self.gap(x4)
        logits = self.classifier(x)
        return logits

def get_dataloaders(data_root: str, image_size: int, batch_size: int, num_workers: int = 2, val_ratio: float = 0.1):
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_list = Path(data_root) / 'train.txt'
    # Build base datasets with respective transforms
    base_train = H2ListDataset(data_root, train_list, transform=train_tfms)
    base_val = H2ListDataset(data_root, train_list, transform=val_tfms)
    # Split indices deterministically
    total = len(base_train)
    if not (0.0 < val_ratio < 1.0):
        val_ratio = 0.1
    val_len = max(1, int(total * val_ratio))
    train_len = total - val_len
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(total, generator=g).tolist()
    train_indices, val_indices = perm[:train_len], perm[train_len:]

    train_ds = Subset(base_train, train_indices)
    val_ds = Subset(base_val, val_indices)

    # Special handling: if batch_size == 0, use a single batch equal to the entire training set size
    train_batch_size = len(train_ds) if batch_size == 0 else batch_size
    val_batch_size = 64 if batch_size == 0 else batch_size

    pw = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    return train_loader, val_loader

def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)

def train_one_epoch(model, loader, criterion, optimizer, device, use_amp: bool = False, scaler=None):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    pbar = tqdm(loader, desc='Train', leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None and device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        acc = accuracy(outputs.detach(), labels)
        running_loss += loss.item() * images.size(0)
        running_acc += acc * images.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc*100:.1f}%")

    n = len(loader.dataset)
    return running_loss / n, running_acc / n

def evaluate(model, loader, criterion, device, use_amp: bool = False):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if use_amp and device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            acc = accuracy(outputs, labels)
            running_loss += loss.item() * images.size(0)
            running_acc += acc * images.size(0)
    n = len(loader.dataset)
    return running_loss / n, running_acc / n

def main():
    parser = argparse.ArgumentParser(description='Train an UNet like encoder-only classifier on the ImageNet subset (4 classes).')
    parser.add_argument('--data-root', type=str, default='h2-data', help='Path to h2-data directory')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--image-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--checkpoint', type=str, default='model.pth')
    parser.add_argument('--base-ch', type=int, default=16, help='Base channels for UNet (light=16, semi=32, standard=64)')
    parser.add_argument('--use-amp', action='store_true', help='Use torch.cuda.amp (mixed precision) if CUDA available')
    parser.add_argument('--preset', type=str, choices=['light', 'semi', 'standard'], default=None,
                        help='Preset for model size and image size. Overrides base_ch and image_size.')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Fraction of training set used for validation (0-1).')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.preset is not None:
        if args.preset == 'light':
            args.base_ch = 16
            args.image_size = 64
        elif args.preset == 'semi':
            args.base_ch = 32
            args.image_size = 128
        elif args.preset == 'standard':
            args.base_ch = 64
            args.image_size = 128
        print(f"[Preset] Using '{args.preset}' -> base_ch={args.base_ch}, image_size={args.image_size}")

    train_loader, val_loader = get_dataloaders(args.data_root, args.image_size, args.batch_size, args.num_workers, args.val_ratio)

    model = EncoderClassifier(num_classes=NUM_CLASSES, base_ch=args.base_ch).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and device.type == 'cuda'))

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                               use_amp=(args.use_amp and device.type == 'cuda'), scaler=scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device,
                                     use_amp=(args.use_amp and device.type == 'cuda'))
        print(f"Epoch {epoch:02d}/{args.epochs} | Train Loss {train_loss:.4f} Acc {train_acc*100:.2f}% | "
              f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state': model.state_dict(),
                'val_acc': best_val_acc,
                'image_size': args.image_size,
                'arch': 'encoder',
                'base_ch': args.base_ch,
                'use_amp': bool(args.use_amp and device.type == 'cuda'),
                'preset': args.preset,
            }, args.checkpoint)

    print(f"Training done. Best Val Acc: {best_val_acc*100:.2f}% | Saved to {args.checkpoint}")

if __name__ == '__main__':
    main()
