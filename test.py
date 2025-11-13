#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from train import H2ListDataset, EncoderClassifier, NUM_CLASSES

def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)

def main():
    parser = argparse.ArgumentParser(description='Evaluate the encoder classifier on the test split.')
    parser.add_argument('--data-root', type=str, default='h2-data', help='Path to h2-data directory')
    parser.add_argument('--checkpoint', type=str, default='model.pth', help='Model checkpoint path')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    image_size = int(ckpt.get('image_size', 64))
    base_ch = int(ckpt.get('base_ch', 16))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_list = Path(args.data_root) / 'test.txt'
    test_ds = H2ListDataset(args.data_root, test_list, transform=test_tfms)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = EncoderClassifier(num_classes=NUM_CLASSES, base_ch=base_ch)
    model.load_state_dict(ckpt['model_state'])
    
    model.to(device)
    model.eval()

    running_acc = 0.0
    n = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            acc = accuracy(outputs, labels)
            b = images.size(0)
            running_acc += acc * b
            n += b

    test_acc = running_acc / n
    print(f"Test Accuracy: {test_acc*100:.2f}% ({n} images)")


if __name__ == '__main__':
    main()
