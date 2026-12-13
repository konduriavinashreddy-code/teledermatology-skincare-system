"""
Training script for the skin disease classifier.

- Loads images from dataset_dir/ (class = filename prefix before the first '.')
- Stratified train / validation / test split
- Trains ResNet-18 with early stopping, saves the best checkpoint
- Evaluates on the held-out test set and prints a classification report

Usage:
    python -m ml.train [--epochs 15] [--batch-size 32] [--output models/skin_disease.pt]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from ml.model import CLASSES, SkinDiseaseNet

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / 'dataset_dir'
LABEL_MAP = {name: i for i, name in enumerate(CLASSES)}

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class SkinDiseaseDataset(Dataset):
    """Image dataset built by scanning dataset_dir (no subfolders needed)."""

    def __init__(self, samples, transform):
        # samples: list of (image_path, class_index)
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert('RGB')
        return self.transform(image), label


def load_samples(dataset_dir: Path):
    samples = []
    skipped = 0
    for path in sorted(dataset_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (
                '.jpg', '.jpeg', '.png', '.bmp', '.webp'):
            continue
        cls = path.name.split('.')[0].lower()
        if cls not in LABEL_MAP:
            skipped += 1  # e.g. 'non.*' images are excluded, same as preprocessing.py
            continue
        samples.append((path, LABEL_MAP[cls]))
    print(f'Loaded {len(samples)} images '
          f'({skipped} files skipped - not one of {CLASSES})')
    return samples


def make_loaders(samples, batch_size, seed=42):
    labels = np.array([s[1] for s in samples])

    # 80% train, then 15% of remainder -> val, rest -> test  (~68/12/20 split)
    train_idx, tmp_idx = train_test_split(
        np.arange(len(samples)), test_size=0.2, stratify=labels,
        random_state=seed)
    tmp_labels = labels[tmp_idx]
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.25, stratify=tmp_labels, random_state=seed)

    train_set = Subset(SkinDiseaseDataset(samples, TRAIN_TRANSFORMS), train_idx)
    val_set = Subset(SkinDiseaseDataset(samples, EVAL_TRANSFORMS), val_idx)
    test_set = Subset(SkinDiseaseDataset(samples, EVAL_TRANSFORMS), test_idx)

    loaders = {
        'train': DataLoader(train_set, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=False),
        'val': DataLoader(val_set, batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=False),
        'test': DataLoader(test_set, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=False),
    }
    for name, idx in (('train', train_idx), ('val', val_idx), ('test', test_idx)):
        counts = np.bincount(labels[idx], minlength=len(CLASSES))
        print(f'{name}: {len(idx)} images - ' +
              ', '.join(f'{c}:{n}' for c, n in zip(CLASSES, counts)))
    return loaders


def run_epoch(model, loader, criterion, optimizer=None, device='cpu'):
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss, total_correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.set_grad_enabled(train_mode):
            logits = model(images)
            loss = criterion(logits, targets)
        if train_mode:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == targets).sum().item()
        total += images.size(0)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    return {
        'loss': total_loss / total,
        'acc': total_correct / total,
        'preds': torch.cat(all_preds),
        'targets': torch.cat(all_targets),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--output', type=str,
                        default=str(BASE_DIR / 'models' / 'skin_disease.pt'))
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    samples = load_samples(DATASET_DIR)
    if not samples:
        raise SystemExit('No training images found in dataset_dir/')
    loaders = make_loaders(samples, args.batch_size)

    model = SkinDiseaseNet(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2)

    best_val_acc, patience_left = 0.0, args.patience
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train = run_epoch(model, loaders['train'], criterion,
                          optimizer=optimizer, device=device)
        val = run_epoch(model, loaders['val'], criterion, device=device)
        scheduler.step(val['loss'])

        print(f'epoch {epoch:02d}/{args.epochs} '
              f'({time.time() - t0:.0f}s) | '
              f'train loss {train["loss"]:.4f} acc {train["acc"]:.3f} | '
              f'val loss {val["loss"]:.4f} acc {val["acc"]:.3f}')

        if val['acc'] > best_val_acc:
            best_val_acc = val['acc']
            patience_left = args.patience
            torch.save({
                'state_dict': model.state_dict(),
                'classes': CLASSES,
                'epoch': epoch,
                'val_acc': val['acc'],
            }, output_path)
            print(f'  -> saved best model to {output_path}')
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('Early stopping.')
                break

    # ---- test evaluation ----
    if output_path.exists():
        checkpoint = torch.load(output_path, map_location=device,
                                weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        test = run_epoch(model, loaders['test'], criterion, device=device)
        preds = test['preds'].numpy()
        targets = test['targets'].numpy()
        print('\n===== TEST RESULTS =====')
        print(f'test loss {test["loss"]:.4f} | accuracy {test["acc"]:.3f}')
        print(classification_report(targets, preds,
                                    target_names=CLASSES, zero_division=0))
        print('Confusion matrix:')
        print(confusion_matrix(targets, preds))
        print(f'Best checkpoint: epoch {checkpoint["epoch"]}, '
              f'val acc {checkpoint["val_acc"]:.3f}')


if __name__ == '__main__':
    main()
