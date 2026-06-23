"""
train.py — training loop for plant-app.

Handles data loading, the per-batch update cycle, and per-epoch evaluation.
Called via: python -m src.plant_app.train --config config_species.yaml
"""

import argparse
import random
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.plant_app.config import load_config
from src.plant_app.model import build_model


class SampleDataset(Dataset):
    """
    Minimal Dataset that owns a pre-split list of (path, label) pairs.

    Defined at module level (not inside train_model) so that Python's
    multiprocessing can pickle it when num_workers > 0. Local classes
    defined inside functions are not picklable.
    """
    def __init__(self, samples: list, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = PILImage.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(image_size: int, training: bool) -> transforms.Compose:
    """
    Returns a transform pipeline for training or validation.

    Training adds random horizontal flip and color jitter — small random
    perturbations that make the model see each image in many slight
    variations, reducing overfitting on a small dataset.

    Validation uses only deterministic transforms (resize + center crop)
    so the eval numbers are comparable across epochs.

    Both end with ToTensor() + Normalize() using ImageNet mean/std because
    our backbone was pretrained on ImageNet with those exact values. Using
    different normalization would shift the input distribution and hurt
    transfer learning.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if training:
        return transforms.Compose([
            transforms.Resize((image_size + 64, image_size + 64)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])


def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    """
    Runs one pass over a DataLoader without updating weights.
    Returns (average_loss, accuracy_as_fraction).
    """
    model.eval()  # switches BatchNorm and Dropout to inference mode
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # disables gradient tracking — saves memory and time
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            preds = outputs.argmax(dim=1)  # highest score = predicted class
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(config_path: str) -> nn.Module:
    """
    Full training run for one config file. Returns the trained model.

    THE TRAINING LOOP — why each line exists and why the order is fixed:

    For each batch of images, we do five things in strict order:

      1. optimizer.zero_grad()
         Clear gradients from the previous batch. PyTorch accumulates
         gradients by default (adds to existing values). If you skip this,
         each batch's gradients pile on top of all prior batches and the
         weight updates are wrong from step 2 onward.

      2. outputs = model(images)   [forward pass]
         Run the images through the network to get predictions. This builds
         a computation graph — PyTorch tracks every operation so it knows
         how to compute gradients later.

      3. loss = criterion(outputs, labels)
         Compare predictions to ground truth. CrossEntropyLoss gives a
         single number measuring how wrong the predictions are.

      4. loss.backward()
         Walk backward through the computation graph (backpropagation) and
         compute the gradient of the loss with respect to every parameter.
         These gradients say "if I increase this weight slightly, does the
         loss go up or down, and by how much?"

      5. optimizer.step()
         Use those gradients to nudge each weight in the direction that
         reduces loss. This is the actual learning step.

    What breaks if the order is wrong:
      - zero_grad after backward: you use stale gradients from a previous
        batch to update weights, then clear them. Wrong update every batch.
      - backward before forward: there's no computation graph yet.
        RuntimeError immediately.
      - step before backward: gradients are zero (or stale). The optimizer
        moves weights in a random or previous direction. Model doesn't learn.
    """
    config = load_config(config_path)

    torch.manual_seed(config.seed)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"Using device: {device}")

    # ── MLflow run ────────────────────────────────────────────────────────────
    # mlflow.start_run() opens a new experiment run. Everything logged inside
    # this block (params, metrics, artifacts) is stored under that run's ID
    # and visible in the MLflow UI at http://localhost:5000 after `mlflow ui`.
    mlflow.set_experiment(f"plant-app-{config.mode}")

    with mlflow.start_run(run_name=f"{config.mode}_lr{config.learning_rate}"):

        # Params are logged once — they describe the fixed settings of this run.
        # Metrics are logged per epoch — they describe how the run progressed.
        #
        # The distinction: a param never changes during a run (learning rate,
        # batch size, architecture). A metric changes over time (loss, accuracy).
        # MLflow stores them differently: params as key-value strings, metrics
        # as time-series so you can plot them across epochs in the UI.
        mlflow.log_params({
            "mode":          config.mode,
            "learning_rate": config.learning_rate,
            "batch_size":    config.batch_size,
            "num_epochs":    config.num_epochs,
            "image_size":    config.image_size,
            "val_split":     config.val_split,
            "seed":          config.seed,
            "num_classes":   config.num_classes(),
        })

        # ── Data ──────────────────────────────────────────────────────────────

        # Build two separate datasets with different transforms — one with
        # augmentation for training, one deterministic for validation.
        # We first collect all file paths and split the indices, then assign
        # each index to the correct dataset. This avoids the shared-object
        # problem that occurs when random_split wraps a single dataset and both
        # subsets mutate the same .transform attribute.
        all_samples: list[tuple] = []
    for cls in config.classes:
        cls_folder = config.data_path() / cls
        if not cls_folder.exists():
            continue
        for img in sorted(cls_folder.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                all_samples.append((img, config.classes.index(cls)))

    rng = random.Random(config.seed)
    rng.shuffle(all_samples)
    val_size = int(len(all_samples) * config.val_split)
    train_size = len(all_samples) - val_size
    train_samples = all_samples[val_size:]
    val_samples   = all_samples[:val_size]

    train_dataset = SampleDataset(train_samples, get_transforms(config.image_size, training=True))
    val_dataset   = SampleDataset(val_samples,   get_transforms(config.image_size, training=False))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    # ── Model, loss, optimizer ────────────────────────────────────────────────

    model = build_model(config.num_classes()).to(device)
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer: adapts the learning rate per parameter automatically,
    # which tends to converge faster than plain SGD on small datasets.
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)

    # ── Training loop ─────────────────────────────────────────────────────────

    print(f"\nTraining '{config.mode}' for {config.num_epochs} epochs")
    print(f"  Train samples: {train_size}  |  Val samples: {val_size}")
    print(f"  Classes ({config.num_classes()}): {config.classes}\n")

    best_val_acc = 0.0
    save_path = Path(config.model_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.num_epochs + 1):

        # ── Train phase ───────────────────────────────────────────────────────
        model.train()  # re-enables dropout/batchnorm training behaviour
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Step 1: clear gradients from last batch
            optimizer.zero_grad()

            # Step 2: forward pass — get predictions
            outputs = model(images)

            # Step 3: compute loss
            loss = criterion(outputs, labels)

            # Step 4: backpropagation — compute gradients
            loss.backward()

            # Step 5: update weights using gradients
            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = running_correct / running_total

        # ── Val phase ─────────────────────────────────────────────────────────
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:>2}/{config.num_epochs} | "
            f"train loss {train_loss:.4f}  acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f}  acc {val_acc:.3f}"
        )

        # Log metrics for this epoch. The `step` argument is the x-axis in
        # the MLflow UI — without it, all epochs collapse to one point.
        mlflow.log_metrics({
            "train_loss": train_loss,
            "train_acc":  train_acc,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
        }, step=epoch)

        # Save only when val accuracy improves — best checkpoint, not last.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (val_acc={val_acc:.3f})")

    mlflow.log_artifact(str(save_path), artifact_path="model")
    print(f"\nBest val accuracy: {best_val_acc:.3f} — model saved to {save_path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()
    train_model(args.config)
