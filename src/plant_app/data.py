"""
data.py — dataset utilities for plant-app.

Provides:
  - get_class_counts(data_dir): inventory of images per class folder
  - PlantDataset: a PyTorch Dataset that serves (image_tensor, label_index) pairs
"""

import os
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset


def get_class_counts(data_dir: str | Path) -> dict[str, int]:
    """
    Walks data_dir and returns {class_name: image_count} for every subfolder.

    Expected layout:
        data_dir/
            monstera/   <- class folder
                img1.jpg
                img2.jpg
            pothos/
                ...

    Why this function exists: before training you want to know if your
    classes are balanced. A model trained on 200 monstera images and 20
    ZZ plant images will be biased — it will learn to guess "monstera"
    because that's usually right. Seeing the counts first lets you catch
    that before you waste a training run.
    """
    data_dir = Path(data_dir)
    counts: dict[str, int] = {}

    for class_folder in sorted(data_dir.iterdir()):
        if not class_folder.is_dir():
            continue
        images = [
            f for f in class_folder.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        counts[class_folder.name] = len(images)

    return counts


class PlantDataset(Dataset):
    """
    A PyTorch Dataset for image classification.

    PyTorch's DataLoader (which handles batching, shuffling, and parallel
    loading) requires a Dataset object. Dataset is a contract: implement
    __len__ and __getitem__, and DataLoader knows how to use it. Those two
    methods are the entire interface — everything else in this class is
    just setup to make them work.

    Args:
        data_dir:  folder structured as data_dir/class_name/image.jpg
        classes:   ordered list of class names; position = label integer.
                   Must match the order in your YAML config so that label 0
                   always means the same class across training and inference.
        transform: a torchvision transforms pipeline (resize, normalize, etc.)
                   If None, images are returned as raw PIL Images — fine for
                   testing, wrong for training (the model needs tensors).
    """

    def __init__(
        self,
        data_dir: str | Path,
        classes: list[str],
        transform=None,
    ):
        self.data_dir = Path(data_dir)
        self.classes = classes
        self.transform = transform

        # class_to_idx maps "monstera" -> 0, "pothos" -> 1, etc.
        # We build it from the ordered `classes` list (not by scanning the
        # folder) so the mapping is deterministic and matches the YAML.
        self.class_to_idx: dict[str, int] = {
            cls: idx for idx, cls in enumerate(classes)
        }

        # Build the flat list of (image_path, label_int) pairs.
        # Storing paths (not loaded images) keeps memory usage tiny — a
        # dataset of 1600 paths is kilobytes; 1600 loaded images is gigabytes.
        self.samples: list[tuple[Path, int]] = []
        for cls in classes:
            class_folder = self.data_dir / cls
            if not class_folder.exists():
                continue
            for img_path in sorted(class_folder.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self) -> int:
        """
        Returns the total number of images in the dataset.

        DataLoader calls this to know how many batches to produce per epoch.
        Without it, DataLoader can't divide the data into batches or know
        when one full pass through the data (one epoch) is complete.
        """
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """
        Loads and returns one (image_tensor, label) pair by index.

        DataLoader calls this repeatedly — once per sample per epoch — using
        indices from 0 to len(dataset)-1 (shuffled if shuffle=True).

        What happens step by step:
          1. Look up the file path and integer label for index `idx`.
          2. Open the image from disk with PIL. We use PIL because torchvision
             transforms expect PIL Images as input.
          3. Convert to RGB. Some images are RGBA (transparency channel) or
             grayscale — converting to RGB ensures every image has exactly
             3 channels, which is what ResNet expects.
          4. Apply the transform pipeline (resize -> center crop -> to tensor ->
             normalize). This is where a PIL Image becomes a float32 tensor
             of shape [3, H, W] with values in roughly [-2, 2].
          5. Return the tensor and the label integer.

        If you removed the transform call: __getitem__ would return a PIL
        Image instead of a tensor. DataLoader would then try to stack PIL
        Images into a batch, fail with a TypeError, and training would never
        start. The transform is not optional once you're past testing.
        """
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
