"""
tests/test_data.py — tests for get_class_counts and PlantDataset.

We generate tiny fake datasets in a temp directory rather than relying on
real images. This keeps tests fast, self-contained, and runnable without
the iNaturalist data downloaded. PIL lets us create valid image files
programmatically with just a few lines.
"""

import pytest
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms

from src.plant_app.data import get_class_counts, PlantDataset


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_dataset(tmp_path):
    """
    Creates a minimal folder structure with 3 classes and 2 images each:

        tmp_path/
            class_a/  img_0.jpg  img_1.jpg
            class_b/  img_0.jpg  img_1.jpg
            class_c/  img_0.jpg  img_1.jpg

    tmp_path is a pytest built-in fixture that gives you a unique temporary
    directory that is automatically cleaned up after the test run.

    Images are 64x64 solid-color blocks — small enough to be instant,
    valid enough for PIL and torchvision to process without errors.
    """
    classes = ["class_a", "class_b", "class_c"]
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # red, green, blue

    for cls, color in zip(classes, colors):
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(2):
            img = Image.new("RGB", (64, 64), color=color)
            img.save(cls_dir / f"img_{i}.jpg")

    return tmp_path, classes


# ── Tests for get_class_counts ────────────────────────────────────────────────

def test_get_class_counts_returns_all_classes(fake_dataset):
    """
    Checks that every class folder is represented in the output dict.

    Why this matters: if get_class_counts silently skips a folder (e.g.
    because of a hidden file or extension mismatch), you'd never notice
    until you trained a model with the wrong number of classes.
    """
    data_dir, classes = fake_dataset
    counts = get_class_counts(data_dir)

    assert set(counts.keys()) == set(classes)


def test_get_class_counts_correct_numbers(fake_dataset):
    """
    Checks that the count per class is exactly right (2 images each here).

    "Ran without error" is not enough — get_class_counts could return
    {class_a: 0} and still not crash. This assertion confirms the actual
    numbers are correct.
    """
    data_dir, _ = fake_dataset
    counts = get_class_counts(data_dir)

    for cls, count in counts.items():
        assert count == 2, f"Expected 2 images for {cls}, got {count}"


def test_get_class_counts_ignores_non_images(fake_dataset):
    """
    Checks that non-image files (like .DS_Store or .txt) don't inflate counts.

    macOS drops .DS_Store in every folder it touches. Without explicit
    extension filtering, counts would be wrong on any Mac.
    """
    data_dir, _ = fake_dataset
    # Plant a stray file in one class folder
    (data_dir / "class_a" / "notes.txt").write_text("not an image")
    (data_dir / "class_a" / ".DS_Store").write_bytes(b"")

    counts = get_class_counts(data_dir)
    assert counts["class_a"] == 2  # still 2, not 4


# ── Tests for PlantDataset ────────────────────────────────────────────────────

def test_dataset_length(fake_dataset):
    """
    Checks that __len__ returns the total image count across all classes.

    3 classes × 2 images = 6. If __len__ returned something else, DataLoader
    would produce the wrong number of batches per epoch.
    """
    data_dir, classes = fake_dataset
    dataset = PlantDataset(data_dir, classes)

    assert len(dataset) == 6


def test_dataset_getitem_returns_correct_types(fake_dataset):
    """
    Checks that __getitem__ returns a (tensor, int) pair when a transform
    is provided.

    This is the contract DataLoader depends on: it calls __getitem__ for
    every index and expects a tensor it can stack into a batch. Getting
    back a PIL Image or a float label would break collation silently.
    """
    data_dir, classes = fake_dataset
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    dataset = PlantDataset(data_dir, classes, transform=transform)

    image, label = dataset[0]

    assert isinstance(image, torch.Tensor), "image should be a tensor"
    assert isinstance(label, int), "label should be an int"


def test_dataset_tensor_shape(fake_dataset):
    """
    Checks that the image tensor has the expected shape [C, H, W].

    PyTorch convention is channels-first: [3, 32, 32] for a 32×32 RGB image.
    If the shape is wrong, the model's first layer will throw a dimension
    mismatch error — but only at training time, not here. Catching it in
    tests is cheaper.
    """
    data_dir, classes = fake_dataset
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    dataset = PlantDataset(data_dir, classes, transform=transform)

    image, _ = dataset[0]

    assert image.shape == torch.Size([3, 32, 32])


def test_dataset_label_range(fake_dataset):
    """
    Checks that every label is a valid index into the class list.

    If a label is out of range (e.g. 3 when there are only 3 classes,
    making valid indices 0-2), CrossEntropyLoss will raise an index error
    during training. Better to catch it here.
    """
    data_dir, classes = fake_dataset
    dataset = PlantDataset(data_dir, classes)

    for _, label in dataset:
        assert 0 <= label < len(classes), f"Label {label} out of range"


def test_dataset_without_transform_returns_pil(fake_dataset):
    """
    Checks that omitting a transform gives back a PIL Image, not a tensor.

    This confirms the transform is applied conditionally (the `if self.transform`
    guard), which is what makes the class usable in tests without a full
    torchvision pipeline.
    """
    data_dir, classes = fake_dataset
    dataset = PlantDataset(data_dir, classes, transform=None)

    image, _ = dataset[0]

    assert isinstance(image, Image.Image)
