"""
predict.py — inference functions for species and disease classification.

Each function loads the saved model weights, runs one image through the
network, and returns the predicted class name + confidence score.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.plant_app.config import load_config
from src.plant_app.model import build_model


# ── Transform ─────────────────────────────────────────────────────────────────
# Identical to the validation transform in train.py — no augmentation,
# just resize/crop/normalize to match what the model was trained on.

def _inference_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ── Model loader ──────────────────────────────────────────────────────────────

def _load_model(config_path: str | Path):
    """
    Loads a trained model from the path specified in the config.

    What is state_dict and why do we load that instead of the whole model?

    A PyTorch model has two parts:
      1. Architecture — the Python class (ResNet18) that defines the
         computation graph: which layers exist, how they connect.
      2. Weights (state_dict) — the learned numbers inside those layers,
         stored as a dict of {layer_name: tensor}.

    torch.save(model) saves BOTH as a pickled Python object. This is fragile:
    if you rename the class, move it to a different module, or change Python
    version, the pickle fails to load. You're also tightly coupled to the
    exact file path of the class definition at save time.

    torch.save(model.state_dict()) saves ONLY the weights dict — plain tensors,
    no Python object references. To reload, you reconstruct the architecture
    yourself (build_model), then call model.load_state_dict() to pour the
    saved numbers back in. This is portable, version-safe, and the standard
    practice for sharing trained models.
    """
    config = load_config(config_path)
    model = build_model(config.num_classes())

    weights_path = Path(config.model_save_path)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"No saved model at {weights_path}. Run training first."
        )

    # map_location="cpu" means: load the weights onto CPU regardless of
    # where they were saved from (MPS/GPU). Safe default for inference.
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    # eval() mode: disables dropout and switches BatchNorm to use its
    # running statistics instead of batch statistics. Required for inference —
    # without it, predictions vary randomly between calls on the same image.
    model.eval()
    return model, config


# ── Public prediction functions ───────────────────────────────────────────────

def predict_species(image_path: str | Path,
                    config_path: str | Path = "config_species.yaml"
                    ) -> dict[str, str | float]:
    """
    Predicts the houseplant species in an image.

    Returns:
        {"species": "monstera", "confidence": 0.94}
    """
    model, config = _load_model(config_path)
    transform = _inference_transform(config.image_size)

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # add batch dimension: [1, 3, H, W]

    with torch.no_grad():
        logits = model(tensor)              # raw scores, shape [1, num_classes]

    # softmax converts raw scores to probabilities that sum to 1.
    # The highest probability is our prediction; its value is the confidence.
    probs = F.softmax(logits, dim=1)
    confidence, class_idx = probs.max(dim=1)

    return {
        "species": config.classes[class_idx.item()],
        "confidence": round(confidence.item(), 4),
    }


def predict_disease(image_path: str | Path,
                    config_path: str | Path = "config_disease.yaml"
                    ) -> dict[str, str | float]:
    """
    Predicts the disease class in an image (trained on PlantVillage crop data).

    Returns:
        {"disease": "Tomato___Early_blight", "confidence": 0.87}

    Note: this model was trained on crop data (tomato, potato) as a proof of
    concept. It will not reliably classify diseases on houseplants.
    """
    model, config = _load_model(config_path)
    transform = _inference_transform(config.image_size)

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)

    probs = F.softmax(logits, dim=1)
    confidence, class_idx = probs.max(dim=1)

    return {
        "disease": config.classes[class_idx.item()],
        "confidence": round(confidence.item(), 4),
    }
