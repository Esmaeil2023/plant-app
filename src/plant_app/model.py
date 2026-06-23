"""
model.py — builds the classification model for plant-app.

We use transfer learning: start from a ResNet-18 pretrained on ImageNet,
then replace only the final layer to output our number of classes.
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int) -> nn.Module:
    """
    Loads pretrained ResNet-18 and replaces its output layer.

    Args:
        num_classes: number of output classes (8 for species, 7 for disease).

    Returns:
        A PyTorch Module ready for training or inference.
    """
    # Load ResNet-18 with weights pretrained on ImageNet.
    #
    # "Pretrained" means these weights were produced by training on ~1.2 million
    # images across 1000 categories (ImageNet). The early layers learned
    # general visual features — edges, textures, color gradients — that are
    # useful for almost any image task, not just ImageNet categories.
    # We get all that for free instead of learning from scratch.
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # What is model.fc?
    # ResNet-18's architecture ends with a fully connected (Linear) layer
    # called `fc` (fully connected). By default it's:
    #     nn.Linear(in_features=512, out_features=1000)
    # — 512 features in, 1000 class scores out (one per ImageNet category).
    #
    # We need out_features to match OUR number of classes, not 1000.
    # So we replace just this one layer with a new Linear layer that has
    # the same 512 inputs but our own output size.
    in_features = model.fc.in_features  # 512 for ResNet-18
    model.fc = nn.Linear(in_features, num_classes)

    # Why replace only this layer and not the whole network?
    # All the layers before fc (the "backbone") already contain learned
    # visual knowledge from ImageNet. Replacing them with random weights
    # would throw that away and force the network to relearn from our
    # small dataset (~200 images/class), which is not enough.
    # By keeping the backbone frozen in meaning (we'll fine-tune it, but
    # it starts from a good place) and only replacing the classification
    # head, we adapt the model to our task with far less data and time.

    return model
