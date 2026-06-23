"""
config.py — loads training configuration from a YAML file.

WHY THIS FILE EXISTS:
Every hyperparameter and path that varies between runs (learning rate,
batch size, which dataset to use) lives in a YAML file, not in code.
config.py is just the bridge that reads the YAML and hands you a plain
Python object. The payoff: you can retrain with different settings by
changing one YAML line, not by editing code. Two modes, one codebase.
"""

from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class Config:
    """
    Holds every setting a training run needs.

    Using a dataclass (instead of a raw dict) gives you attribute access
    (config.lr instead of config["lr"]) and makes it easy to add type
    hints and default values in one place.
    """

    # -- Identity --
    mode: str                    # "species" or "disease" — which task we're training

    # -- Data --
    data_dir: str                # root folder: data/raw/species or data/raw/disease
    classes: list[str]           # ordered list of class names; index = label integer

    # -- Preprocessing --
    image_size: int              # images are resized to image_size × image_size pixels
    val_split: float             # fraction of data held out for validation (e.g. 0.2)

    # -- Training --
    batch_size: int
    learning_rate: float
    num_epochs: int

    # -- Output --
    model_save_path: str         # where to write the trained .pt file

    # -- Optional extras with defaults --
    seed: int = 42               # random seed for reproducible train/val splits
    num_workers: int = 2         # DataLoader worker processes for parallel image loading

    def num_classes(self) -> int:
        """Convenience: length of the class list is the model's output size."""
        return len(self.classes)

    def data_path(self) -> Path:
        """Returns data_dir as a Path object for easy joining."""
        return Path(self.data_dir)


def load_config(yaml_path: str | Path) -> Config:
    """
    Reads a YAML file and returns a Config object.

    Why not just use the raw dict from yaml.safe_load?
    Because a dict gives no IDE autocomplete, no typo detection at load
    time, and no single place to see what fields are valid. The dataclass
    acts as a schema: if the YAML is missing a required field, you get a
    clear TypeError here rather than a cryptic KeyError somewhere in train.py.
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    return Config(**raw)
