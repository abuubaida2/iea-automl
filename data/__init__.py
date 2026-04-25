from data.image_loader import load_cifar10, load_fashion_mnist
from data.text_loader import load_imdb
from data.tabular_loader import load_adult

_LOADERS = {
    "cifar10": load_cifar10,
    "fashion_mnist": load_fashion_mnist,
    "imdb": load_imdb,
    "adult": load_adult,
}


def load_dataset(name):
    """Load and preprocess a dataset by name, returning subsetted train/val/test splits."""
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(_LOADERS.keys())}")
    return _LOADERS[name]()
