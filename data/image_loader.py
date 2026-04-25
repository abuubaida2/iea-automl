"""Image dataset loaders: CIFAR-10 and Fashion-MNIST via torchvision."""

import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
from config import TRAIN_SAMPLES, VAL_SAMPLES, TEST_SAMPLES, RANDOM_SEED


def _subset_dataset(dataset, n_samples, seed=RANDOM_SEED):
    """Deterministically select a random subset of a dataset."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(dataset))[:n_samples]
    return Subset(dataset, indices.tolist())


def load_cifar10():
    """Load CIFAR-10, normalize, and subset for demo mode."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_full = torchvision.datasets.CIFAR10(
        root="./data_cache", train=True, download=True, transform=transform
    )
    test_full = torchvision.datasets.CIFAR10(
        root="./data_cache", train=False, download=True, transform=transform
    )

    train_set = _subset_dataset(train_full, TRAIN_SAMPLES, seed=RANDOM_SEED)
    val_set = _subset_dataset(test_full, VAL_SAMPLES, seed=RANDOM_SEED + 1)
    test_set = _subset_dataset(test_full, TEST_SAMPLES, seed=RANDOM_SEED + 2)

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "input_info": {"in_channels": 3, "img_size": 32, "num_classes": 10},
    }


def load_fashion_mnist():
    """Load Fashion-MNIST, normalize, and subset for demo mode."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_full = torchvision.datasets.FashionMNIST(
        root="./data_cache", train=True, download=True, transform=transform
    )
    test_full = torchvision.datasets.FashionMNIST(
        root="./data_cache", train=False, download=True, transform=transform
    )

    train_set = _subset_dataset(train_full, TRAIN_SAMPLES, seed=RANDOM_SEED)
    val_set = _subset_dataset(test_full, VAL_SAMPLES, seed=RANDOM_SEED + 1)
    test_set = _subset_dataset(test_full, TEST_SAMPLES, seed=RANDOM_SEED + 2)

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "input_info": {"in_channels": 1, "img_size": 28, "num_classes": 10},
    }
