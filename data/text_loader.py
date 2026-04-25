"""Text dataset loader: IMDB Movie Reviews via HuggingFace datasets."""

import numpy as np
import torch
from torch.utils.data import TensorDataset
from collections import Counter
from datasets import load_dataset as hf_load_dataset
from config import TRAIN_SAMPLES, VAL_SAMPLES, TEST_SAMPLES, RANDOM_SEED, VOCAB_SIZE, MAX_SEQ_LENGTH


def _build_vocab(texts, max_vocab):
    """Build word-to-index mapping from training texts."""
    counter = Counter()
    for text in texts:
        counter.update(text.lower().split())
    # Reserve 0=pad, 1=unk
    most_common = counter.most_common(max_vocab - 2)
    word2idx = {"<pad>": 0, "<unk>": 1}
    for idx, (word, _) in enumerate(most_common):
        word2idx[word] = idx + 2
    return word2idx


def _encode_texts(texts, word2idx, max_len):
    """Convert texts to padded integer sequences."""
    encoded = []
    for text in texts:
        tokens = text.lower().split()
        indices = [word2idx.get(w, 1) for w in tokens[:max_len]]
        indices = indices + [0] * (max_len - len(indices))
        encoded.append(indices)
    return np.array(encoded, dtype=np.int64)


def load_imdb():
    """Load IMDB, tokenize, pad, and subset for demo mode."""
    ds = hf_load_dataset("imdb")
    rng = np.random.RandomState(RANDOM_SEED)

    # Sample subsets
    train_total = TRAIN_SAMPLES + VAL_SAMPLES
    train_indices = rng.permutation(len(ds["train"]))[:train_total]
    test_indices = rng.permutation(len(ds["test"]))[:TEST_SAMPLES]

    train_texts = [ds["train"][int(i)]["text"] for i in train_indices[:TRAIN_SAMPLES]]
    train_labels = [ds["train"][int(i)]["label"] for i in train_indices[:TRAIN_SAMPLES]]
    val_texts = [ds["train"][int(i)]["text"] for i in train_indices[TRAIN_SAMPLES:]]
    val_labels = [ds["train"][int(i)]["label"] for i in train_indices[TRAIN_SAMPLES:]]
    test_texts = [ds["test"][int(i)]["text"] for i in test_indices]
    test_labels = [ds["test"][int(i)]["label"] for i in test_indices]

    # Build vocabulary from training data only
    word2idx = _build_vocab(train_texts, VOCAB_SIZE)

    # Encode
    X_train = _encode_texts(train_texts, word2idx, MAX_SEQ_LENGTH)
    X_val = _encode_texts(val_texts, word2idx, MAX_SEQ_LENGTH)
    X_test = _encode_texts(test_texts, word2idx, MAX_SEQ_LENGTH)

    train_set = TensorDataset(
        torch.from_numpy(X_train), torch.tensor(train_labels, dtype=torch.long)
    )
    val_set = TensorDataset(
        torch.from_numpy(X_val), torch.tensor(val_labels, dtype=torch.long)
    )
    test_set = TensorDataset(
        torch.from_numpy(X_test), torch.tensor(test_labels, dtype=torch.long)
    )

    return {
        "train": train_set,
        "val": val_set,
        "test": test_set,
        "input_info": {
            "vocab_size": VOCAB_SIZE,
            "max_seq_length": MAX_SEQ_LENGTH,
            "num_classes": 2,
        },
    }
