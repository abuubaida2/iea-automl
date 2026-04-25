"""IEA-AutoML configuration constants."""

# Demo mode hard caps (mandatory for CPU budget compliance)
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 300
TEST_SAMPLES = 300
MAX_EPOCHS = 5
PATIENCE = 3
RANDOM_SEED = 42

# Optimization
BO_TRIALS = 5
NSGA2_TRIALS = 10
NSGA2_POP_SIZE = 10
MIN_BO_TRIALS = 3
MIN_NSGA2_TRIALS = 5
PHASE_SWITCH_PATIENCE = 2
PHASE_SWITCH_MIN_DELTA = 1e-3
MAX_EXTRA_SUGGESTIONS = 20
SURROGATE_PRUNE_THRESHOLD = 0.4
SURROGATE_MIN_TRIALS = 5
SEARCH_SPACE_PRUNE_THRESHOLD = 0.3
SEARCH_SPACE_PRUNE_AFTER = 5

# Paths
KNOWLEDGE_BASE_PATH = "knowledge_base.json"
OUTPUT_PLOTS_DIR = "outputs/plots"
MLFLOW_EXPERIMENT = "IEA-AutoML"

# Dataset-model mapping
DATASET_MODEL_PAIRS = [
    ("cifar10", "cnn"),
    ("fashion_mnist", "cnn"),
    ("imdb", "lstm"),
    ("adult", "mlp"),
]

DOMAIN_MAP = {
    "cifar10": "image",
    "fashion_mnist": "image",
    "imdb": "text",
    "adult": "tabular",
}

# Text processing
VOCAB_SIZE = 10000
MAX_SEQ_LENGTH = 200
