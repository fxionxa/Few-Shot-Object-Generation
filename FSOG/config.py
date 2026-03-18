import os

DATA_ROOT = os.path.join(os.getcwd(), "data")

CATEGORIES = [
    "bench",
    "bicycle",
    "car",
    "chair",
    "couch",
    "hydrant",
    "parkingmeter",
    "stopsign"
]

IMAGE_SIZE = 128
BATCH_SIZE = 4

NUM_VIEWS = 5
NUM_EPOCHS = 20
NUM_POINTS = 2048

TRAIN_SPLIT = 0.8
SEED = 42
LEARNING_RATE = 1e-4

DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"