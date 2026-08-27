
import os

# dataset paths - update DATASET_ROOT after checking Kaggle input folder structure
DATASET_ROOT = "/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray"
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
VAL_DIR = os.path.join(DATASET_ROOT, "val")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

# output paths
OUTPUT_DIR = "/kaggle/working/outputs"
MODEL_DIR = "/kaggle/working/models"
MODEL_PATH = os.path.join(MODEL_DIR, "pneumonia_resnet50_model.keras")

# image settings
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
BATCH_SIZE = 32

# training settings
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 8
LEARNING_RATE_HEAD = 0.001
LEARNING_RATE_FINE_TUNE = 0.00001
FINE_TUNE_AT_LAYER = 143  # unfreeze from this layer onward in ResNet50 (last block)

# class names
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
