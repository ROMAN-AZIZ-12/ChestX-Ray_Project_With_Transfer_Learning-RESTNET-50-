
import os
from tensorflow.keras.models import load_model
import config

class ModelPersistence:
    def __init__(self):
        os.makedirs(config.MODEL_DIR, exist_ok=True)

    def save(self, model, path=None):
        save_path = path or config.MODEL_PATH
        model.save(save_path)
        print(f"model saved to {save_path}")

    def load(self, path=None):
        load_path = path or config.MODEL_PATH
        return load_model(load_path)
