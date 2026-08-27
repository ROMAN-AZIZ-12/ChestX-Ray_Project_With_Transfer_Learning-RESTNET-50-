
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import config

class ModelTrainer:
    def __init__(self, model):
        self.model = model

    def get_class_weights(self, train_gen):
        labels = train_gen.classes
        weights = compute_class_weight(class_weight="balanced", classes=np.unique(labels), y=labels)
        return dict(enumerate(weights))

    def get_callbacks(self):
        early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        checkpoint = ModelCheckpoint(config.MODEL_PATH, monitor="val_loss", save_best_only=True)
        return [early_stop, checkpoint]

    def train_head(self, train_gen, val_gen):
        class_weights = self.get_class_weights(train_gen)
        history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=config.EPOCHS_HEAD,
            class_weight=class_weights,
            callbacks=self.get_callbacks(),
            verbose=1
        )
        return history

    def fine_tune(self, train_gen, val_gen):
        class_weights = self.get_class_weights(train_gen)
        history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=config.EPOCHS_FINE_TUNE,
            class_weight=class_weights,
            callbacks=self.get_callbacks(),
            verbose=1
        )
        return history
