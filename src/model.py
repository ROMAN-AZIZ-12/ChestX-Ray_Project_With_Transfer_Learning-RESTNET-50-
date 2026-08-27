
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import config

class ResNetModelBuilder:
    def __init__(self):
        self.input_shape = (config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        self.base_model = None
        self.model = None

    def build_base(self):
        base = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=self.input_shape
        )
        base.trainable = False  # freeze for the head-training stage
        self.base_model = base
        return base

    def build_head(self):
        x = self.base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation="relu")(x)
        x = Dropout(0.3)(x)
        output = Dense(1, activation="sigmoid")(x)

        model = Model(inputs=self.base_model.input, outputs=output)
        model.compile(
            optimizer=Adam(learning_rate=config.LEARNING_RATE_HEAD),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        self.model = model
        return model

    def unfreeze_for_fine_tuning(self):
        # unfreeze the last block of ResNet50, keep earlier layers frozen
        self.base_model.trainable = True
        for layer in self.base_model.layers[:config.FINE_TUNE_AT_LAYER]:
            layer.trainable = False

        self.model.compile(
            optimizer=Adam(learning_rate=config.LEARNING_RATE_FINE_TUNE),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        return self.model

    def summary(self):
        self.model.summary()
