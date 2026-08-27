
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config


class DataLoader:
    def __init__(self):
        self.img_size = (config.IMG_HEIGHT, config.IMG_WIDTH)
        self.batch_size = config.BATCH_SIZE

    def load_train(self, generator):
        return generator.flow_from_directory(
            config.TRAIN_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode="binary",
            classes=config.CLASS_NAMES,
            shuffle=True
        )

    def load_val(self, generator):
        return generator.flow_from_directory(
            config.VAL_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode="binary",
            classes=config.CLASS_NAMES,
            shuffle=False
        )

    def load_test(self, generator):
        return generator.flow_from_directory(
            config.TEST_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode="binary",
            classes=config.CLASS_NAMES,
            shuffle=False
        )
