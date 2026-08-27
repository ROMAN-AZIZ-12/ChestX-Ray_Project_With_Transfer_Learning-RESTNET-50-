

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input


class DataAugmentor:
    def __init__(self):
        self.preprocess_fn = preprocess_input

    def train_generator(self):
        # ResNet50 expects its own preprocess_input, not a simple 1/255 rescale
        return ImageDataGenerator(
            preprocessing_function=self.preprocess_fn,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True
        )

    def eval_generator(self):
        # no augmentation for val/test, just the matching preprocessing
        return ImageDataGenerator(preprocessing_function=self.preprocess_fn)
