# Chest X-Ray Pneumonia Detection with ResNet50 Transfer Learning

A pretrained ResNet50 fine-tuned to classify chest X-rays as NORMAL or PNEUMONIA. Built as a comparison against a from-scratch CNN trained on the same dataset, to see what pretrained ImageNet features add to a medical imaging task.

## Dataset

Chest X-Ray Images (Pneumonia), same dataset used in the CNN project. 5,216 training images, 16 validation images, 624 test images, across two classes.

## Approach

Two-stage transfer learning:

1. Head training: ResNet50 loaded with ImageNet weights, base fully frozen, a new classification head (GlobalAveragePooling, Dense, Dropout, sigmoid output) trained on top.
2. Fine-tuning: the last block of ResNet50 unfrozen and trained at a much lower learning rate, so the pretrained features adapt slightly to X-ray images without being destroyed.

Images resized to 224x224 and preprocessed with ResNet50's own preprocessing function, not a simple rescale. Class weighting used throughout to handle the imbalance between NORMAL and PNEUMONIA classes.

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 92% |
| ROC-AUC | 0.9635 |
| F1 Score | 0.9352 |
| Precision (NORMAL) | 0.90 |
| Recall (NORMAL) | 0.88 |
| Precision (PNEUMONIA) | 0.93 |
| Recall (PNEUMONIA) | 0.94 |

## CNN vs ResNet50 Comparison

| Metric | From-Scratch CNN | ResNet50 Transfer Learning |
|---|---|---|
| F1 Score | 0.917 | 0.935 |
| ROC-AUC | 0.959 | 0.964 |

ResNet50 edges out the from-scratch CNN on both F1 and ROC-AUC, despite the dataset being fairly specialized (grayscale medical X-rays vs the natural images ResNet50 was pretrained on). The gain is modest rather than dramatic, most of the useful signal in this dataset is learnable from scratch given enough training images, but the pretrained low-level features (edges, textures) still gave the model a head start and let it converge to a slightly better optimum.

## How to Run

1. Add the Chest X-Ray Images (Pneumonia) dataset in Kaggle.
2. Update the dataset path in the config file to match Kaggle's input panel.
3. Run the pipeline script, which handles data loading, augmentation, model building, head training, fine-tuning, evaluation, and saving in one call.
