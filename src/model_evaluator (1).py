
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import config

class ModelEvaluator:
    def __init__(self, model):
        self.model = model

    def get_predictions(self, test_gen):
        probs = self.model.predict(test_gen)
        preds = (probs > 0.5).astype(int).flatten()
        y_true = test_gen.classes
        return y_true, preds, probs.flatten()

    def evaluate(self, test_gen):
        y_true, preds, probs = self.get_predictions(test_gen)

        report = classification_report(y_true, preds, target_names=config.CLASS_NAMES)
        cm = confusion_matrix(y_true, preds)
        auc = roc_auc_score(y_true, probs)
        f1 = f1_score(y_true, preds)

        print(report)
        print(f"ROC-AUC: {auc:.4f}")
        print(f"F1 Score: {f1:.4f}")

        return {
            "y_true": y_true,
            "preds": preds,
            "probs": probs,
            "confusion_matrix": cm,
            "roc_auc": auc,
            "f1": f1,
            "report": report
        }
