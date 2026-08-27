
from data_loader import DataLoader
from data_augmentor import DataAugmentor
from model import ResNetModelBuilder
from model_training import ModelTrainer
from model_evaluator import ModelEvaluator
from result_visualizer import ResultsVisualizer
from model_persistance import ModelPersistence


class ResNetTransferPipeline:
    def __init__(self):
        self.loader = DataLoader()
        self.augmentor = DataAugmentor()
        self.builder = ResNetModelBuilder()
        self.visualizer = ResultsVisualizer()
        self.persistence = ModelPersistence()

    def run(self):
        # step 1+2: data generators
        train_gen = self.loader.load_train(self.augmentor.train_generator())
        val_gen = self.loader.load_val(self.augmentor.eval_generator())
        test_gen = self.loader.load_test(self.augmentor.eval_generator())

        # step 3: build model, base frozen
        self.builder.build_base()
        model = self.builder.build_head()
        self.builder.summary()

        # step 4a: train the head only
        trainer = ModelTrainer(model)
        print("training classification head, base frozen")
        history_head = trainer.train_head(train_gen, val_gen)

        # step 4b: unfreeze last block, fine-tune at low LR
        model = self.builder.unfreeze_for_fine_tuning()
        print("fine-tuning last ResNet50 block")
        history_finetune = trainer.fine_tune(train_gen, val_gen)

        # step 5: evaluate on unseen test set
        evaluator = ModelEvaluator(model)
        results = evaluator.evaluate(test_gen)

        # step 6: visuals
        self.visualizer.plot_training_curves(history_head, "training_curves_head.png")
        self.visualizer.plot_training_curves(history_finetune, "training_curves_finetune.png")
        self.visualizer.plot_confusion_matrix(results["confusion_matrix"])
        self.visualizer.plot_roc_curve(results["y_true"], results["probs"])

        # step 7: save
        self.persistence.save(model)

        return model, (history_head, history_finetune), results
