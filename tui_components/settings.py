# Model registry mapping UI labels to dynamic module paths

MODELS = {
    "PANN-Cnn14": {
        "preprocessor": "preprocessing.pannExtractor",
        "model": "models.pannClassifier",
        "trainer": "trainers.pannTrainer",
        "save_dir": "pann"
    },
    "PANN-CNN14-KAN": {
        "preprocessor": "preprocessing.pannExtractor",
        "model": "models.pannKanClassifier",
        "trainer": "trainers.pannKanTrainer",
        "save_dir": "pann-kan"
    },
    "YAMNet": {
        "preprocessor": "preprocessing.yamnetExtractor",
        "model": "models.yamnetClassifier",
        "trainer": "trainers.yamnetTrainer",
        "save_dir": "yamnet"
    }
}
