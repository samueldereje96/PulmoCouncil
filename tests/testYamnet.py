import os
import torch
import numpy as np
import joblib
from dotenv import load_dotenv
from sklearn.preprocessing import LabelEncoder
from rich.console import Console

# Modular Imports
from utils.data_loader import get_respiratory_data
from preprocessing.yamnetExtractor import get_preprocessor
from models.yamnetClassifier import get_classifier
from trainers.yamnetTrainer import prepare_data, train_model
from utils.evaluator import evaluate_model

console = Console()

def main():
    # 0. Setup & Config
    load_dotenv()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    HF_TOKEN = os.getenv("HF_TOKEN")
    DATASET_NAME = "Balanced_ICBHI"
    
    # Save paths for YAMNet member
    MODEL_SAVE_PATH = 'data/saved/yamnet/best_model_weight.pth'
    SCALER_PATH = 'data/saved/yamnet/std_scaler.bin'
    CLASSES_PATH = 'data/saved/yamnet/council_classes.npy'
    
    # Ensure all directories exist appropriately
    os.makedirs('data/saved/yamnet', exist_ok=True)
    os.makedirs('checkpoints/yamnet', exist_ok=True)

    console.rule("[bold green]PulmoCouncil: YAMNet Training")

    # 1. Secure Data Fetching
    features, labels = get_respiratory_data(DATASET_NAME, token=HF_TOKEN)

    # 2. YAMNet Feature Extraction
    console.print("[yellow]Extracting YAMNet Embeddings...[/yellow]")
    preprocessor = get_preprocessor(device)
    X = preprocessor.extract_embeddings(features)
    
    # Label Encoding
    le = LabelEncoder()
    y = le.fit_transform(labels)
    num_classes = len(le.classes_)

    # 3. Data Preparation
    train_loader, val_loader, scaler, class_weights = prepare_data(X, y, batch_size=32)

    # 4. Initialize the YAMNet Classifier
    # X.shape[1] should be 1024
    model = get_classifier(input_dim=X.shape[1], num_classes=num_classes).to(device)

    # 5. Training
    console.print(f"\n[bold blue]Training Council Member: YAMNet [/bold blue]")
    trained_model, best_val_loss = train_model(
        model, 
        train_loader, 
        val_loader, 
        device, 
        class_weights, 
        epochs=100
    )

    # 6. Save Artifacts
    torch.save(trained_model.state_dict(), MODEL_SAVE_PATH)
    joblib.dump(scaler, SCALER_PATH)
    np.save(CLASSES_PATH, le.classes_)
    
    console.print(f"\n[bold green]Success![/bold green] YAMNet member trained and saved.")

    # 7. Evaluate
    evaluate_model(trained_model, val_loader, device, le.classes_)

if __name__ == "__main__":
    main()
