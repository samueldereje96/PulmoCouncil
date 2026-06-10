import os
import torch
import numpy as np
import joblib
from dotenv import load_dotenv
from sklearn.preprocessing import LabelEncoder
from rich.console import Console

# Modular Imports (Updated for KAN member)
from utils.data_loader import get_respiratory_data
from preprocessing.pannExtractor import get_preprocessor 
from models.pannKanClassifier import get_kan_classifier as get_classifier # KAN Member
from trainers.pannKanTrainer import prepare_data, train_model           # KAN Trainer
from utils.evaluator import evaluate_model

console = Console()

def main():
    # 0. Setup & Config
    load_dotenv()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    HF_TOKEN = os.getenv("HF_TOKEN")
    DATASET_NAME = "Balanced_ICBHI"
    
    # We save these specifically as 'kan' components for the council
    MODEL_SAVE_PATH = 'data/saved/kan/best_model_weight.pth'
    SCALER_PATH = 'data/saved/kan/std_scaler.bin'
    CLASSES_PATH = 'data/saved/kan/council_classes.npy'
    
    console.rule("[bold green]PulmoCouncil: PANN-KAN Training")

    # 1. Secure Data Fetching
    features, labels = get_respiratory_data(DATASET_NAME, token=HF_TOKEN)

    # 2. PANN Feature Extraction
    # Turning raw audio into 6144-D embeddings (Mean + Max pooling)
    console.print("[yellow]Extracting PANN Embeddings...[/yellow]")
    preprocessor = get_preprocessor(device)
    X = preprocessor.extract_embeddings(features)
    
    # Label Encoding
    le = LabelEncoder()
    y = le.fit_transform(labels)
    num_classes = len(le.classes_)
    
    # Ensure save directory exists
    os.makedirs('data/saved/kan', exist_ok=True)

    # 3. Data Preparation
    # prepare_data will handle our stratified split and return the scaler
    train_loader, val_loader, scaler, class_weights = prepare_data(X, y, batch_size=32)

    # 4. Initialize the PANN KAN Classifier
    # X.shape[1] is 6144 based on the latest Mean + Max pooling strategy
    model = get_classifier(input_dim=X.shape[1], num_classes=num_classes).to(device)

    # 5. Training
    console.print(f"\n[bold blue]Training Council Member: KAN [/bold blue]")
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
    
    console.print(f"\n[bold green]Success![/bold green] KAN member trained and saved.")

    # 7. Evaluate
    evaluate_model(trained_model, val_loader, device, le.classes_)

if __name__ == "__main__":
    main()