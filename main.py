import os
import argparse
import importlib
import torch
import numpy as np
import joblib
from dotenv import load_dotenv
from sklearn.preprocessing import LabelEncoder
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

# Modular Components
from utils.data_loader import get_respiratory_data
from utils.evaluator import evaluate_model
from tui_components.settings import MODELS

console = Console()

def run_pipeline(model_key: str):
    """Executes the deep learning pipeline for a given model."""
    load_dotenv()
    HF_TOKEN = os.getenv("HF_TOKEN")
    DATASET_NAME = "Balanced_ICBHI"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if model_key not in MODELS:
        console.print(f"[bold red]Error:[/bold red] Model '{model_key}' not found in registry.")
        return

    config = MODELS[model_key]
    save_dir = config["save_dir"]
    
    os.makedirs(f'data/saved/{save_dir}', exist_ok=True)
    os.makedirs(f'checkpoints/{save_dir}', exist_ok=True)
    MODEL_SAVE_PATH = f'data/saved/{save_dir}/best_model_weight.pth'
    SCALER_PATH = f'data/saved/{save_dir}/std_scaler.bin'
    CLASSES_PATH = f'data/saved/{save_dir}/council_classes.npy'

    console.print(Panel(f"[bold white]Deploying Pipeline: {model_key}[/bold white]\n[dim]Device: {device.upper()}[/dim]", border_style="cyan"))

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=False,
        ) as progress:
            
            # 1. Fetch
            task_fetch = progress.add_task("[cyan]Fetching Dataset...", total=None)
            features, labels = get_respiratory_data(DATASET_NAME, token=HF_TOKEN)
            progress.update(task_fetch, completed=100, description="[green]✓ Dataset Fetched")

            # 2. Extract
            task_extract = progress.add_task(f"[cyan]Extracting {model_key} Embeddings...", total=None)
            preprocessor_module = importlib.import_module(config["preprocessor"])
            preprocessor = preprocessor_module.get_preprocessor(device)
            X = preprocessor.extract_embeddings(features)
            
            # Encode
            le = LabelEncoder()
            y = le.fit_transform(labels)
            num_classes = len(le.classes_)
            progress.update(task_extract, completed=100, description="[green]✓ Embeddings Extracted")

        # 3. Train
        # Training loop has its own prints, better to leave out of the spinner context
        console.print(f"\n[cyan]Initializing {model_key} Classifier...[/cyan]")
        trainer_module = importlib.import_module(config["trainer"])
        model_module = importlib.import_module(config["model"])
        
        train_loader, val_loader, scaler, class_weights = trainer_module.prepare_data(X, y, batch_size=32)
        model = model_module.get_classifier(input_dim=X.shape[1], num_classes=num_classes).to(device)

        console.print(f"[cyan]Commencing Training Loop...[/cyan]")
        trained_model, best_val_loss = trainer_module.train_model(
            model, 
            train_loader, 
            val_loader, 
            device, 
            class_weights, 
            epochs=100
        )

        console.print(f"[cyan]Saving weights to data/saved/{save_dir}/[/cyan]")
        torch.save(trained_model.state_dict(), MODEL_SAVE_PATH)
        joblib.dump(scaler, SCALER_PATH)
        np.save(CLASSES_PATH, le.classes_)

        # 4. Evaluate
        console.print(f"\n[cyan]Generating Evaluation Report...[/cyan]")
        evaluate_model(trained_model, val_loader, device, le.classes_, model_name=save_dir)

        console.print(f"\n[bold green]✓ Pipeline execution for {model_key} complete![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]⨯ Pipeline Error:[/bold red] {e}")

def main():
    parser = argparse.ArgumentParser(
        description="PulmoCouncil CLI Orchestrator: Train deep learning respiratory models."
    )
    
    # List of available models from settings
    available_models = list(MODELS.keys())
    
    parser.add_argument(
        "model", 
        type=str, 
        choices=available_models,
        help=f"The architecture pipeline to deploy. Choices: {', '.join(available_models)}"
    )
    
    args = parser.parse_args()
    run_pipeline(args.model)

if __name__ == "__main__":
    main()