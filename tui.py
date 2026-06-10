import sys
import os

# FIXED FOR MATPLOTLIB MAIN THREAD ERROR:
# Must be called before any plotting libraries are imported.
import matplotlib
matplotlib.use('Agg')

import torch
import numpy as np
import joblib
import importlib
from dotenv import load_dotenv
from sklearn.preprocessing import LabelEncoder
import asyncio

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Label, RadioSet, RadioButton, Button, RichLog, Static, ProgressBar
from textual.worker import Worker, WorkerState
from textual import work

# Modular Components
from utils.data_loader import get_respiratory_data
from utils.evaluator import evaluate_model
from tui_components.settings import MODELS

class PrintRedirector:
    """Redirects print statements to a Textual RichLog widget."""
    def __init__(self, log_widget):
        self.log_widget = log_widget

    def write(self, s):
        if s.strip():
            self.log_widget.write(s.strip())

    def flush(self):
        pass

class PulmoCouncilTUI(App):
    # Offloaded external CSS for clean file structure
    CSS_PATH = "tui_components/styles.tcss"
    
    BINDINGS = [
        ("q", "quit", "Quit")
    ]

    def compose(self) -> ComposeResult:
        with Container(id="main_container"):
            
            # Header
            with Vertical(id="header_panel"):
                yield Label("▲ PulmoCouncil", id="title")
                yield Label("Deep Learning Orchestrator", id="subtitle")
                
            # Top Controls Panel
            with Horizontal(id="top_panel"):
                
                # Sidebar containing controls
                with Vertical(id="sidebar"):
                    yield Label("MODELS", classes="section_title")
                    with RadioSet(id="model_selector"):
                        yield RadioButton("PANN-Cnn14", value=True)
                        yield RadioButton("PANN-CNN14-KAN")
                        yield RadioButton("YAMNet")
                    yield Button("Deploy Pipeline", id="run_btn")
                    
                # Status progression container
                with Vertical(id="status_container"):
                    yield Label("SYSTEM STATUS", classes="section_title")
                    yield Static("Ready", id="status_label")
                    yield ProgressBar(total=100, show_eta=False, id="progress_bar")
                
            # Full-width terminal logs
            yield RichLog(id="log_view", highlight=True, markup=True)

    def on_mount(self) -> None:
        self.log_view = self.query_one("#log_view", RichLog)
        # Redirect prints
        sys.stdout = PrintRedirector(self.log_view)
        
        load_dotenv()
        self.HF_TOKEN = os.getenv("HF_TOKEN")
        self.DATASET_NAME = "Balanced_ICBHI"
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.log_view.write(f"[dim]Initialized on {self.device.upper()}[/dim]")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run_btn":
            # UX: Disable button to prevent spamming
            event.button.disabled = True
            self.query_one("#model_selector").disabled = True
            
            # Fetch selections
            selector = self.query_one("#model_selector", RadioSet)
            selected_button = selector.pressed_button
            model_key = str(selected_button.label)
            
            # Update UI
            self.query_one("#status_label", Static).update(f"Running: {model_key}")
            self.query_one("#progress_bar", ProgressBar).progress = 0
            self.log_view.clear()
            self.log_view.write(f"[bold]Starting deployment for {model_key}...[/bold]")
            
            # Run background task
            self.run_pipeline(model_key)

    @work(thread=True)
    def run_pipeline(self, model_key: str) -> None:
        """Executes deep learning tasks on a background thread to prevent UI lock."""
        try:
            config = MODELS[model_key]
            save_dir = config["save_dir"]
            
            os.makedirs(f'data/saved/{save_dir}', exist_ok=True)
            os.makedirs(f'checkpoints/{save_dir}', exist_ok=True)
            MODEL_SAVE_PATH = f'data/saved/{save_dir}/best_model_weight.pth'
            SCALER_PATH = f'data/saved/{save_dir}/std_scaler.bin'
            CLASSES_PATH = f'data/saved/{save_dir}/council_classes.npy'

            # 1. Fetch
            self.update_progress(10, f"Fetching dataset...")
            print(f"> Fetching {self.DATASET_NAME}")
            features, labels = get_respiratory_data(self.DATASET_NAME, token=self.HF_TOKEN)
            
            # 2. Extract
            self.update_progress(30, f"Extracting embeddings...")
            print(f"> Extracting {model_key} features")
            preprocessor_module = importlib.import_module(config["preprocessor"])
            preprocessor = preprocessor_module.get_preprocessor(self.device)
            X = preprocessor.extract_embeddings(features)
            
            # Encode
            le = LabelEncoder()
            y = le.fit_transform(labels)
            num_classes = len(le.classes_)

            # 3. Train
            self.update_progress(50, f"Training model...")
            print(f"> Initializing classifier")
            trainer_module = importlib.import_module(config["trainer"])
            model_module = importlib.import_module(config["model"])
            
            train_loader, val_loader, scaler, class_weights = trainer_module.prepare_data(X, y, batch_size=32)
            model = model_module.get_classifier(input_dim=X.shape[1], num_classes=num_classes).to(self.device)

            print(f"> Commencing training loops")
            trained_model, best_val_loss = trainer_module.train_model(
                model, 
                train_loader, 
                val_loader, 
                self.device, 
                class_weights, 
                epochs=100
            )

            # Save
            print(f"> Saving weights to data/saved/{save_dir}/")
            torch.save(trained_model.state_dict(), MODEL_SAVE_PATH)
            joblib.dump(scaler, SCALER_PATH)
            np.save(CLASSES_PATH, le.classes_)

            # 4. Evaluate
            self.update_progress(80, f"Evaluating...")
            print(f"> Generating evaluation report")
            evaluate_model(trained_model, val_loader, self.device, le.classes_, model_name=save_dir)

            self.update_progress(100, f"Deployed successfully")
            print(f"\n[bold green]✓ Pipeline execution complete[/bold green]")
            
        except Exception as e:
            print(f"\n[bold red]⨯ Error:[/bold red] {e}")
            self.update_progress(0, f"Error occurred")
        
        finally:
            self.call_from_thread(self.enable_ui)

    def update_progress(self, value: float, status_msg: str):
        def _update():
            pbar = self.query_one("#progress_bar", ProgressBar)
            pbar.progress = value
            self.query_one("#status_label", Static).update(status_msg)
        self.call_from_thread(_update)

    def enable_ui(self):
        self.query_one("#run_btn", Button).disabled = False
        self.query_one("#model_selector", RadioSet).disabled = False

if __name__ == "__main__":
    app = PulmoCouncilTUI()
    app.run()
