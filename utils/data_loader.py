import os
import h5py
import numpy as np
from huggingface_hub import hf_hub_download
from rich.console import Console

# Suppress the warning by setting the environment variable in code
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
current_working_directory = os.getcwd()

console = Console()

class RespiratoryDataLoader:
    REPO_ID = "CoughMamba/datasets"
    
    def __init__(self, dataset_name="Balanced_ICBHI", token=None):
        self.dataset_name = dataset_name
        self.file_name = f"{dataset_name}.hdf5"
        self.token = token
        # This forces the file to download to your current folder
        self.local_dir = os.path.join(current_working_directory, "data")

    def load_data(self):
        try:
            console.print(f"[yellow]Fetching {self.file_name} to local directory...[/yellow]")
            
            # Use local_dir to make the file visible in your project
            # Use local_dir_use_symlinks=False to stop the Windows warning
            file_path = hf_hub_download(
                repo_id=self.REPO_ID,
                filename=self.file_name,
                repo_type="dataset",
                token=self.token,
                local_dir=self.local_dir,
                local_dir_use_symlinks=False
            )
            
            console.print(f"[green]File is now at:[/green] {file_path}")
            
            with h5py.File(file_path, 'r') as hf:
                features = hf['audios'][:]
                labels = hf['labels'][:]
                
                if isinstance(labels[0], bytes):
                    labels = [label.decode('utf-8') for label in labels]
                    
            return np.array(features), np.array(labels)
            
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            raise

def get_respiratory_data(dataset_name="Balanced_ICBHI", token=None):
    loader = RespiratoryDataLoader(dataset_name, token=token)
    return loader.load_data()