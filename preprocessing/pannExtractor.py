import torch
import numpy as np
from tqdm import tqdm
from panns_inference import AudioTagging

class PANNPreprocessor:
    def __init__(self, device='cpu'):
        self.device = device
        # AudioTagging automatically downloads the Cnn14 weights 
        # to ~/panns_data the first time you run it.
        self.at = AudioTagging(checkpoint_path=None, device=self.device)

    def extract_embeddings(self, audio_features):
        """
        Converts list of raw audio waveforms into 4096-D embeddings.
        panns-inference returns 2048-D embeddings by default; 
        we will apply the Mean+Max logic to stay consistent with your research.
        """
        embeddings_list = []
        
        for waveform in tqdm(audio_features, desc="Generating PANN Embeddings"):
            # 1. Ensure waveform is a 2D array (1, T) for the library
            if waveform.ndim == 1:
                waveform = waveform[None, :]

            # 2. Extract embedding
            # The library handles the forward pass and pooling internally
            _, embedding = self.at.inference(waveform)
            
            # 3. Create 4096-D vector (Mean + Max)
            # Since 'embedding' here is already a high-level representation,
            # we apply your specific research pooling logic:
            mean_pool = np.mean(embedding, axis=0)
            max_pool = np.max(embedding, axis=0)
            div_pool = np.std(embedding, axis=0)
            combined_embedding = np.concatenate([mean_pool, max_pool, div_pool])

            embeddings_list.append(combined_embedding)
            # embeddings_list.append(max_pool)

        return np.array(embeddings_list)

def get_preprocessor(device):
    return PANNPreprocessor(device)