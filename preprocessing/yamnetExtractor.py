import numpy as np
from tqdm import tqdm
import tensorflow_hub as hub

class YAMNetPreprocessor:
    def __init__(self, device='cpu'):
        self.device = device
        self.yamnet_path = 'https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1'
        self.yamnet_model = hub.load(self.yamnet_path)

    def extract_embeddings(self, audio_features):
        """
        Converts list of raw audio waveforms into 1024-D embeddings.
        YAMNet returns frame-level 1024-D embeddings, we use the mean of the frames.
        """
        embeddings_list = []
        
        for waveform in tqdm(audio_features, desc="Generating YAMNet Embeddings"):
            waveform = waveform.astype(np.float32)

            # Extract embedding
            _, embeddings, _ = self.yamnet_model(waveform)
            
            # Create 1024-D vector (Mean)
            mean_pool = np.mean(embeddings.numpy(), axis=0)
            
            embeddings_list.append(mean_pool)

        return np.array(embeddings_list)

def get_preprocessor(device):
    return YAMNetPreprocessor(device)
