import torch
import torch.nn.functional as F
import numpy as np
import librosa
import joblib
from preprocessing.yamnetExtractor import get_preprocessor
from models.yamnetClassifier import get_classifier

class YamnetMember:
    """
    Council Member representing YAMNet.
    Specializes in Audio Neural Network embeddings.
    """
    SR = 16000
    MAX_LEN = 69651 # 4.35 seconds at 16kHz
    
    def __init__(self, 
                 model_path='data/saved/yamnet/best_model_weight.pth', 
                 scaler_path='data/saved/yamnet/std_scaler.bin', 
                 classes_path='data/saved/yamnet/council_classes.npy',
                 device='cpu'):
        
        self.device = device
        self.scaler = joblib.load(scaler_path)
        self.classes = np.load(classes_path, allow_pickle=True)
        
        self.preprocessor = get_preprocessor(self.device)
        self.model = get_classifier(input_dim=1024, num_classes=len(self.classes))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def _apply_standard_shaping(self, audio):
        """
        Ensures the audio is the exact length the model expects.
        Matches the logic: Truncate if long, Pad if short.
        """
        if len(audio) > self.MAX_LEN:
            audio = audio[:self.MAX_LEN]
        else:
            audio = np.pad(audio, (0, self.MAX_LEN - len(audio)))
        return audio

    def deliberate(self, processed_audio):
        """
        Takes processed audio (raw audio loaded uniformly) and returns probabilities.
        """
        # Note: If processed_audio is already passed in properly sampled form, 
        # we still apply YAMNet's specific target shaping just to be safe.
        audio = self._apply_standard_shaping(processed_audio)
        
        embedding = self.preprocessor.extract_embeddings([audio])
        embedding_scaled = self.scaler.transform(embedding)
        
        with torch.no_grad():
            tensor_input = torch.FloatTensor(embedding_scaled).to(self.device)
            logits = self.model(tensor_input)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            
        return {
            "name": "YAMNet",
            "prediction": self.classes[np.argmax(probs)],
            "confidence": round(float(np.max(probs)), 5),
            "raw_scores": {self.classes[i]: round(float(probs[i]), 5) for i in range(len(self.classes))}
        }
