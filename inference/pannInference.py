import torch
import torch.nn.functional as F
import numpy as np
import joblib
from preprocessing.pannExtractor import get_preprocessor
from models.pannClassifier import get_classifier

class PannMember:
    """
    Founding Member of the PulmoCouncil.
    Specializes in Audio Neural Network embeddings.
    """
    def __init__(self, 
                 model_path='data/saved/pann/best_model_weight.pth', 
                 scaler_path='data/saved/pann/std_scaler.bin', 
                 classes_path='data/saved/pann/council_classes.npy',
                 device='cpu'):
        
        self.device = device
        self.scaler = joblib.load(scaler_path)
        self.classes = np.load(classes_path, allow_pickle=True)
        
        # Initialize Preprocessor and Model
        self.preprocessor = get_preprocessor(self.device)
        self.model = get_classifier(input_dim=6144, num_classes=len(self.classes))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def deliberate(self, processed_audio):
        """
        Takes standardized audio array and returns probabilities.
        """
        # Extract 6144-D Embedding
        embedding = self.preprocessor.extract_embeddings([processed_audio])
        embedding_scaled = self.scaler.transform(embedding)
        
        with torch.no_grad():
            tensor_input = torch.FloatTensor(embedding_scaled).to(self.device)
            logits = self.model(tensor_input)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            
        # Format for the Council
        return {
            "name": "PANN-Cnn14",
            "prediction": self.classes[np.argmax(probs)],
            "confidence": round(float(np.max(probs)), 5),
            "raw_scores": {self.classes[i]: round(float(probs[i]), 5) for i in range(len(self.classes))}
        }