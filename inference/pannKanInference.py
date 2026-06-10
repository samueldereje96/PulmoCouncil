import torch
import torch.nn.functional as F
import numpy as np
import joblib
from preprocessing.pannExtractor import get_preprocessor
from models.pannKanClassifier import get_classifier  # Using the KAN factory

class KanMember:
    """
    The Analytical Member of the PulmoCouncil.
    Specializes in non-linear pattern recognition using Kolmogorov-Arnold Networks.
    """
    def __init__(self, 
                 model_path='data/saved/kan/best_model_weight.pth', 
                 scaler_path='data/saved/kan/std_scaler.bin', 
                 classes_path='data/saved/kan/council_classes.npy',
                 device='cpu'):
        
        self.device = device
        self.scaler = joblib.load(scaler_path)
        self.classes = np.load(classes_path, allow_pickle=True)
        
        # Initialize Preprocessor and KAN Model
        self.preprocessor = get_preprocessor(self.device)
        
        # Initialize KAN with 6144-D input (Mean + Max pooling)
        self.model = get_classifier(input_dim=6144, num_classes=len(self.classes))
        
        # Load KAN weights and move to device
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def deliberate(self, processed_audio):
        """
        Takes standardized audio array and returns KAN-based probabilities.
        """
        # Extract 6144-D Embedding using the shared PANN extractor logic
        embedding = self.preprocessor.extract_embeddings([processed_audio])
        embedding_scaled = self.scaler.transform(embedding)
        
        with torch.no_grad():
            tensor_input = torch.FloatTensor(embedding_scaled).to(self.device)
            # KAN forward pass: input passes through learnable spline edges
            logits = self.model(tensor_input)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            
        # Format for the Council (Strictly matching PANN format)
        return {
            "name": "PANN-KAN",
            "prediction": self.classes[np.argmax(probs)],
            "confidence": round(float(np.max(probs)), 5),
            "raw_scores": {self.classes[i]: round(float(probs[i]), 5) for i in range(len(self.classes))}
        }