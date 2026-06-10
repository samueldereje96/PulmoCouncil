import torch
import torch.nn as nn

class PANNClassifier(nn.Module):
    """
    Custom Deep Neural Network to classify respiratory diseases 
    based on high-level PANN embeddings.
    """
    def __init__(self, input_dim=4096, num_classes=5):
        super(PANNClassifier, self).__init__()
        
        # The architecture follows a simple but effective 
        # fully-connected (dense) structure with dropout for regularization.
        self.net = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),  # Helps prevent overfitting on small datasets
            
            # Second hidden layer
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.5),
            
            # Final Output Layer
            # num_classes usually corresponds to: 
            # [Bronchial, asthma, copd, healthy, pneumonia]
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        """
        Forward pass of the network.
        x: PANN embeddings of shape (batch_size, 4096)
        """
        return self.net(x)

def get_classifier(input_dim, num_classes):
    """Factory function to initialize the model."""
    return PANNClassifier(input_dim=input_dim, num_classes=num_classes)