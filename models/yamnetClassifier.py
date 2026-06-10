import torch
import torch.nn as nn

class YAMNetClassifier(nn.Module):
    """
    Custom Deep Neural Network to classify respiratory diseases 
    based on high-level YAMNet embeddings.
    """
    def __init__(self, input_dim=1024, num_classes=5):
        super(YAMNetClassifier, self).__init__()
        
        # The architecture follows a simple but effective 
        # fully-connected (dense) structure with dropout for regularization.
        # Adjusted according to Level 1 Performance Recommendations (Overfitting)
        self.net = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.6),  # Helps prevent overfitting on small datasets
            
            # Second hidden layer
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.6),
            
            # Final Output Layer
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        """
        Forward pass of the network.
        x: YAMNet embeddings of shape (batch_size, 1024)
        """
        return self.net(x)

def get_classifier(input_dim, num_classes):
    """Factory function to initialize the model."""
    return YAMNetClassifier(input_dim=input_dim, num_classes=num_classes)
