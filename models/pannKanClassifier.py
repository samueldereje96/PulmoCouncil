import torch
import torch.nn as nn
from efficient_kan import KAN

class PannKanClassifier(nn.Module):
    def __init__(self, input_dim=6144, num_classes=6, hidden_dim=64):
        """
        PANN-CNN14-KAN: The Analytical Council Member.
        """
        super(PannKanClassifier, self).__init__()
        
        # We use a single-hidden-layer KAN. 
        # In KAN research, depth is less important than 'Grid Size' for accuracy.
        self.dropout = nn.Dropout(0.5)
        self.kan = KAN(
            layers_hidden=[input_dim, hidden_dim, num_classes],
            grid_size=10,       # Higher = better resolution for complex coughs
            spline_order=3,    # Standard cubic splines
            scale_noise=0.1,   # Helps with initialization stability
            scale_base=1.0,    # Base linear weight scale
            scale_spline=1.0   # Spline contribution scale
        )

    def forward(self, x):
        x = self.dropout(x)
        return self.kan(x)

def get_classifier(input_dim, num_classes):
    return PannKanClassifier(input_dim=input_dim, num_classes=num_classes)