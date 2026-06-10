import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

class EarlyStopping:
    """Halt training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, min_delta=0, path='best_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model):
        """Saves model when validation loss decreases."""
        torch.save(model.state_dict(), self.path)

def prepare_data(X, y, batch_size=32):
    """Handles stratified splitting and scaling for production."""
    # 1. Stratified Split to maintain class balance
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    y_train_np = np.array(y_train).ravel()  # Force to 1D NumPy array
    all_classes = np.unique(y_train_np)

    # 2. Calculate Class Weights
    weights = compute_class_weight(
        class_weight='balanced', 
        classes=np.unique(all_classes), 
        y=y_train_np
    )
    weights_tensor = torch.tensor(weights, dtype=torch.float32) 

    # 3. Scaling: Fit ONLY on training, transform BOTH
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 3. Create PyTorch DataLoaders
    train_ds = TensorDataset(torch.Tensor(X_train_scaled), torch.LongTensor(y_train))
    val_ds = TensorDataset(torch.Tensor(X_val_scaled), torch.LongTensor(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, scaler, weights_tensor

def train_model(model, train_loader, val_loader, device, class_weights, epochs=100):
    weights_tensor = class_weights.to(device)

    # 2. Setup Loss with Weights and Label Smoothing
    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)
    # criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    stopper = EarlyStopping(patience=10, path='checkpoints/pann/best_audio_model.pth')

    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total

        # --- Validation Phase ---
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                val_loss += criterion(outputs, batch_y).item()
                _, predicted = torch.max(outputs, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:02d} | "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.4f}")

        stopper(avg_val_loss, model)
        if stopper.early_stop:
            print("--> Early stopping triggered. Loading best weights.")
            model.load_state_dict(torch.load('checkpoints/pann/best_audio_model.pth'))
            break

    return model, stopper.best_loss