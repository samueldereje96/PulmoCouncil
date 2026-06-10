import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(model, val_loader, device, class_names, model_name="unknown"):
    """Generates detailed metrics and a confusion matrix."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    # 1. Text Report
    print("\n--- Final Evaluation Report ---")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 2. Confusion Matrix Visual
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Respiratory Disease Confusion Matrix ({model_name})')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    # Ensure directory exists
    os.makedirs('data/confusion_matrix', exist_ok=True)
    
    save_path = f'data/confusion_matrix/cm_{model_name}.png'
    plt.savefig(save_path)
    print(f"Confusion matrix saved as '{save_path}'")
    plt.close() # Better practice than plt.show() when running in backgrounds/tuis
