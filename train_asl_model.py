import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
# from torch.cuda.amp import autocast, GradScaler # REMOVED: Deprecated in newer PyTorch
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
DATA_DIR = 'dataset/asl_alphabet_train/asl_alphabet_train' 
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 64 # Increased batch size (AMP allows more data per batch)
EPOCHS = 15
MODEL_PATH = 'asl_model_efficientnet.pth' # Renamed for clarity
LABELS_PATH = 'class_indices.json'

def get_device():
    """Checks for GPU availability."""
    if torch.cuda.is_available():
        print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    else:
        print("⚠️ No GPU detected. Training will be slower (CPU).")
        return torch.device("cpu")

def prepare_data():
    """
    Loads data, splits it, and applies different transforms to train vs val.
    """
    print("🚀 Preparing Data Transforms...")
    
    # Enhanced Augmentation for better Generalization (Accuracy)
    train_transforms = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomRotation(15), # Slight rotation
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Handle lighting changes
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if not os.path.exists(DATA_DIR):
        print(f"❌ Error: Dataset not found at {DATA_DIR}.")
        return None, None, None

    full_dataset_raw = datasets.ImageFolder(DATA_DIR)
    classes = full_dataset_raw.classes
    num_classes = len(classes)
    
    # Save Class Indices
    class_indices = {i: c for i, c in enumerate(classes)}
    with open(LABELS_PATH, 'w') as f:
        json.dump(class_indices, f)
    print(f"✅ Found {num_classes} classes. Saved labels to {LABELS_PATH}")

    # Stratified Split
    train_idx, val_idx = train_test_split(
        list(range(len(full_dataset_raw))), 
        test_size=0.2, 
        stratify=full_dataset_raw.targets
    )

    train_dataset = Subset(datasets.ImageFolder(DATA_DIR, transform=train_transforms), train_idx)
    val_dataset = Subset(datasets.ImageFolder(DATA_DIR, transform=val_transforms), val_idx)

    # Pin memory speeds up host-to-device transfer
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, num_classes

def build_model(num_classes, device):
    """
    Builds EfficientNet-B0. 
    EfficientNet scales better and is often more accurate than MobileNetV2.
    """
    print("🏗️ Building EfficientNet-B0 Model (High Accuracy)...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    # Freeze backbone
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Replace classifier head
    # EfficientNet-B0 output features = 1280
    model.classifier[1] = nn.Sequential(
        nn.Linear(1280, 512),
        nn.BatchNorm1d(512), # Batch Norm speeds up convergence
        nn.ReLU(),
        nn.Dropout(0.3), # Dropout to prevent overfitting
        nn.Linear(512, num_classes)
    )
    
    return model.to(device)

def train_model(model, train_loader, val_loader, device, optimizer, scheduler=None, num_epochs=15, use_amp=True):
    # Label Smoothing improves accuracy on real-world noisy data
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Gradient Scaler for Mixed Precision (Fast Training)
    # Updated to new PyTorch syntax
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    print("🔥 Starting Training...")
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Mixed Precision Forward Pass
                # Updated to new PyTorch syntax
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                # Backward pass
                if phase == 'train':
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    
                    # Update OneCycleLR scheduler every step (not epoch)
                    if scheduler:
                        scheduler.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"   --> New Best Model Saved! Acc: {best_acc:.4f}")

    print(f'Training complete. Best val Acc: {best_acc:4f}')
    return model

def main():
    device = get_device()
    use_amp = device.type == 'cuda'
    
    train_loader, val_loader, num_classes = prepare_data()
    if train_loader is None: return

    # --- Phase 1: Transfer Learning (Fast Training) ---
    model = build_model(num_classes, device)
    
    # AdamW is generally robust for Transfer Learning
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # OneCycleLR: Ramps up LR then cools down. Perfect for fast convergence.
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=0.001, 
        steps_per_epoch=len(train_loader), 
        epochs=EPOCHS
    )
    
    model = train_model(
        model, train_loader, val_loader, device, 
        optimizer=optimizer, scheduler=scheduler, 
        num_epochs=EPOCHS, use_amp=use_amp
    )

    # --- Phase 2: Fine Tuning (Maximum Accuracy) ---
    print("\n🔧 Starting Fine-Tuning (Unfreezing backbone)...")
    
    # Unfreeze all layers
    for param in model.parameters():
        param.requires_grad = True
        
    # Use a low, constant learning rate for fine-tuning
    optimizer_ft = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    
    model = train_model(
        model, train_loader, val_loader, device, 
        optimizer=optimizer_ft, scheduler=None, # No cycle for fine-tuning
        num_epochs=5, use_amp=use_amp
    )
    
    print(f"✅ Process Finished. Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()