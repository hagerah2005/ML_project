
# ===============================
# Built-in Neural Network Model
# ===============================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# -------------------------------
# Feature Extractor (ResNet18)
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet18 = models.resnet18(pretrained=True)
resnet18.to(device)
resnet18.eval()

feature_extractor = nn.Sequential(*list(resnet18.children())[:-1]).to(device)

for param in feature_extractor.parameters():
    param.requires_grad = False

# -------------------------------
# Image Transform
# -------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# Feature Extraction Function
# -------------------------------
def extract_features(X):
    features = []

    with torch.no_grad():
        for img in X:
            img_rgb = np.stack([img] * 3, axis=-1)
            img_tensor = transform(img_rgb).unsqueeze(0).to(device)
            feat = feature_extractor(img_tensor)
            features.append(feat.view(-1).cpu())

    return torch.stack(features)

# -------------------------------
# Load MNIST Dataset
# -------------------------------
data = np.load("/kaggle/input/mnistdata/mnist.npz")

x_train = data["x_train"][:10000]
y_train = data["y_train"][:10000]

x_val = data["x_train"][10000:10500]
y_val = data["y_train"][10000:10500]

x_test = data["x_test"]
y_test = data["y_test"]

# -------------------------------
# Extract Features
# -------------------------------
X_train_feat = extract_features(x_train)
X_val_feat   = extract_features(x_val)
X_test_feat  = extract_features(x_test)

# -------------------------------
# DataLoaders
# -------------------------------
train_dataset = TensorDataset(X_train_feat, torch.tensor(y_train))
val_dataset   = TensorDataset(X_val_feat, torch.tensor(y_val))
test_dataset  = TensorDataset(X_test_feat, torch.tensor(y_test))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=64)
test_loader  = DataLoader(test_dataset, batch_size=64)

# -------------------------------
# Built-in Neural Network
# -------------------------------
model = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# Training Loop
# -------------------------------
epochs = 25

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(epochs):
    # ---- TRAIN ----
    model.train()
    total_train_loss = 0
    correct_train = 0
    total_train = 0

    for X_batch, y_batch in train_loader:
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        correct_train += (preds == y_batch).sum().item()
        total_train += y_batch.size(0)

    avg_train_loss = total_train_loss / len(train_loader)
    train_acc = correct_train / total_train

    train_losses.append(avg_train_loss)
    train_accuracies.append(train_acc)

    # ---- VALIDATION ----
    model.eval()
    total_val_loss = 0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            total_val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            correct_val += (preds == y_batch).sum().item()
            total_val += y_batch.size(0)

    avg_val_loss = total_val_loss / len(val_loader)
    val_acc = correct_val / total_val

    val_losses.append(avg_val_loss)
    val_accuracies.append(val_acc)

    print(
        f"Epoch [{epoch+1}/{epochs}] | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )


# Plotting Results
def plot_results_builtin(train_losses, val_losses, train_accuracies, val_accuracies):
    epochs_range = range(1, len(train_losses) + 1)

    # Create a single figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # 1 row, 2 columns

    # --- Loss plot ---
    axes[0].plot(epochs_range, train_losses, label="Training Loss")
    axes[0].plot(epochs_range, val_losses, label="Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()
    axes[0].grid(True)

    # --- Accuracy plot ---
    axes[1].plot(epochs_range, train_accuracies, label="Training Accuracy")
    axes[1].plot(epochs_range, val_accuracies, label="Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("results_PrebuiltNN_5Itr.png")  # Save figure before showing
    plt.show()


plot_results_builtin(train_losses, val_losses, train_accuracies, val_accuracies)

# -------------------------------
# Test Evaluation
# -------------------------------
model.eval()
y_true = []
y_pred = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(y_batch.numpy())
        y_pred.extend(preds.numpy())

# -------------------------------
# Classification Report
# -------------------------------
print("Classification Report:")
print(classification_report(y_true, y_pred))

# -------------------------------
# Confusion Matrix
# -------------------------------
confusion = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 7))
plt.imshow(confusion, cmap="Blues")
plt.colorbar()
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(np.arange(10))
plt.yticks(np.arange(10))

thresh = confusion.max() / 2
for i in range(confusion.shape[0]):
    for j in range(confusion.shape[1]):
        plt.text(
            j, i, confusion[i, j],
            ha="center", va="center",
            color="white" if confusion[i, j] > thresh else "black"
        )

plt.tight_layout()
plt.show()