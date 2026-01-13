import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ✅ Step 1: Custom Dataset Class for COCO Format
class COCODataset(Dataset):
    def __init__(self, json_path, img_dir, transform=None):
        with open(json_path, 'r') as file:
            self.data = json.load(file)

        self.img_dir = img_dir
        self.transform = transform
        self.annotations = self.data['annotations']

        # Map image IDs to file paths
        self.image_id_to_path = {img['id']: img['file_name'] for img in self.data['images']}

        # Map category IDs to labels (Ensuring correct mapping)
        self.class_names = ['Non-Drowsy', 'Drowsy']  # 0 -> Non-Drowsy, 1 -> Drowsy

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_id = ann['image_id']
        category_id = ann['category_id']

        # Correct label mapping: Drowsy -> 1, Non-Drowsy -> 0
        label = 1 if category_id == 1 else 0  # Drowsy = 1, Non-Drowsy = 0

        img_path = os.path.join(self.img_dir, self.image_id_to_path[img_id])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)  # Float for BCELoss


# ✅ Step 2: Define Image Transformations
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Smaller size for faster training
    transforms.ToTensor(),
])

# ✅ Step 3: Load Datasets
train_dataset = COCODataset(json_path=r"C:\Users\works\Desktop\Project\train\_annotations.coco.json",
                            img_dir=r"C:\Users\works\Desktop\Project\train", transform=transform)
valid_dataset = COCODataset(json_path=r"C:\Users\works\Desktop\Project\valid\_annotations.coco.json",
                            img_dir=r"C:\Users\works\Desktop\Project\valid", transform=transform)

# ✅ Step 4: Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=16, shuffle=False)

print("✅ Dataset Loaded Successfully!")
print(f"Classes: {train_dataset.class_names}")

# ✅ Step 5: Load Pretrained EfficientNet-B0
device = torch.device("cpu")  # Using CPU
model = models.efficientnet_b0(pretrained=True)

# Modify classifier for binary classification
num_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

# Move model to CPU
model.to(device)

# ✅ Step 6: Define Loss and Optimizer
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# ✅ Step 7: Training Loop with Early Stopping
num_epochs =100
best_val_loss = float('inf')
early_stop_counter = 0
early_stop_patience = 10  # Stop training if no improvement in 5 epochs

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.view(-1, 1).to(device)  # Reshape labels

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)

    # ✅ Step 8: Validate Model
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.view(-1, 1).to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(valid_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # ✅ Check for early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "efficientnet_lite_drowsiness_best.pth")
        print("✅ Model Improved & Saved!")
        early_stop_counter = 0  # Reset counter when model improves
    else:
        early_stop_counter += 1
        print(f"⏳ No Improvement ({early_stop_counter}/{early_stop_patience})")

    # Stop training if validation loss doesn't improve for 'early_stop_patience' epochs
    if early_stop_counter >= early_stop_patience:
        print("🛑 Early Stopping Triggered!")
        break

print("✅ Model Training Complete & Best Model Saved!")
