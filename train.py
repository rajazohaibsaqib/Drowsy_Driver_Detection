import os
import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim


class COCODataset(Dataset):
    def __init__(self, json_path, img_dir, transform=None):
        with open(json_path, 'r') as file:
            self.data = json.load(file)

        self.img_dir = img_dir
        self.transform = transform
        self.annotations = self.data['annotations']  # Extract annotations

        # Map image IDs to file paths
        self.image_id_to_path = {img['id']: img['file_name'] for img in self.data['images']}

        # Map category IDs to labels (assuming binary classification)
        self.category_map = {cat['id']: cat['name'] for cat in self.data['categories']}
        self.class_names = list(self.category_map.values())  # ['Drowsy', 'Non-Drowsy']

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_id = ann['image_id']
        label = ann['category_id']  # COCO stores labels as category_id

        img_path = os.path.join(self.img_dir, self.image_id_to_path[img_id])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Convert label to 0 or 1 (assuming 1 = Drowsy, 2 = Non-Drowsy)
        label = 1 if label == 2 else 0

        return image, label


if __name__ == "__main__":
    print("🚀 Loading Dataset...")

    # Define transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Load Train, Valid, and Test datasets
    train_dataset = COCODataset(json_path=r"C:\Users\works\Desktop\Project\train\_annotations.coco.json", img_dir=r"C:\Users\works\Desktop\Project\train", transform=transform)
    valid_dataset = COCODataset(json_path=r"C:\Users\works\Desktop\Project\valid\_annotations.coco.json", img_dir=r"C:\Users\works\Desktop\Project\valid", transform=transform)
    test_dataset = COCODataset(json_path=r"C:\Users\works\Desktop\Project\test\_annotations.coco.json", img_dir=r"C:\Users\works\Desktop\Project\test", transform=transform)

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print("✅ Dataset Loaded Successfully!")
    print(f"Classes: {train_dataset.class_names}")

    # Load EfficientNet-Lite (EfficientNet-B0 is a lightweight variant)
    model = models.efficientnet_b0(pretrained=True)
    num_features = model.classifier[1].in_features

    # Modify the classifier for binary classification (Drowsy vs Non-Drowsy)
    model.classifier = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1),
        nn.Sigmoid()
    )

    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Define loss function and optimizer
    criterion = nn.BCELoss()  # Binary Cross-Entropy for classification
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training Loop
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.float().to(device)  # Convert labels to float
            labels = labels.view(-1, 1)  # Reshape for BCE loss
            # Reshape for BCE loss

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

    # Save model
    torch.save(model.state_dict(), "efficientnet_lite_drowsiness.pth")
    print("✅ Model Training Complete & Saved!")
