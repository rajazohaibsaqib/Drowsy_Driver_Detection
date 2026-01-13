import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# ✅ Step 1: Define Image Transformations (Same as Training)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Ensure the image matches model input size
    transforms.ToTensor(),
])

# ✅ Step 2: Load Pretrained Model
device = torch.device("cpu")  # Ensure model runs on CPU
model = models.efficientnet_b0(weights=None)  # Load base model without weights

# Modify classifier for binary classification (same as trained model)
num_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()
)

# Load the trained weights
model.load_state_dict(torch.load("efficientnet_lite_drowsiness_best.pth", map_location=device))
model.to(device)
model.eval()  # Set model to evaluation mode


# ✅ Step 3: Function to Predict Drowsiness for a Single Image
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")  # Open image and convert to RGB
    image = transform(image).unsqueeze(0)  # Apply transformations and add batch dimension

    with torch.no_grad():
        output = model(image.to(device))
        probability = output.item()  # Get prediction probability
        print(probability)
    # Convert probability to class label
    label = "Drowsy" if probability > 0.5 else "Non-Drowsy"
    confidence = max(probability, 1 - probability) * 100  # Convert to percentage

    return label, confidence


# ✅ Step 4: Predict on a Single Unseen Image
image_path = r"non.jpg"  # Change this path to your image
label, confidence = predict_image(image_path)

# Print result
print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")
