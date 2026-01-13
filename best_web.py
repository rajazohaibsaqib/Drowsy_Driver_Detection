import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
from PIL import Image

# ✅ Step 1: Define Image Transformations (Same as Training)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Resize image to match model input size
    transforms.ToTensor(),
])

# ✅ Step 2: Load Pretrained Model
device = torch.device("cpu")  # Use CPU for inference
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
model.load_state_dict(torch.load("efficientnet_lite_drowsiness_1.pth", map_location=device))
model.to(device)
model.eval()  # Set model to evaluation mode


# ✅ Step 3: Function to Predict Drowsiness for Webcam Feed
def predict_image(image):
    image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # Convert from BGR to RGB
    image = transform(image).unsqueeze(0)  # Apply transformations and add batch dimension

    with torch.no_grad():
        output = model(image.to(device))
        probability = output.item()
        print(probability)# Get prediction probability

    # Convert probability to class label
    label = "Drowsy" if probability < 0.5 else "Non-Drowsy"
    confidence = max(probability, 1 - probability) * 100  # Convert to percentage

    return label, confidence


# ✅ Step 4: Open Webcam Feed
cap = cv2.VideoCapture(0)  # Open the first webcam (index 0)

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    if not ret:
        break  # Exit if the frame wasn't captured correctly

    # Make prediction on the current frame
    label, confidence = predict_image(frame)

    # Display the resulting frame with prediction text
    cv2.putText(frame, f"Prediction: {label} ({confidence:.2f}%)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0),
                2)
    cv2.imshow("Webcam Feed", frame)

    # Press 'q' to quit the webcam feed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all windows
cap.release()
cv2.destroyAllWindows()
