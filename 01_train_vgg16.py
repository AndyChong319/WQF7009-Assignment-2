# %% Imports
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import torch.optim as optim
import copy
import pandas as pd 
import time
import os

# Set GPU device
print(torch.cuda.is_available())
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# %% Load data
TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
train_dataset = torchvision.datasets.ImageFolder(root=TRAIN_ROOT)
test_dataset = torchvision.datasets.ImageFolder(root=TEST_ROOT)


# %% Building the model
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT) 

        # Replace output layer according to our problem
        in_feats = self.vgg16.classifier[6].in_features 
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)

    def forward(self, x):
        x = self.vgg16(x)
        return x

model = CNNModel()
model.to(device)
model

# %% Prepare data for pretrained model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = torchvision.datasets.ImageFolder(
    root=TRAIN_ROOT,
    transform=transform
)

test_dataset = torchvision.datasets.ImageFolder(
    root=TEST_ROOT,
    transform=transform
)

#train_dataset[0][0].permute(1,2,0)

# %% Create data loaders
batch_size = 32
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# %% Train
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)
print("Batches per epoch:", len(train_loader))

cross_entropy_loss = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.00001)
epochs = 10

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    start_time = time.time()

    for i, (inputs, labels) in enumerate(train_loader):

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = cross_entropy_loss(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Display progress every 10 batches
        if (i + 1) % 10 == 0 or (i + 1) == len(train_loader):
            print(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Batch [{i+1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    epoch_loss = running_loss / len(train_loader)

    print(
        f"Completed Epoch {epoch+1}/{epochs} | "
        f"Average Loss: {epoch_loss:.4f} | "
        f"Time: {time.time()-start_time:.1f}s",
        flush=True
    )

# Save trained model
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/brain_tumor_vgg16v2.pth"
)

print("Model saved successfully!")

#